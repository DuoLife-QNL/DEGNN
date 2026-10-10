import sys
sys.path.append(".")

from typing import Tuple, List
import torch
from torch import Tensor
from tqdm import tqdm
from omegaconf import DictConfig

from models import ModelHandler
from models import ChunkGNNGCN, ChunkGNNGCN2
from batch import BatchLoader, Batch, BatchState
from loaders import DeviceHandler, LocalGraphLoader, FeatHandler
from communicator import ChunkGNNCommunicator
from .Evaluator import Evaluator


from helper import Metric
from profiler import Profiler

class Trainer(object):
    _epoch_num: int = -1
    learning_rate: float
    _num_epochs: int
    _num_its: int

    device_handler: DeviceHandler
    graph_loader: LocalGraphLoader
    batch_loader: BatchLoader
    
    feat_handler: FeatHandler
    model_handler: ModelHandler

    communicator: ChunkGNNCommunicator

    metric: Metric
    profiler: Profiler
    evaluator: Evaluator

    _remote_stream: torch.cuda.Stream

    _LOAD_SRC_DEGREE: bool

    # Running Settings
    _COMM_AGGED_ASYNC: bool
    _SKIP_FIRST_EPOCH: bool
    _POST_BATCH_EVALUATION: bool= False
    _EVALUATE_EVERY: int = 1
    _INCRE_EVAL: bool

    @property
    def num_epochs(self):
        return self._num_epochs

    def __init__(self, conf: DictConfig, device_handler: DeviceHandler, graph_loader: LocalGraphLoader, feat_handler: FeatHandler, model_handler: ModelHandler, communicator: ChunkGNNCommunicator, metric: Metric, profiler: Profiler) -> None:
        params = conf.model.params
        self.learning_rate = params.lr
        self._num_epochs = params.epochs
        self.graph_loader = graph_loader
        self.batch_loader = BatchLoader(conf, graph_loader, feat_handler, communicator)
        self.device_handler = device_handler
        self.feat_handler = feat_handler
        self.model_handler = model_handler

        self.model_handler.load_model(conf, self.feat_handler._in_channels, self.graph_loader.out_channels)

        if isinstance(self.model_handler.model, (ChunkGNNGCN, ChunkGNNGCN2)):
            self._LOAD_SRC_DEGREE = True
        else:
            self._LOAD_SRC_DEGREE = False

        self.communicator = communicator

        self.optimizer = torch.optim.Adam(self.model_handler.model.parameters(), lr=self.learning_rate)
        if self.graph_loader.multi_label:
            self.criterion = torch.nn.BCEWithLogitsLoss()
        else:
            self.criterion = torch.nn.CrossEntropyLoss()

        self.metric = metric
        self.profiler = profiler

        # self._COMM_AGGED_ASYNC = conf.training_settings.comm_agged_async
        
        # if self._COMM_AGGED_ASYNC:
        #     self._remote_stream = torch.cuda.Stream()

        self._SKIP_FIRST_EPOCH = conf.exp_settings.epoch.skip_first
        self._RECORD_ITERATION_TIME = conf.exp_settings.batch.record_time
        if self.communicator.rank == 0:
            self._POST_BATCH_EVALUATION = conf.exp_settings.batch.record_acc
            self._EVALUATE_EVERY = conf.exp_settings.batch.evaluate_every
            self._INCRE_EVAL = conf.exp_settings.batch.incremental_eval

        self._num_its = 0

        self.sync_num_iters()

    def set_evaluator(self, evaluator: Evaluator):
        self.evaluator = evaluator

    def sync_num_iters(self):
        self.batch_loader.sync_num_it()
    
    def train(self, record_logits: False) -> Tuple[List[Tensor], List[Tensor]]:
        self.model_handler.model.train()
        logits = []
        nids = []
        self.batch_loader.new_epoch()
        self._epoch_num += 1
        if self._SKIP_FIRST_EPOCH and self._epoch_num == 1:
            self._num_its = 0
        pbar = tqdm(total=self.batch_loader.num_batches)
        while self.batch_loader.has_next():
            self.metric.start('Iteration', record_durations=self._RECORD_ITERATION_TIME)

            self.optimizer.zero_grad()

            # get train seed nodes
            batch = self.batch_loader.batch
            

            synced_batch, degs = self.batch_loader.sync_batches_gas(batch)
            synced_batch.set_degree_gas(degs, src_nodes=self._LOAD_SRC_DEGREE, dst_nodes=True)
            synced_batch.mark_for_train(ignore_preagg=True)

            with self.metric.record("Train Batch"):
                trained_batch = self.train_batch(synced_batch)
            

            # update history
            with self.metric.record("Update History"):
                self.update_hist(trained_batch)

            loss = self.compute_loss(trained_batch)

            loss.backward()
            with self.metric.record("Average Gradients"):
                self.average_gradients(self.model_handler.model)

            self.optimizer_step()

            pbar.update(1)
            self.profiler.step()

            self.metric.stop('Iteration')
            self._num_its += 1

            if record_logits:
                logits.append(trained_batch.logits)
                nids.append(trained_batch.seeds.original_ID)

            if self._POST_BATCH_EVALUATION:
                if not self._SKIP_FIRST_EPOCH or self._epoch_num > 0:
                    if self._num_its % self._EVALUATE_EVERY == 0:
                        res = self.evaluator.evaluate()
                        print(f"Test: {res[-1]:.4f}")
                        self.metric.set('Accuracy_Iteration', res[-3], record_duration=True)
                        self.model_handler.model.train()

        pbar.close()
        return logits, nids, loss.item()
   
    def train_batch(self, batch: Batch) -> Batch:
        trained_batch = self.model_handler.model(batch, False)
        return trained_batch

    def update_hist(self, batch: Batch):
        for l in range(1, self.model_handler.num_layers):
            latest_hist = batch.get_IB_latest_hist(l)
            self.feat_handler.set_hist(l, latest_hist, batch.seeds.block_ID)

    def compute_loss(self, batch: Batch):
        if not batch.state == BatchState.TRAINED:
            raise ValueError("Batch not trained yet")
    
        train_mask = self.graph_loader.train_mask[batch.seeds.block_ID]
        y = self.graph_loader.get_labels(batch.seeds.block_ID)
        y_hat = batch.logits
        loss = self.criterion(y_hat[train_mask], y[train_mask])

        return loss
    
    def average_gradients(self, model: torch.nn.Module):
        """ Params Averaging. """
        for param in model.parameters():
            param.grad.data = self.communicator.all_reduce_data(param.grad.data, 'mean')
    
    def optimizer_step(self):
        epoch = self._epoch_num
        if epoch == 0 and self._SKIP_FIRST_EPOCH:
            return
        self.optimizer.step()