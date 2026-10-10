import sys
sys.path.append(".")

from typing import Tuple, List
import torch
from torch import Tensor
from tqdm import tqdm
from omegaconf import DictConfig

from models import ModelHandler
from models import ChunkGNNGCN, ChunkGNNGCN2
from batch import BatchLoader, Batch, BatchState, BatchList, SuperBatch
from loaders import DeviceHandler, LocalGraphLoader, FeatHandler
from communicator import ChunkGNNCommunicator
from .Evaluator import Evaluator


from helper import Metric
from profiler import Profiler, MemoryProfiler
from batch import ImportanceUpdater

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
    memory_profiler: MemoryProfiler
    evaluator: Evaluator

    _remote_stream: torch.cuda.Stream

    _LOAD_SRC_DEGREE: bool

    # Running Settings
    _COMM_AGGED_ASYNC: bool
    _SKIP_FIRST_EPOCH: bool
    _POST_BATCH_EVALUATION: bool= False
    _EVALUATE_EVERY: int = 1
    _INCRE_EVAL: bool
    _USE_PERIOD_SUPER_BATCH: bool = False  # 控制是否使用period super batch模式
    _PERIOD_SIZE: int = 10  # 每个period包含的batch数量

    importance_updater: ImportanceUpdater

    @property
    def num_epochs(self):
        return self._num_epochs

    def __init__(self, conf: DictConfig, device_handler: DeviceHandler, graph_loader: LocalGraphLoader, feat_handler: FeatHandler, model_handler: ModelHandler, communicator: ChunkGNNCommunicator, metric: Metric, profiler: Profiler) -> None:
        params = conf.model.params
        self.learning_rate = params.lr
        self._num_epochs = params.epochs
        self.graph_loader = graph_loader
        self.batch_loader = BatchLoader(conf, graph_loader, feat_handler, communicator, metric)
        self.device_handler = device_handler
        self.feat_handler = feat_handler
        self.model_handler = model_handler

        self.model_handler.load_model(conf, self.feat_handler._in_channels, self.graph_loader.out_channels, self.batch_loader)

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
        
        # 初始化内存分析器
        self.memory_profiler = None
        if conf.run_env.get('memory_profiling', {}).get('enabled', False):
            from profiler import MemoryProfiler
            mem_conf = conf.run_env.memory_profiling
            self.memory_profiler = MemoryProfiler(
                log_dir=profiler.prof_path,
                rank=communicator.rank,
                log_interval=mem_conf.get('log_interval', 10),
                enabled=True,
                log_to_csv=mem_conf.get('log_to_csv', True),
                metric=metric,
                feat_handler=feat_handler
            )

        self._COMM_AGGED_ASYNC = conf.training_settings.comm_agged_async
        
        # 读取是否使用period super batch模式以及period大小
        self._USE_PERIOD_SUPER_BATCH = conf.training_settings.get('use_period_super_batch', False)
        self._PERIOD_SIZE = conf.training_settings.get('period_size', 10)
        
        if self._COMM_AGGED_ASYNC:
            self._remote_stream = torch.cuda.Stream()

        self._SKIP_FIRST_EPOCH = conf.exp_settings.epoch.skip_first
        self._RECORD_ITERATION_TIME = conf.exp_settings.batch.record_time
        if self.communicator.rank == 0:
            self._POST_BATCH_EVALUATION = conf.exp_settings.batch.record_acc
            self._EVALUATE_EVERY = conf.exp_settings.batch.evaluate_every
            self._INCRE_EVAL = conf.exp_settings.batch.incremental_eval

        self._record_importance = conf.training_settings.record_importance
        self._importance_use_decay = conf.training_settings.importance_score.use_decay
        self._importance_decay_factor = conf.training_settings.importance_score.decay_factor
        self._importance_use_freq = conf.training_settings.importance_score.use_freq
        self._importance_deduplicate_nodes = conf.training_settings.importance_score.deduplicate_nodes
        self._num_its = 0

        self.sync_num_iters()

        if self._record_importance:
            self.importance_updater = ImportanceUpdater(
                conf=conf,
                feat_handler=self.feat_handler,
                communicator=self.communicator,
                use_decay=self._importance_use_decay,
                decay_factor=self._importance_decay_factor,
                deduplicate_nodes=self._importance_deduplicate_nodes
            )
        else:
            self.importance_updater = None

    def set_evaluator(self, evaluator: Evaluator):
        self.evaluator = evaluator

    def sync_num_iters(self):
        self.batch_loader.sync_num_it()
    
    def train(self, record_logits: False) -> Tuple[List[Tensor], List[Tensor], float]:
        self.model_handler.model.train()
        logits = []
        nids = []
        self.batch_loader.new_epoch()
        self._epoch_num += 1
        if self._SKIP_FIRST_EPOCH and self._epoch_num == 1:
            self._num_its = 0
        
        last_loss = None
        pbar = tqdm(total=self.batch_loader.num_batches)
        
        if self._USE_PERIOD_SUPER_BATCH:
            # 使用period super batch模式
            while self.batch_loader.has_next():
                # 1. 收集一个period内的所有batch
                period_batches = self.batch_loader.generate_period_batches(self._PERIOD_SIZE)
                if not period_batches:
                    break
                
                # 2. 创建超级batch
                super_batch = SuperBatch.from_batches(period_batches)
                
                # 计算超级batch中的节点总数
                num_nodes_in_batch = super_batch.original_batch_size * super_batch.batch_count
                
                # 3. 一次性同步所有period内的节点
                synced_super_batches = self.batch_loader.sync_batches(super_batch, num_nodes_in_batch)
                
                if self._COMM_AGGED_ASYNC:
                    # 4a. 异步模式：对远程super batches进行预聚合
                    for batch in synced_super_batches:
                        if batch.state in [BatchState.REMOTE, BatchState.REMOTE_FUSED]:
                            if self.model_handler.norm:
                                batch.set_degree(self.graph_loader, src_nodes=self._LOAD_SRC_DEGREE, dst_nodes=False)
                            self.model_handler.aggregator.preagg(batch)
                            if batch.state == BatchState.REMOTE:
                                batch.set_state(BatchState.PREAGGED_FOR_REMOTE)
                            else:
                                batch.set_state(BatchState.PREAGGED_FOR_REMOTE_FUSED)
                    
                    super_agged_batches_before_PRSync = synced_super_batches
                    
                    # 5a. 通信预聚合结果，传递正确的节点数量
                    super_agged_batches_after_PRSync = self.batch_loader.sync_preagged_batches(
                        super_agged_batches_before_PRSync,
                        self._remote_stream,
                        async_comm=True,
                        skip_first=self.model_handler.aggregator.skip_first,
                        num_nodes_in_batch=num_nodes_in_batch
                    )
                    
                    # 6a. 对本地super batch进行预聚合
                    for batch in synced_super_batches:
                        if batch.state == BatchState.LOCAL:
                            batch.set_degree(self.graph_loader, src_nodes=self._LOAD_SRC_DEGREE, dst_nodes=True)
                            self.model_handler.aggregator.preagg(batch)
                            batch.set_state(BatchState.PREAGGED_LOCAL)
                    
                    # 等待通信完成
                    torch.cuda.default_stream().wait_stream(self._remote_stream)
                    
                    # 状态检查
                    for rank, batch in enumerate(super_agged_batches_after_PRSync):
                        if rank != self.communicator.rank:
                            assert batch.state == BatchState.PREAGGED_FROM_REMOTE, f"Remote pre-aggregated batch state is {batch.state}"
                        else:
                            assert batch.state == BatchState.PREAGGED_LOCAL, f"Local pre-aggregated batch state is {batch.state}"
                
                else:
                    # 4b. 同步模式：处理所有super batches
                    for batch in synced_super_batches:
                        if batch.state == BatchState.LOCAL:
                            batch.set_degree(self.graph_loader, src_nodes=self._LOAD_SRC_DEGREE, dst_nodes=True)
                        elif self.model_handler.norm:
                            batch.set_degree(self.graph_loader, src_nodes=self._LOAD_SRC_DEGREE, dst_nodes=False)
                    
                    # 5b. 预聚合
                    self.model_handler.aggregator.preagg(synced_super_batches)
                    
                    for batch in synced_super_batches:
                        if batch.state == BatchState.LOCAL:
                            batch.set_state(BatchState.PREAGGED_LOCAL)
                        elif batch.state == BatchState.REMOTE:
                            batch.set_state(BatchState.PREAGGED_FOR_REMOTE)
                        elif batch.state == BatchState.REMOTE_FUSED:
                            batch.set_state(BatchState.PREAGGED_FOR_REMOTE_FUSED)
                        else:
                            raise ValueError(f"Batch state {batch.state} is invalid.")
                    
                    super_agged_batches_before_PRSync = synced_super_batches
                    
                    # 6b. 同步通信预聚合结果，传递正确的节点数量
                    super_agged_batches_after_PRSync = self.batch_loader.sync_preagged_batches(
                        super_agged_batches_before_PRSync,
                        async_comm=False,
                        skip_first=self.model_handler.aggregator.skip_first,
                        num_nodes_in_batch=num_nodes_in_batch
                    )
                    
                    # 设置度信息
                    super_batch_preagged_local = super_agged_batches_after_PRSync[self.communicator.rank]
                    assert super_batch_preagged_local.state == BatchState.PREAGGED_LOCAL, f"Local pre-aggregated batch state is {super_batch_preagged_local.state}"
                    super_batch_preagged_local.set_degree(self.graph_loader)
                
                # 7. 将超级batch拆分为原始大小的batch
                local_batches = super_agged_batches_after_PRSync[self.communicator.rank].split_to_batches(self.graph_loader)
                remote_batches_by_rank = []
                
                for i in range(self.communicator.world_size):
                    if i != self.communicator.rank:
                        remote_batches = super_agged_batches_after_PRSync[i].split_to_batches(self.graph_loader)
                        remote_batches_by_rank.append(remote_batches)
                
                # 8. 按原始batch大小进行训练
                for batch_idx in range(len(local_batches)):
                    self.metric.start('Iteration', record_durations=self._RECORD_ITERATION_TIME)
                    self.optimizer.zero_grad()
                    
                    # 构造当前batch的batches_after_PRSync
                    current_agged_batches = BatchList(
                        batch_state=[BatchState.PREAGGED_FROM_REMOTE if i != self.communicator.rank else BatchState.PREAGGED_LOCAL
                                    for i in range(self.communicator.world_size)],
                        num_layers=self.feat_handler.num_layers,
                        num_batches=self.communicator.world_size
                    )
                    
                    # 设置本地batch
                    current_agged_batches[self.communicator.rank] = local_batches[batch_idx]
                    
                    # 设置远程batch
                    for i, remote_batches in enumerate(remote_batches_by_rank):
                        rank = i if i < self.communicator.rank else i + 1
                        current_agged_batches[rank] = remote_batches[batch_idx]
                    
                    # 执行reduce操作
                    batch_reduced = self.model_handler.aggregator.reduce_batches(
                        current_agged_batches, 
                        requries_OB_grad=self._record_importance
                    )
                    batch_reduced.set_state(BatchState.FOR_TRAIN)
                    
                    # 训练当前batch
                    with self.metric.record("Train Batch"):
                        trained_batch = self.train_batch(batch_reduced)
                    
                    # 更新历史信息
                    with self.metric.record("Update History"):
                        self.update_hist(trained_batch)
                    
                    # 计算损失
                    loss = self.compute_loss(trained_batch)
                    last_loss = loss.item()
                    loss.backward()
                    
                    # 更新重要性分数
                    if self._record_importance:
                        # 暂时跳过importance更新
                        pass
                    
                    # 平均梯度
                    with self.metric.record("Average Gradients"):
                        self.average_gradients(self.model_handler.model)
                    
                    # 优化器步骤
                    self.optimizer_step()
                    
                    # 记录内存使用情况
                    if self.memory_profiler is not None:
                        self.memory_profiler.step()
                    
                    # 更新进度条
                    pbar.update(1)
                    self.profiler.step()
                    
                    self.metric.stop('Iteration')
                    self._num_its += 1
                    
                    # 记录logits（如果需要）
                    if record_logits:
                        logits.append(trained_batch.logits)
                        nids.append(trained_batch.seeds.original_ID)
                    
                    # 批次评估（如果启用）
                    if self._POST_BATCH_EVALUATION:
                        if not self._SKIP_FIRST_EPOCH or self._epoch_num > 0:
                            if self._num_its % self._EVALUATE_EVERY == 0:
                                res = self.evaluator.evaluate()
                                print(f"Test: {res[-1]:.4f}")
                                self.metric.set('Accuracy_Iteration', res[-3], record_duration=True)
                                self.model_handler.model.train()
        else:
            # 使用原始模式
            while self.batch_loader.has_next():
                self.metric.start('Iteration', record_durations=self._RECORD_ITERATION_TIME)

                self.optimizer.zero_grad()

                # get train seed nodes
                batch = self.batch_loader.batch

                batches_seeds = self.batch_loader.sync_batches(batch)

                if self._COMM_AGGED_ASYNC:
                    # preagg remote batches
                    for batch in batches_seeds:
                        if batch.state in [BatchState.REMOTE, BatchState.REMOTE_FUSED]:
                            if self.model_handler.norm:
                                batch.set_degree(self.graph_loader, src_nodes=self._LOAD_SRC_DEGREE, dst_nodes=False)
                            self.model_handler.aggregator.preagg(batch)
                            if batch.state == BatchState.REMOTE:
                                batch.set_state(BatchState.PREAGGED_FOR_REMOTE)
                            else:
                                batch.set_state(BatchState.PREAGGED_FOR_REMOTE_FUSED)
                    agged_batches_before_PRSync = batches_seeds

                    # communicate remote batches
                    agged_batches_after_PRSync = self.batch_loader.sync_preagged_batches(
                        agged_batches_before_PRSync, 
                        self._remote_stream, 
                        async_comm=True, 
                        skip_first=self.model_handler.aggregator.skip_first
                    )
                    
                    for batch in batches_seeds:
                        if batch.state == BatchState.LOCAL:
                            batch.set_degree(self.graph_loader, src_nodes=self._LOAD_SRC_DEGREE, dst_nodes=True)
                            self.model_handler.aggregator.preagg(batch)
                            batch.set_state(BatchState.PREAGGED_LOCAL)

                    # communication finished
                    torch.cuda.default_stream().wait_stream(self._remote_stream)
                    # State Check
                    for rank, batch in enumerate(agged_batches_after_PRSync):
                        if rank != self.communicator.rank:
                            assert batch.state == BatchState.PREAGGED_FROM_REMOTE, f"Remote pre-aggregated batch state is {batch.state}"
                        else:
                            assert batch.state == BatchState.PREAGGED_LOCAL, f"Local pre-aggregated batch state is {batch.state}"
                else: # sync communication
                    for batch in batches_seeds:
                        if batch.state == BatchState.LOCAL:
                            batch.set_degree(self.graph_loader, src_nodes=self._LOAD_SRC_DEGREE, dst_nodes=True)
                        elif self.model_handler.norm:
                            batch.set_degree(self.graph_loader, src_nodes=self._LOAD_SRC_DEGREE, dst_nodes=False)
                    # agged_batches_before_PRSync: pre-aggregated batches that needs to send to remote
                    self.model_handler.aggregator.preagg(batches_seeds)
                    for batch in batches_seeds:
                        if batch.state == BatchState.LOCAL:
                            batch.set_state(BatchState.PREAGGED_LOCAL)
                        elif batch.state == BatchState.REMOTE:
                            batch.set_state(BatchState.PREAGGED_FOR_REMOTE)
                        elif batch.state == BatchState.REMOTE_FUSED:
                            batch.set_state(BatchState.PREAGGED_FOR_REMOTE_FUSED)
                        else:
                            raise ValueError(f"Batch state {batch.state} is invalid.")
                    agged_batches_before_PRSync = batches_seeds
                    # agged_batches_after_PRSync: received pre-aggregated batches, ready to train
                    agged_batches_after_PRSync = self.batch_loader.sync_preagged_batches(
                        agged_batches_before_PRSync, 
                        async_comm=False, 
                        skip_first=self.model_handler.aggregator.skip_first
                    )
                    batch_preagged_local = agged_batches_after_PRSync[self.communicator.rank]
                    assert batch_preagged_local.state == BatchState.PREAGGED_LOCAL, f"Local pre-aggregated batch state is {batch_preagged_local.state}"
                    batch_preagged_local.set_degree(self.graph_loader)

                batch_reduced = self.model_handler.aggregator.reduce_batches(agged_batches_after_PRSync, requries_OB_grad=self._record_importance)
                batch_reduced.set_state(BatchState.FOR_TRAIN)

                with self.metric.record("Train Batch"):
                    trained_batch = self.train_batch(batch_reduced)

                # update history
                with self.metric.record("Update History"):
                    self.update_hist(trained_batch)

                loss = self.compute_loss(trained_batch)
                last_loss = loss.item()

                loss.backward()

                # Update importance scores if enabled
                if self._record_importance:
                    self.importance_updater.update_importance(
                        agged_batches_after_PRSync=agged_batches_after_PRSync,
                        agged_batches_before_PRSync=agged_batches_before_PRSync
                    )

                with self.metric.record("Average Gradients"):
                    self.average_gradients(self.model_handler.model)

                self.optimizer_step()
                
                # 记录内存使用情况
                if self.memory_profiler is not None:
                    self.memory_profiler.step()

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
        
        # 输出内存使用摘要
        if self.memory_profiler is not None and self.communicator.rank == 0:
            self.memory_profiler.print_summary()
            self.memory_profiler.save_summary()
        
        return logits, nids, last_loss
   
    def train_batch(self, batch: Batch) -> Batch:
        trained_batch = self.model_handler.model(batch)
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
        for name, param in model.named_parameters():
            try:
                param.grad.data = self.communicator.all_reduce_data(param.grad.data, 'mean')
            except:
                print(f"Parameter {name} has no gradient")
    
    def optimizer_step(self):
        epoch = self._epoch_num
        if epoch == 0 and self._SKIP_FIRST_EPOCH:
            return
        self.optimizer.step()