from typing import Optional, Callable, Union
from omegaconf import DictConfig
from logging import Logger

import torch
import copy
from torch import Tensor
import dgl
from dgl import DGLGraph
from dgl.heterograph import DGLBlock
import numpy as np
from sklearn.metrics import roc_auc_score

from models import ModelHandler
from loaders import DeviceHandler, GlobalGraphLoader, FeatHandler, LocalGraphLoader

class Evaluator(object):
    graph: DGLGraph
    feat: Tensor
    labels: Tensor
    train_mask: Tensor
    val_mask: Tensor
    test_mask: Tensor
    
    device_handler: DeviceHandler
    graph_loader: Union[GlobalGraphLoader, LocalGraphLoader]
    model_handler: ModelHandler
    inf_batch_size: int
    evaluation_metric: Callable[..., float]

    stored_logits: Tensor

    best_val_acc: float = 0.
    final_test_acc: float = 0.
    best_test_acc: float = 0.

    inf_method: str = 'layerwise'

    logger: Logger

    def __init__(self, conf: DictConfig, device_handler: DeviceHandler, graph_loader: Union[GlobalGraphLoader, LocalGraphLoader], model_handler: ModelHandler, feat_handler: FeatHandler, logger: Logger) -> None:
        self.device_handler = device_handler
        self.graph_loader = graph_loader
        self.graph = graph_loader.graph
        self.feat = feat_handler.get_input_feats()
        self.labels = graph_loader.get_labels()
        self.train_mask = graph_loader.train_mask
        self.val_mask = graph_loader.val_mask
        self.test_mask = graph_loader.test_mask

        if isinstance(graph_loader, LocalGraphLoader):
            self.stored_logits = torch.empty((graph_loader.num_inner_nodes, graph_loader.out_channels), device=device_handler.device)
        
        self.inference_batch_size = conf.model.params.inference_batch_size
        self.inf_method = conf.model.params.inference_method
        self.model_handler = model_handler

        evaluation_method = conf.dataset.eval_metric
        if evaluation_method == 'accuracy':
            self.evaluate_metric = self.compute_acc
        elif evaluation_method == 'micro-f1' or evaluation_method == 'f1-score':
            self.evaluate_metric = self.compute_micro_f1
        elif evaluation_method == 'auc-roc':
            self.evaluate_metric = self.compute_auc_roc
        else:
            raise NotImplementedError
        
        self.logger = logger

    def compute_acc(self, logits: torch.Tensor, y: torch.Tensor,
                     mask: Optional[torch.Tensor] = None) -> float:
        logits = logits.to(self.device_handler.inference_buffer_device)
        y = y.to(self.device_handler.inference_buffer_device)
        mask = mask.to(self.device_handler.inference_buffer_device)
        if mask is not None:
            logits, y = logits[mask], y[mask]

        assert(y.dim() == 1)
        return int(logits.argmax(dim=-1).eq(y).sum()) / y.size(0)


    def compute_micro_f1(self, logits: torch.Tensor, y: torch.Tensor,
                     mask: Optional[torch.Tensor] = None) -> float:
        logits = logits.to(self.device_handler.inference_buffer_device)
        y = y.to(self.device_handler.inference_buffer_device)
        mask = mask.to(self.device_handler.inference_buffer_device)
        if mask is not None:
            logits, y = logits[mask], y[mask]

        assert(y.dim() > 1)
        y_pred = logits > 0
        y_true = y > 0.5

        tp = int((y_true & y_pred).sum())
        fp = int((~y_true & y_pred).sum())
        fn = int((y_true & ~y_pred).sum())

        try:
            precision = tp / (tp + fp)
            recall = tp / (tp + fn)
            return 2 * (precision * recall) / (precision + recall)
        except ZeroDivisionError:
            return 0.
    
    def compute_auc_roc(self, logits: torch.Tensor, y: torch.Tensor,
                     mask: Optional[torch.Tensor] = None) -> float:
        if self.device_handler.inference_buffer_device != torch.device('cpu'):
            raise NotImplementedError
        logits = logits.to(self.device_handler.inference_buffer_device)
        y = y.to(self.device_handler.inference_buffer_device)
        mask = mask.to(self.device_handler.inference_buffer_device)
        if mask is not None:
            logits, y = logits[mask], y[mask]
        if y.dim() == 1:
            raise NotImplementedError
        else:
            if isinstance(logits, torch.Tensor):
                logits = logits.detach().cpu().numpy()
            if isinstance(y, torch.Tensor):
                y = y.detach().cpu().numpy()
            return self._auc_roc(y, logits)
    
    def _auc_roc(self, y_true, y_pred) -> float:
        rocauc_list = []

        for i in range(y_true.shape[1]):
            #AUC is only defined when there is at least one positive data.
            if np.sum(y_true[:,i] == 1) > 0 and np.sum(y_true[:,i] == 0) > 0:
                is_labeled = y_true[:,i] == y_true[:,i]
                rocauc_list.append(roc_auc_score(y_true[is_labeled,i], y_pred[is_labeled,i]))

        if len(rocauc_list) == 0:
            raise RuntimeError('No positively labeled data available. Cannot compute ROC-AUC.')

        return sum(rocauc_list)/len(rocauc_list)
    
    def evaluate(self):
        model = copy.deepcopy(self.model_handler.model)
        model = model.to(self.device_handler.inference_device)
        model.eval()
        
        if self.inf_method == 'layerwise':
            out, _ = model.layerwise_inference(self.graph, self.feat, self.device_handler.inference_device, self.device_handler.inference_buffer_device, self.inference_batch_size)
        elif self.inf_method == 'full-batch':
            raise NotImplementedError
        else:
            raise NotImplementedError

        train_acc = self.evaluate_metric(out, self.labels, self.train_mask)
        val_acc = self.evaluate_metric(out, self.labels, self.val_mask)
        test_acc = self.evaluate_metric(out, self.labels, self.test_mask)

        if test_acc > self.best_test_acc:
            self.best_test_acc = test_acc

        if val_acc > self.best_val_acc:
            self.best_val_acc = val_acc
            self.final_test_acc = test_acc

        return train_acc, val_acc, test_acc, self.final_test_acc, self.best_test_acc
    
    def evaluate_and_show(self, epoch, with_trained_logits: bool = False):
        if with_trained_logits:
            train_acc, val_acc, test_acc, final_test_acc, best_test = self.evaluate_with_trained_logits()
        else:
            train_acc, val_acc, test_acc, final_test_acc, best_test = self.evaluate()
        self.logger.info(f'Epoch: {epoch:03d}, Train: {train_acc:.4f}, Val: {val_acc:.4f}, '
                     f'Test: {test_acc:.4f}, Final: {final_test_acc:.4f}, BestTest: {best_test: .4f}')

        return train_acc, val_acc, test_acc, final_test_acc, best_test
        
        
    def store(self, logits: Tensor, nids: Tensor):
        self.stored_logits[nids] = logits

    def evaluate_with_trained_logits(self):
        train_acc = self.evaluate_metric(self.stored_logits, self.labels, self.train_mask)
        val_acc = self.evaluate_metric(self.stored_logits, self.labels, self.val_mask)
        test_acc = self.evaluate_metric(self.stored_logits, self.labels, self.test_mask)

        if test_acc > self.best_test_acc:
            self.best_test_acc = test_acc

        if val_acc > self.best_val_acc:
            self.best_val_acc = val_acc
            self.final_test_acc = test_acc

        return train_acc, val_acc, test_acc, self.final_test_acc, self.best_test_acc
