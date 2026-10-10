import sys
sys.path.append(".")
from typing import Union, List, Optional, Callable

import torch
from torch import Tensor
from dgl import DGLGraph
from dgl.heterograph import DGLBlock
import dgl.function as fn

from batch import Batch, BatchList, BatchState


class Aggregator(object):
    partial_agg_type: str
    full_agg_type: str
    _FUSE_LAYER: bool
    skip_first: bool = False
    start: int = 0

    def __init__(self, partial_agg_type: str, full_agg_type: str, fuse_layer: bool = False):
        self.partial_agg_type = partial_agg_type
        self.full_agg_type = full_agg_type
        self._FUSE_LAYER = fuse_layer

    def _reduce_tensor(self, tensors: List[Tensor]) -> Tensor:
        return torch.stack(tensors, dim=0).sum(dim=0)
    
    def reduce_batches(self, batches: BatchList, requries_OB_grad: bool = False) -> Batch:
        for batch in batches:
            if batch.state == BatchState.PREAGGED_LOCAL:
                reduced_batch = batch
                num_layers = batch.num_layers
        
        start = 0 if not self.skip_first else 1
        for layer in range(start, num_layers):
            agged_feats = []
            for i, batch in enumerate(batches):
                agged_feat = batch.get_agged(layer)
                if requries_OB_grad:
                    if batch.state != BatchState.PREAGGED_LOCAL:
                        agged_feat.requires_grad_()
                    batch.set_agged(agged_feat, layer, set_reduced=False)
                agged_feats.append(agged_feat)

            reduced_agged_feat = self._reduce_tensor(agged_feats)
            reduced_batch.set_agged(reduced_agged_feat, layer, set_reduced=True)

        return reduced_batch
    
    def preagg(self, batch: Union[BatchList, Batch]) -> None:
        if isinstance(batch, Batch):
            self.preagg_batch(batch)
        elif isinstance(batch, BatchList):
            for b in batch:
                self.preagg_batch(b)
    
    def preagg_batch(self, batch: Batch):
        if self._FUSE_LAYER:
            self.preagg_batch_layer_fused(batch)
        else:
            self.preagg_batch_naive(batch)
    
    def preagg_batch_naive(self, batch: Batch):
        raise NotImplementedError("Naive pre-aggregation is not implemented for this aggregator")
    
    def preagg_batch_layer_fused(self, batch: Batch):
        raise NotImplementedError("Layer-fused pre-aggregation is not implemented for this aggregator")
    
    def aggregate(self, graph: Union[DGLBlock, DGLGraph], feats: Tensor, agg_type: str = 'sum', degs: Tensor = None):
        raise NotImplementedError("Aggregate is not implemented for this aggregator")

class SAGEAggregator(Aggregator):
    def __init__(self, fuse_layer: bool = False):
        super().__init__('sum', 'mean', fuse_layer)

    def aggregate(self, graph: Union[DGLBlock, DGLGraph], feats: Tensor, agg_type: str = 'sum', degs: Tensor = None):
        msg_fn = fn.copy_u("h", "m")
        if agg_type == 'mean':
            agg_func = fn.mean('m', 'h_neigh')
        elif agg_type == 'sum':
            agg_func = fn.sum('m', 'h_neigh')
        
        with graph.local_scope():
            graph.srcdata['h'] = feats
            graph.update_all(msg_fn, agg_func)
            return graph.dstdata['h_neigh']
        
    def preagg_batch_naive(self, batch: Batch):
        for layer in range(self.start, batch.num_layers):
            if layer == 0:
                feat = batch.get_input_feat('OB')
            else:
                feat = batch.get_OB_hist(layer)
            agged_feat = self.aggregate(batch.block_OB2IB, feat, agg_type=self.partial_agg_type)
            batch.set_agged(agged_feat, layer, set_reduced=False)

    def preagg_batch_layer_fused(self, batch: Batch):
        feats = []
        dims = []
        for layer in range(self.start, batch.num_layers):
            if layer == 0:
                feat = batch.get_input_feat('OB')
            else:
                feat = batch.get_OB_hist(layer)
            feats.append(feat)
            dims.append(feat.shape[1])
        feat = torch.cat(feats, dim=1)
        agged_feats = self.aggregate(batch.block_OB2IB, feat, agg_type=self.partial_agg_type)
        
        for layer in range(self.start, batch.num_layers):
            agged_feat = agged_feats[:, sum(dims[:layer]):sum(dims[:layer+1])].contiguous()
            batch.set_agged(agged_feat, layer, set_reduced=False)
        

class GCNAggregator(Aggregator):
    _norm: bool

    def __init__(self, norm: bool = True, fuse_layer: bool = False, skip_first = False):
        super().__init__('sum', 'sum', fuse_layer)
        self.skip_first = skip_first
        self.start = 0 if not skip_first else 1
        self._norm = norm

    def aggregate(self, graph: Union[DGLBlock, DGLGraph], feats: Tensor, degs: Tensor, agg_type: Optional[str] = 'sum', pre_update_func: Optional[Callable[[Tensor, Tensor], Tensor]] = None, post_update_func: Optional[Callable[[Tensor, Tensor], Tensor]] = None):
        """
        Used for pre-aggregation
        ---
        degs:  is the out degrees of the source nodes of the graph.
        """
        msg_fn = fn.copy_u("h", "m")
        if agg_type == 'mean':
            agg_func = fn.mean('m', 'h_neigh')
        elif agg_type == 'sum':
            agg_func = fn.sum('m', 'h_neigh')
        
        with graph.local_scope():
            if pre_update_func is not None:
                graph.srcdata['h'] = pre_update_func(feats, degs)
            else:
                graph.srcdata['h'] = feats
            graph.update_all(msg_fn, agg_func)
            if post_update_func is not None:
                graph.dstdata['h_neigh'] = post_update_func(graph.dstdata['h_neigh'], degs)

            return graph.dstdata['h_neigh']
        
    def preagg_batch_naive(self, batch: Batch):
        for layer in range(self.start, batch.num_layers):
            if layer == 0:
                feat = batch.get_input_feat('OB')
            else:
                feat = batch.get_OB_hist(layer)
            degs = batch.degree_src if self._norm else None

            def pre_update_func(feats, degs):
                if self._norm in ['both', 'left']:
                    norm = torch.pow(degs, -0.5)
                    return feats * norm
                else:
                    return feats
            agged_feat = self.aggregate(batch.block_OB2IB, feat, degs, pre_update_func=pre_update_func)
            batch.set_agged(agged_feat, layer, set_reduced=False)

    def preagg_batch_layer_fused(self, batch: Batch):
        raise NotImplementedError("Layer-fused pre-aggregation is no longer supported for GCN")

class GCN2Aggregator(Aggregator):
    _norm: bool

    def __init__(self, norm: bool = True, fuse_layer: bool = False, skip_first = False):
        super().__init__('sum', 'sum', fuse_layer)
        self.skip_first = skip_first
        self.start = 0 if not skip_first else 1
        self._norm = norm

    def aggregate(self, graph: Union[DGLBlock, DGLGraph], feats: Tensor, degs: Tensor, agg_type: Optional[str] = 'sum', pre_update_func: Optional[Callable[[Tensor, Tensor], Tensor]] = None, post_update_func: Optional[Callable[[Tensor, Tensor], Tensor]] = None):
        """
        Used for pre-aggregation
        ---
        degs:  is the out degrees of the source nodes of the graph.
        """
        msg_fn = fn.copy_u("h", "m")
        if agg_type == 'mean':
            agg_func = fn.mean('m', 'h_neigh')
        elif agg_type == 'sum':
            agg_func = fn.sum('m', 'h_neigh')
        
        with graph.local_scope():
            if pre_update_func is not None:
                graph.srcdata['h'] = pre_update_func(feats, degs)
            else:
                graph.srcdata['h'] = feats

            graph.update_all(msg_fn, agg_func)

            if post_update_func is not None:
                graph.dstdata['h_neigh'] = post_update_func(graph.dstdata['h_neigh'], degs)

            return graph.dstdata['h_neigh']
        
    def preagg_batch_naive(self, batch: Batch):
        for layer in range(self.start, batch.num_layers):
            if layer == 0:
                feat = batch.get_input_feat('OB')
            else:
                feat = batch.get_OB_hist(layer)
            degs = batch.degree_src if self._norm else None

            def pre_update_func(feats, degs):
                if self._norm in ['both', 'left']:
                    norm = torch.pow(degs, -0.5)
                    return feats * norm
                else:
                    return feats

            agged_feat = self.aggregate(batch.block_OB2IB, feat, degs, pre_update_func=pre_update_func)
            batch.set_agged(agged_feat, layer, set_reduced=False)

    def preagg_batch_layer_fused(self, batch: Batch):
        raise NotImplementedError("Layer-fused pre-aggregation is no longer supported for GCN2")

