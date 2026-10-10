import torch
from torch import nn
from torch import Tensor
from torch.nn import functional as F
from torch.nn import init

import dgl.function as fn
from dgl import DGLError
from dgl.utils import check_eq_shape, expand_as_pair
from ..aggregate import GCNAggregator

class GCNConv(nn.Module):
    _aggregator: GCNAggregator
    _in_feats: int
    _out_feats: int
    weight: nn.Parameter
    _bias: bool
    _norm: bool

    def __init__(self, in_feats, out_feats, aggregator, bias=False, norm=True):
        super(GCNConv, self).__init__()
        self._in_feats = in_feats
        self._out_feats = out_feats
        self._aggregator = aggregator
        self.weight = nn.Parameter(torch.Tensor(in_feats, out_feats))
        self._bias = bias
        self._norm = norm
        if self._bias:
            self.bias = nn.Parameter(torch.Tensor(out_feats))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        r"""

        Description
        -----------
        Reinitialize learnable parameters.

        Note
        ----
        The model parameters are initialized as in the
        `original implementation <https://github.com/tkipf/gcn/blob/master/gcn/layers.py>`__
        where the weight :math:`W^{(l)}` is initialized using Glorot uniform initialization
        and the bias is initialized to be zero.

        """
        if self.weight is not None:
            init.xavier_uniform_(self.weight)
        if self.bias is not None:
            init.zeros_(self.bias)

    def forward(self, graph, feat_raw, feat_partial_aggs = None, degs = None):
        """
        Final aggregation.

        ----
        degs: the in-degree of target nodes.
        """
        if feat_partial_aggs is not None:
            return self.forward_core_graph(graph, feat_raw, feat_partial_aggs, degs)
        elif degs is not None:
            return self.forward_sampled_graph(graph, feat_raw, degs)
        else:
            return self.forward_full_graph(graph, feat_raw)

        
    def forward_core_graph(self, graph, feat_raw, feat_partial_aggs, degs):
        with graph.local_scope():
            def pre_update_func(feats, degs):
                if self._norm in ['both', 'left']:
                    norm = torch.pow(degs, -0.5)
                    return feats * norm
                else:
                    return feats

            def post_update_func(feats, degs):
                feats = feats + feat_partial_aggs
                if self._norm in ['both', 'right']:
                    norm = torch.pow(degs, -0.5)
                    return feats * norm
                else:
                    return feats
            feat = self._aggregator.aggregate(graph, feat_raw, degs, pre_update_func=pre_update_func, post_update_func=post_update_func)

            rst = torch.matmul(feat, self.weight)

            if self._bias:
                rst = rst + self.bias

            return rst
        
    def forward_full_graph(self, graph, feat):
        with graph.local_scope():
            aggregate_fn = fn.copy_u("h", "m")
            feat_src, feat_dst = expand_as_pair(feat, graph)
            
            if self._norm in ['both', 'left']:
                degs = graph.out_degrees().to(feat_src).clamp(min=1)
                norm = torch.pow(degs, -0.5)
                shp = norm.shape + (1,) * (feat_src.dim() - 1)
                norm = torch.reshape(norm, shp)
                feat_src = feat_src * norm

            weight = self.weight

            if self._in_feats > self._out_feats:
                # mult W first to reduce the feature size for aggregation.
                if weight is not None:
                    feat_src = torch.matmul(feat_src, weight)
                graph.srcdata["h"] = feat_src
                graph.update_all(aggregate_fn, fn.sum(msg="m", out="h"))
                rst = graph.dstdata["h"]
            else:
                # aggregate first then mult W
                graph.srcdata["h"] = feat_src
                graph.update_all(aggregate_fn, fn.sum(msg="m", out="h"))
                rst = graph.dstdata["h"]
                if weight is not None:
                    rst = torch.matmul(rst, weight)

            if self._norm in ['both', 'right']:
                degs = graph.in_degrees().to(feat_dst).clamp(min=1)
                norm = torch.pow(degs, -0.5)
                shp = norm.shape + (1,) * (feat_dst.dim() - 1)
                norm = torch.reshape(norm, shp)
                rst = rst * norm
            
            if self.bias is not None:
                rst = rst + self.bias

            return rst

    def forward_sampled_graph(self, graph, feat, degs):
        if not graph.is_block:
            raise ValueError("varible graph should be a sampled block")

        with graph.local_scope():
            aggregate_fn = fn.copy_u("h", "m")
            feat_src, feat_dst = expand_as_pair(feat, graph)
            
            if self._norm:
                degs_src = degs.to(feat_src).clamp(min=1)
                norm = torch.pow(degs_src, -0.5)
                feat_src = feat_src * norm

            weight = self.weight

            if self._in_feats > self._out_feats:
                # mult W first to reduce the feature size for aggregation.
                if weight is not None:
                    feat_src = torch.matmul(feat_src, weight)
                graph.srcdata["h"] = feat_src
                graph.update_all(aggregate_fn, fn.sum(msg="m", out="h"))
                rst = graph.dstdata["h"]
            else:
                # aggregate first then mult W
                graph.srcdata["h"] = feat_src
                graph.update_all(aggregate_fn, fn.sum(msg="m", out="h"))
                rst = graph.dstdata["h"]
                if weight is not None:
                    rst = torch.matmul(rst, weight)

            if self._norm:
                degs_dst = degs[:graph.num_dst_nodes()].to(feat_dst).clamp(min=1)
                norm = torch.pow(degs_dst, -0.5)
                rst = rst * norm
            
            if self.bias is not None:
                rst = rst + self.bias

            return rst