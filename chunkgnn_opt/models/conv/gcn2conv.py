import math
import torch
from torch import nn
from torch import Tensor
from torch.nn import functional as F
from torch.nn import init

import dgl.nn as dglnn
import dgl.function as fn
from dgl import DGLError
from dgl.heterograph import DGLBlock
from ..aggregate import Aggregator

class GCN2Conv(nn.Module):
    _aggregator: Aggregator

    def __init__(
            self, 
            in_feats: int,
            aggregator: Aggregator,
            layer: int,
            alpha: float,
            lambda_: float = 1,
            bias: bool = True,
            norm: str = 'both',
            aggregator_type: str = 'sum'
    ):
        super().__init__()
        self._in_feats = in_feats
        self._aggregator = aggregator
        self.alpha = alpha
        self.beta = math.log(lambda_ / layer + 1)
        self._norm = norm
        self._aggregator_type = aggregator_type
        self._bias = bias
        if self._bias:
            self.bias = nn.Parameter(torch.Tensor(self._in_feats))
        else:
            self.register_parameter("bias", None)
        self.weight = nn.Parameter(torch.Tensor(self._in_feats, self._in_feats))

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

    def forward(self, graph, feat_raw, feat_0, feat_partial_aggs = None, degs = None):
        """
        Final aggregation.

        ----
        degs: the in-degree of target nodes.
        """
        if feat_partial_aggs is not None:
            return self.forward_core_graph(graph, feat_raw, feat_0, feat_partial_aggs, degs)
        elif degs is not None:
            return self.forward_sampled_graph(graph, feat_raw, feat_0, degs)
        else:
            return self.forward_full_graph(graph, feat_raw, feat_0)

        
    def forward_core_graph(self, graph, feat_raw, feat_0, feat_partial_aggs, degs):
        with graph.local_scope():
            def pre_update_func(src_feats, degs):
                if self._norm in ['both', 'left']:
                    norm = torch.pow(degs, -0.5)
                    return src_feats * norm
                else:
                    return src_feats
            
            def post_update_func(dst_feats, degs):
                dst_feats = dst_feats + feat_partial_aggs
                if self._norm in ['both', 'right']:
                    norm = torch.pow(degs, -0.5)
                    return dst_feats * norm
                else:
                    return dst_feats

            feat = self._aggregator.aggregate(graph, feat_raw, degs, agg_type=self._aggregator_type, pre_update_func=pre_update_func, post_update_func=post_update_func)

            # scale
            feat = feat * (1 - self.alpha)

            # residual
            feat_0 = feat_0 * self.alpha
            feat_sum = feat + feat_0

            feat_proj_sum = torch.matmul(feat_sum, self.weight)

            rst = (1 - self.beta) * feat_sum + self.beta * feat_proj_sum

            if self._bias:
                rst = rst + self.bias

            return rst

        
    def forward_full_graph(self, graph: DGLBlock, feat: Tensor, feat_0: Tensor):
        with graph.local_scope():
            if self._norm in ['both', 'left']:
                # normalize to get smoothed representation

                degs = graph.out_degrees().to(feat).clamp(min=1)
                norm = torch.pow(degs, -0.5)
                norm = norm.to(feat.device).unsqueeze(1)
                
                feat = feat * norm

            graph.srcdata["h"] = feat
            msg_func = fn.copy_u("h", "m")
            if self._aggregator_type == 'mean':
                graph.update_all(msg_func, fn.mean("m", "h"))
            else:
                graph.update_all(msg_func, fn.sum("m", "h"))
            feat = graph.dstdata["h"]

            if self._norm in ['both', 'right']:
                degs = graph.in_degrees().to(feat).clamp(min=1)
                norm = torch.pow(degs, -0.5)
                norm = norm.to(feat.device).unsqueeze(1)
                feat = feat * norm
            
            # scale
            feat = feat * (1 - self.alpha)

            # initial residual connection to the first layer
            feat_0 = feat_0[: feat.size(0)] * self.alpha
            feat_sum = feat + feat_0

            feat_proj_sum = torch.matmul(feat_sum, self.weight)

            rst = (1 - self.beta) * feat_sum + self.beta * feat_proj_sum

            if self._bias:
                rst = rst + self.bias

            return rst