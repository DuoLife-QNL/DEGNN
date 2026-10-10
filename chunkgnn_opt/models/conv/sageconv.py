"""Torch Module for GraphSAGE layer"""
# pylint: disable= no-member, arguments-differ, invalid-name
import torch
from torch import nn
from torch import Tensor
from torch.nn import functional as F
from torch.nn import init

import dgl.function as fn
from dgl import DGLError
from dgl.utils import check_eq_shape, expand_as_pair


class SAGEConv(nn.Module):
    r"""GraphSAGE layer from `Inductive Representation Learning on
    Large Graphs <https://arxiv.org/pdf/1706.02216.pdf>`__

    .. math::
        h_{\mathcal{N}(i)}^{(l+1)} &= \mathrm{aggregate}
        \left(\{h_{j}^{l}, \forall j \in \mathcal{N}(i) \}\right)

        h_{i}^{(l+1)} &= \sigma \left(W \cdot \mathrm{concat}
        (h_{i}^{l}, h_{\mathcal{N}(i)}^{l+1}) \right)

        h_{i}^{(l+1)} &= \mathrm{norm}(h_{i}^{(l+1)})

    If a weight tensor on each edge is provided, the aggregation becomes:

    .. math::
        h_{\mathcal{N}(i)}^{(l+1)} = \mathrm{aggregate}
        \left(\{e_{ji} h_{j}^{l}, \forall j \in \mathcal{N}(i) \}\right)

    where :math:`e_{ji}` is the scalar weight on the edge from node :math:`j` to node :math:`i`.
    Please make sure that :math:`e_{ji}` is broadcastable with :math:`h_j^{l}`.

    Parameters
    ----------
    in_feats : int, or pair of ints
        Input feature size; i.e, the number of dimensions of :math:`h_i^{(l)}`.

        SAGEConv can be applied on homogeneous graph and unidirectional
        `bipartite graph <https://docs.dgl.ai/generated/dgl.bipartite.html?highlight=bipartite>`__.
        If the layer applies on a unidirectional bipartite graph, ``in_feats``
        specifies the input feature size on both the source and destination nodes.  If
        a scalar is given, the source and destination node feature size would take the
        same value.

        If aggregator type is ``gcn``, the feature size of source and destination nodes
        are required to be the same.
    out_feats : int
        Output feature size; i.e, the number of dimensions of :math:`h_i^{(l+1)}`.
    aggregator_type : str
        Aggregator type to use (``mean``, ``gcn``, ``pool``, ``lstm``).
    feat_drop : float
        Dropout rate on features, default: ``0``.
    bias : bool
        If True, adds a learnable bias to the output. Default: ``True``.
    norm : callable activation function/layer or None, optional
        If not None, applies normalization to the updated node features.
    activation : callable activation function/layer or None, optional
        If not None, applies an activation function to the updated node features.
        Default: ``None``.

    Examples
    --------
    >>> import dgl
    >>> import numpy as np
    >>> import torch as th
    >>> from dgl.nn import SAGEConv

    >>> # Case 1: Homogeneous graph
    >>> g = dgl.graph(([0,1,2,3,2,5], [1,2,3,4,0,3]))
    >>> g = dgl.add_self_loop(g)
    >>> feat = th.ones(6, 10)
    >>> conv = SAGEConv(10, 2, 'pool')
    >>> res = conv(g, feat)
    >>> res
    tensor([[-1.0888, -2.1099],
            [-1.0888, -2.1099],
            [-1.0888, -2.1099],
            [-1.0888, -2.1099],
            [-1.0888, -2.1099],
            [-1.0888, -2.1099]], grad_fn=<AddBackward0>)

    >>> # Case 2: Unidirectional bipartite graph
    >>> u = [0, 1, 0, 0, 1]
    >>> v = [0, 1, 2, 3, 2]
    >>> g = dgl.heterograph({('_N', '_E', '_N'):(u, v)})
    >>> u_fea = th.rand(2, 5)
    >>> v_fea = th.rand(4, 10)
    >>> conv = SAGEConv((5, 10), 2, 'mean')
    >>> res = conv(g, (u_fea, v_fea))
    >>> res
    tensor([[ 0.3163,  3.1166],
            [ 0.3866,  2.5398],
            [ 0.5873,  1.6597],
            [-0.2502,  2.8068]], grad_fn=<AddBackward0>)
    """

    def __init__(
        self,
        in_feats,
        out_feats,
        aggregator_type = 'mean',
        bias=False,
    ):
        super(SAGEConv, self).__init__()
        valid_aggre_types = {"mean", "gcn", "pool", "lstm"}
        if aggregator_type not in valid_aggre_types:
            raise DGLError(
                "Invalid aggregator_type. Must be one of {}. "
                "But got {!r} instead.".format(
                    valid_aggre_types, aggregator_type
                )
            )

        self._in_src_feats, self._in_dst_feats = expand_as_pair(in_feats)
        self._out_feats = out_feats
        self._aggre_type = aggregator_type
        self._bias = bias


        # aggregator type: mean/pool/lstm/gcn
        if aggregator_type == "pool":
            self.fc_pool = nn.Linear(self._in_src_feats, self._in_src_feats)
        if aggregator_type == "lstm":
            self.lstm = nn.LSTM(
                self._in_src_feats, self._in_src_feats, batch_first=True
            )

        self.fc_neigh = nn.Linear(self._in_src_feats, out_feats, bias=self._bias)

        if aggregator_type != "gcn":
            self.fc_self = nn.Linear(self._in_dst_feats, out_feats, bias=True)
        
        if self._bias:
            self.bias = nn.Parameter(torch.Tensor(out_feats))
        else:
            self.register_buffer("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        r"""

        Description
        -----------
        Reinitialize learnable parameters.

        Note
        ----
        The linear weights :math:`W^{(l)}` are initialized using Glorot uniform initialization.
        The LSTM module is using xavier initialization method for its weights.
        """
        gain = init.calculate_gain("relu")
        if self._aggre_type == "pool":
            init.xavier_uniform_(self.fc_pool.weight, gain=gain)
        if self._aggre_type == "lstm":
            self.lstm.reset_parameters()
        if self._aggre_type != "gcn":
            init.xavier_uniform_(self.fc_self.weight, gain=gain)
        init.xavier_uniform_(self.fc_neigh.weight, gain=gain)

        if self._bias:
            init.zeros_(self.bias)

    def aggregate(self, graph, feat):
        msg_fn = fn.copy_u("h", "m")
        # Message Passing
        if self._aggre_type == "mean":
            graph.srcdata["h"] = feat
            graph.update_all(msg_fn, fn.sum("m", "neigh"))

        else:
            raise KeyError(
                "Aggregator type {} not recognized.".format(
                    self._aggre_type
                )
            )
        
        return graph.dstdata["neigh"]
    
    
    def NN_neigh(self, feat: Tensor):
        return self.fc_neigh(feat)

    def NN_self(self, feat: Tensor):
        return self.fc_self(feat)        
    
    def res_NN(self, feat_self, feat_neigh):
        rst = self.NN_self(feat_self) + self.NN_neigh(feat_neigh)

        return rst
    
    def res_NN_noLin(self, feat_self, feat_neigh):
        rst = self.NN_self(feat_self) + feat_neigh

        return rst

    def forward(self, graph, feat_raw, feat_partial_aggs = None, degs = None):
        if feat_partial_aggs is not None:
            return self.forward_core_graph(graph, feat_raw, feat_partial_aggs, degs)
        else:
            return self.forward_full_graph(graph, feat_raw)

        
    def forward_core_graph(self, graph, feat_raw, feat_partial_aggs, degs):
        with graph.local_scope():
            h_self = feat_raw
            feat_src = feat_raw

            # Determine whether to apply linear transformation before message passing A(XW)
            # lin_before_mp = self._in_src_feats > self._out_feats
            lin_before_mp = False

            if lin_before_mp:
                feat = self.NN_neigh(feat_src)
                feat_partial_aggs = self.NN_neigh(feat_partial_aggs)
            else:
                feat = feat_src
            h_neigh = self.aggregate(graph, feat)

            # Reduce
            h_neigh = h_neigh + feat_partial_aggs
            h_neigh = torch.div(h_neigh, degs)

            if not lin_before_mp:
                rst = self.res_NN(h_self, h_neigh)
            else:
                rst = self.res_NN_noLin(h_self, h_neigh)
            
            if self._bias:
                rst = rst + self.bias

            return rst
        
    def forward_full_graph(self, graph, feat):
        with graph.local_scope():
            if graph.is_block:
                h_self = feat[:graph.num_dst_nodes()]
            else:
                h_self = feat
            feat_src = feat
            msg_fn = fn.copy_u("h", "m")

            # Determine whether to apply linear transformation before message passing A(XW)
            lin_before_mp = self._in_src_feats > self._out_feats

            graph.srcdata["h"] = (
                self.fc_neigh(feat_src) if lin_before_mp else feat_src
            )
            graph.update_all(msg_fn, fn.mean("m", "neigh"))
            h_neigh = graph.dstdata["neigh"]
            if not lin_before_mp:
                h_neigh = self.fc_neigh(h_neigh)

            rst = self.fc_self(h_self) + h_neigh
            
            if self._bias:
                rst = rst + self.bias

            return rst
        