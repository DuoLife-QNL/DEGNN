import sys
sys.path.append("..")

from typing import Optional

import time

import torch
from torch import Tensor, layer_norm
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import ModuleList, Linear, BatchNorm1d
import dgl
import dgl.nn as dglnn

from helper.Metric import Metric
from dgl.heterograph import DGLBlock
from dgl import DGLGraph
from dgl.dataloading import DataLoader
import dgl.function as fn
from .conv import GCN2Conv
from .base import ChunkGNN
from .aggregate import GCN2Aggregator

from batch import Batch

class ChunkGNNGCN2(ChunkGNN):
    def __init__(self, 
                 in_channels,
                 hidden_channels: int,
                 out_channels: int, 
                 num_layers: int, # the layer passed here should 1 more than the given one in the model (input layer considered as 0th layer)
                 dropout: float = 0.0,
                 bias: bool = False,
                 norm: bool = True,
                 batch_norm: bool = True,
                 fuse_layer: bool = False,
    ):
        super().__init__(in_channels, hidden_channels, out_channels, num_layers)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.dropout = dropout
        self.batch_norm = batch_norm

        self._aggregator = GCN2Aggregator(fuse_layer=fuse_layer, norm=norm, skip_first=False)

        self.convs = ModuleList()
        self.bns = ModuleList()

        for layer in range(1, num_layers + 1):
            conv = GCN2Conv(hidden_channels, self.aggregator, layer + 1, alpha=0.1, lambda_=1, norm=norm, bias=bias)
            self.convs.append(conv)
            if self.batch_norm:
                self.bns.append(BatchNorm1d(hidden_channels))

        self.in_linear = Linear(in_channels, hidden_channels)
        self.out_linear = Linear(hidden_channels, out_channels)

        self.dropout = nn.Dropout(dropout)

    def __call__(self, batch: Batch) -> Batch:
        l = 0
        batch.gcn2_IB_input_projected = F.relu(self.in_linear(batch.get_input_feat('IB')))
        batch.set_input_feat(self.dropout(batch.gcn2_IB_input_projected), 'IB')
        # NOTE: OB has already been projected when filling the batch, before pre-aggregation. 

        for l in range(self.num_layers):
            self.forward_layer(l, batch)

        batch.mark_trained()
        return batch

    def forward_layer(self, layer_num: int, batch: Batch):
        assert batch.gcn2_IB_input_projected is not None, "projected_input is not initialized"
        
        if layer_num == 0:
            feat_IB = batch.get_input_feat('IB')
        else:
            feat_IB = batch.intermediate_IB_feat
        # @feat_agged has been dropout and pre-agged
        feat_agged = batch.get_agged(layer_num, get_reduced=True)
        h = self.convs[layer_num](batch.graph, feat_IB, batch.gcn2_IB_input_projected, feat_agged, batch.degree_dst)

        if self.batch_norm:
            h = self.bns[layer_num](h)
        h = F.relu(h)

        if layer_num < self.num_layers - 1:
            batch.set_IB_latest_hist(h, layer_num + 1)
            h = self.dropout(h)
            batch.set_intermediate_IB_feat(h)
        elif layer_num == self.num_layers - 1:
            # last layer, operate seperately
            h = self.dropout(h)
            h = self.out_linear(h)
            batch.set_IB_outputs(h)
            
    """
    The slicing of embeddings of input features should be done outside this function
    Return h, input_feat for first layer; return h, None for other layers
    """
    @torch.no_grad()
    def inference_forward_layer(self, layer_num: int, graph: DGLGraph, feat: Tensor, feat0: torch.Tensor):
        if layer_num == 0:
            feat0 = feat = F.relu(self.in_linear(feat))
            # No dropout in inference

        h = self.convs[layer_num](graph, feat, feat0)

        if self.batch_norm:
            h = self.bns[layer_num](h)
        h = F.relu(h)

        if layer_num == self.num_layers - 1:
            h = self.out_linear(h)

        return h, feat0
    
    @torch.no_grad()
    def model_layerwise_inference(self, g: DGLGraph, feat_in: Tensor, dataloader: DataLoader, device, buffer_device):
        # pin_memory = (buffer_device != device)
        # # ys = []
        # y0 = torch.empty(
        #     g.num_nodes(), self.hidden_channels, device=buffer_device, pin_memory=pin_memory)
        # for l in range(self.num_layers):
        #     y = torch.empty(
        #         g.num_nodes(), self.hidden_channels if l != (self.num_layers - 1) else self.out_channels,
        #         device=buffer_device, pin_memory=pin_memory)
        #     for input_nodes, output_nodes, blocks in dataloader:
        #         # Move input_nodes to the same device as feat without changing its data type
        #         input_nodes = input_nodes.to(feat.device)
        #         if l == 0:
        #             feat_in = feat[input_nodes].to(device)
        #             feat0 = feat_in
        #             h, feat0 = self.inference_forward_layer(l, blocks[0], feat_in, feat0)
        #             y0[input_nodes] = feat0.to(buffer_device)
        #         else:
        #             feat_in = feat[input_nodes].to(device)
        #             feat0 = y0[input_nodes].to(device)
        #             h, _ = self.inference_forward_layer(l, blocks[0], feat_in, feat0)

        #         # by design, our output nodes are contiguous
        #         y[output_nodes[0]:output_nodes[-1]+1] = h.to(buffer_device)
        #     # ys.append(y)
        #     feat = y
        # return y, None
        # # return y, ys

        ys = []

        g = g.to(device)
        feat_in = feat_in.to(device)
        feat0 = feat_in
        for l in range(self.num_layers): 
            if l == 0:
                feat, feat0 = self.inference_forward_layer(l, g, feat_in, feat0)
            else:
                feat, _ = self.inference_forward_layer(l, g, feat, feat0)
            
            ys.append(feat)
        return feat, ys