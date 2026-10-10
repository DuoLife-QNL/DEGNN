import sys
sys.path.append("..")

from typing import Optional

import time

import torch
from torch import Tensor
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
from .conv import SAGEConv
from .base import ChunkGNN
from .aggregate import SAGEAggregator

from batch import Batch

class ChunkGNNSAGE(ChunkGNN):
    def __init__(self, in_channels, hidden_channels: int,
                 out_channels: int, num_layers: int, dropout: float = 0.0,
                 batch_norm: bool = True,
                 bias: bool = False,
                 fuse_layer: bool = False
    ):
        super().__init__(in_channels, hidden_channels, out_channels, num_layers)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.dropout = dropout
        self.batch_norm = batch_norm

        self.convs = ModuleList()
        self.bns = ModuleList()
        self.aggregator_type = 'mean'
        for i in range(num_layers):
            in_dim = out_dim = hidden_channels
            if i == 0:
                in_dim = in_channels
            if i == num_layers - 1:
                out_dim = out_channels
            
            conv = SAGEConv(in_dim, out_dim, aggregator_type=self.aggregator_type, bias=bias)
            self.convs.append(conv)
            
            if self.batch_norm and i < num_layers - 1:
                bn = BatchNorm1d(out_dim)
                self.bns.append(bn)

        self.dropout = nn.Dropout(dropout)

        self._aggregator = SAGEAggregator(fuse_layer=fuse_layer)
        self.reset_parameters()

    def reset_parameters(self):
        if self.batch_norm:
            for bn in self.bns:
                bn.reset_parameters()

    def forward_layer(self, layer_num: int, batch: Batch):
        if layer_num == 0:
            feat_IB = batch.get_input_feat('IB')
        else:
            # l-th latest hist means the historical embedding (as input) for layer l
            feat_IB = batch.intermediate_IB_feat
        feat_agged = batch.get_agged(layer_num, get_reduced=True)
        h = self.convs[layer_num](batch.graph, feat_IB, feat_agged, batch.degree_dst)
        
        if layer_num < self.num_layers - 1:
            if self.batch_norm:
                h = self.bns[layer_num](h)
            h = F.relu(h)
            batch.set_IB_latest_hist(h, layer_num + 1)
            h = self.dropout(h)
            batch.set_intermediate_IB_feat(h)
        elif layer_num == self.num_layers - 1:
            batch.set_IB_outputs(h)
    
    def forward_layer_gas(self, layer_num: int, batch: Batch):
        # feat_IB = batch.feat_IB
        feat_OB = batch.get_feat_OB(layer_num)
        if layer_num > 0:
            feat_OB[:batch.block_OB2IB.num_dst_nodes()] = batch.feat_IB
        h = self.convs[layer_num](batch.block_OB2IB, feat_OB, None, None)
        
        if layer_num < self.num_layers - 1:
            if self.batch_norm:
                h = self.bns[layer_num](h)
            h = F.relu(h)
            h = self.dropout(h)
            
        return h
    
    @torch.no_grad()
    def inference_forward_layer(self, layer_num: int, graph: DGLGraph, feat: Tensor):
        h = self.convs[layer_num](graph, feat)

        if layer_num < self.num_layers - 1:
            if self.batch_norm:
                h = self.bns[layer_num](h)
            h = h.relu_()

        return h
    
    @torch.no_grad()
    def model_layerwise_inference(self, g: DGLGraph, feat: Tensor, dataloader: DataLoader, device, buffer_device):
        pin_memory = (buffer_device != device)
        ys = []
        for l in range(self.num_layers):
            y = torch.empty(
                g.num_nodes(), self.hidden_channels if l != (self.num_layers - 1) else self.out_channels,
                device=buffer_device, pin_memory=pin_memory)
            for input_nodes, output_nodes, blocks in dataloader:
                # Move input_nodes to the same device as feat without changing its data type
                input_nodes = input_nodes.to(feat.device)
                feat_in = feat[input_nodes].to(device)

                h = self.inference_forward_layer(l, blocks[0], feat_in)

                # by design, our output nodes are contiguous
                y[output_nodes[0]:output_nodes[-1]+1] = h.to(buffer_device)
            ys.append(y)
            feat = y
        return y, ys