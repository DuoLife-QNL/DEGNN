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
from .conv import GCNConv
from .base import ChunkGNN
from .aggregate import GCNAggregator

from batch import Batch

class ChunkGNNGCN(ChunkGNN):
    norm: bool

    def __init__(self, in_channels, hidden_channels: int,
                 out_channels: int, num_layers: int, dropout: float = 0.0,
                 bias: bool = False,
                 norm: bool = True,
                 batch_norm: bool = True,
                 fuse_layer: bool = False,
    ):
        super().__init__(in_channels, hidden_channels, out_channels, num_layers)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.dropout = dropout
        self.norm = norm
        self.batch_norm = batch_norm

        self._aggregator = GCNAggregator(fuse_layer=fuse_layer, norm=norm)

        self.convs = ModuleList()
        self.bns = ModuleList()

        for i in range(num_layers):
            in_dim = out_dim = hidden_channels
            if i == 0:
                in_dim = in_channels
            if i == num_layers - 1:
                out_dim = out_channels
            
            conv = GCNConv(in_dim, out_dim, aggregator=self.aggregator, bias=bias, norm=norm)
            self.convs.append(conv)

            if self.batch_norm and i < num_layers - 1:
                bn = BatchNorm1d(out_dim)
                self.bns.append(bn)

        self.dropout = nn.Dropout(dropout)

        self.reset_parameters()

    def reset_parameters(self):
        if self.batch_norm:
            for bn in self.bns:
                bn.reset_parameters()

    def forward_layer(self, layer_num: int, batch: Batch):
        if layer_num == 0:
            feat_IB = batch.get_input_feat('IB')
        else:
            feat_IB = batch.intermediate_IB_feat
        # @feat_agged has been dropout and pre-agged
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
            feat_OB[:batch.block_OB2IB.num_dst_nodes()] = batch.feat_IB # use latest activation as feature
        h = self.convs[layer_num](batch.block_OB2IB, feat_OB, None, batch.degree_src)
        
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
    
    # @torch.no_grad()
    # def layerwise_inference(self, g, x, batch_size, device):
    #     """
    #     Inference with the GCN model on full neighbors (i.e. without neighbor sampling).
    #     g : the entire graph.
    #     x : the input of entire node set.

    #     The inference code is written in a fashion that it could handle any number of nodes and
    #     layers.
    #     """
    #     nodes = torch.arange(g.num_nodes())
    #     ys = []
    #     for l, layer in enumerate(self.layers):
    #         y = torch.zeros(
    #             g.num_nodes(),
    #             self.n_hidden if l != len(self.layers) - 1 else self.n_classes,
    #         )

    #         for start in range(0, len(nodes), batch_size):
    #             end = start + batch_size
    #             batch_nodes = nodes[start:end]
    #             block = dgl.to_block(
    #                 dgl.in_subgraph(g, batch_nodes), batch_nodes
    #             )
    #             block = block.int().to(device)
    #             induced_nodes = block.srcdata[dgl.NID]

    #             h = x[induced_nodes].to(device)
    #             h_dst = h[: block.number_of_dst_nodes()]
    #             h = layer(block, (h, h_dst))

    #             y[start:end] = h.cpu()

    #         ys.append(y)
    #         x = y
    #     return y, ys
