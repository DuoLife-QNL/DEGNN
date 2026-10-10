import torch
from torch import Tensor

import sys
sys.path.append("..")

from torch.utils.data import DataLoader as TorchDataLoader
import torch.profiler
from helper import Metric

import dgl
from dgl.heterograph import DGLBlock
from dgl import DGLGraph
from dgl.dataloading import DataLoader, MultiLayerFullNeighborSampler

from batch import Batch
from .aggregate import Aggregator

class ChunkGNN(torch.nn.Module):
    in_channels: int
    hidden_channels: int
    out_channels: int
    num_layers: int
    _aggregator: Aggregator

    @property
    def aggregator(self):
        return self._aggregator

    def __init__(self, in_channels, hidden_channels: int,
                 out_channels: int, num_layers: int):
        super().__init__()

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers

    def __call__(self, batch: Batch) -> Batch:
        for l in range(self.num_layers):
            # history setting operation is moved in model, since it has to be done before dropout
            self.forward_layer(l, batch)

        batch.mark_trained()
        return batch

    def forward_layer(self, layer_num: int, batch: Batch):
        raise NotImplementedError

    @torch.no_grad()
    def layerwise_inference(self, g: dgl.DGLGraph, feat: Tensor, device, buffer_device, batch_size: int):
        """
        Perform the full-graph inference layer by layer.
        
        Arg: 
            node_batch_size: The number of nodes in a batch, different from the number of partitions 
                used in training.
        """
        sampler = MultiLayerFullNeighborSampler(1)
        dataloader = DataLoader(
                g, torch.arange(g.num_nodes()).to(g.device), sampler, device=device,
                batch_size=batch_size, shuffle=False, drop_last=False,
                num_workers=0)
        y, ys = self.model_layerwise_inference(g, feat, dataloader, device, buffer_device)

        return y, ys