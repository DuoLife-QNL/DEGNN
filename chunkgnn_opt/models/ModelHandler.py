import sys
sys.path.append(".")

import torch
from dgl import DGLGraph
from omegaconf import DictConfig

from . import ChunkGNN
from .sage import ChunkGNNSAGE as SAGE
from .gcn import ChunkGNNGCN as GCN
from .gcn2 import ChunkGNNGCN2 as GCN2
from loaders.DeviceHandler import DeviceHandler
from batch import BatchLoader

class ModelHandler(object):
    num_layers: int
    hidden_channels: int
    model_name: str
    dropout: float
    bias: bool
    norm: bool
    train_device: torch.device

    _model: ChunkGNN

    def __init__(self, conf: DictConfig, device_handler: DeviceHandler):
        params = conf.model.params

        self.model_name = conf.model.name
        self.num_layers = params.architecture.num_layers
        self.hidden_channels = params.architecture.hidden_channels
        self.dropout = params.architecture.dropout
        self.bias = params.architecture.bias
        self.norm = params.architecture.norm
        self.batch_norm = params.architecture.batch_norm
        self.train_device = device_handler.device

    def load_model(self, conf: DictConfig, in_channels: int, out_channels: int, batch_loader: BatchLoader):
        if self.model_name == "SAGE":
            self._model = SAGE(
                num_layers=self.num_layers,
                in_channels=in_channels,
                hidden_channels=self.hidden_channels,
                out_channels=out_channels,
                dropout=self.dropout,
                fuse_layer=conf.training_settings.fuse_layer,
            ).to(self.train_device)
        elif self.model_name == "GCN":
            self._model = GCN(
                in_channels=in_channels,
                hidden_channels=self.hidden_channels,
                out_channels=out_channels,
                num_layers=self.num_layers,
                dropout=self.dropout, 
                bias=self.bias,
                norm=self.norm,
                batch_norm=self.batch_norm,
                fuse_layer=conf.training_settings.fuse_layer,
            ).to(self.train_device)
        elif self.model_name == "GCN2":
            self._model = GCN2(
                in_channels=in_channels,
                hidden_channels=self.hidden_channels,
                out_channels=out_channels,
                num_layers=self.num_layers,
                dropout=self.dropout,
                bias=self.bias,
                norm=self.norm,
                batch_norm=self.batch_norm,
                fuse_layer=conf.training_settings.fuse_layer,
            ).to(self.train_device)
            batch_loader.set_in_linear(self._model.in_linear)
        else:
            raise NotImplementedError

        # Hists are not dropped out. Before used in next layer, we have to dropout them first, in fill_batch() in BatchLoader.
        batch_loader.set_dropout(self._model.dropout)
    
    def save_model(self, output_dir: str):
        torch.save(self.model.state_dict(), f"{output_dir}/model.pth")
    
    def load_ckpt(self, ckpt_path: str):
        ckpt = torch.load(ckpt_path, map_location=self.train_device)
        self._model.load_state_dict(ckpt)
    
    @property
    def aggregator(self):
        return self._model.aggregator
    
    @property
    def model(self):
        return self._model