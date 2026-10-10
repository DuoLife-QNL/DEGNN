import sys
sys.path.append(".")
import os

from typing import Tuple, Dict, Union, List
import math
import torch
from torch import Tensor
from helper.utils import load_data, load_partition, graph_partition, load_partition_from_shm, load_data_from_shm
import dgl
import hydra
from hydra.types import RunMode
from dgl import DGLGraph
from omegaconf import DictConfig

from .DeviceHandler import DeviceHandler
from .FeatHandler import FeatHandler

class DatasetLoader(object):
    dataset_name: str
    dataset_path: str

    multi_label: bool
    read_from_shm: bool

    def __init__(self, conf: DictConfig):
        self.dataset_name = conf.dataset.name
        self.dataset_path = conf.dataset.dataset_path
        self.multi_label = conf.dataset.multilabel
        self.read_from_shm = conf.exp_settings.read_from_shm

    def _load_dataset(self):
        if self.read_from_shm:
            pid = os.getpid()
            return load_data_from_shm(self.dataset_name, self.dataset_path, pid)
        else:
            return load_data(self.dataset_name, self.dataset_path)
        
class GraphLoader(DatasetLoader):
    device_handler: DeviceHandler

    _graph: DGLGraph
    _train_idx: Tensor
    _val_idx: Tensor
    _test_idx: Tensor
    _train_mask: Tensor
    _val_mask: Tensor
    _test_mask: Tensor
    _labels: Tensor
    out_channels: int

    def __init__(self, conf: DictConfig, device_handler: DeviceHandler):
        super().__init__(conf)
        self.device_handler = device_handler
    
    
    def load_graph(self, feat_loader: FeatHandler):
        raise NotImplementedError

    @property
    def device(self):
        return self.device_handler.device
    
    @property
    def train_idx(self):
        return self._train_idx
    
    @property
    def num_train_nodes(self):
        return self._train_idx.shape[0]
    
    @property
    def num_total_nodes(self):
        return self.graph.number_of_nodes()

    @property
    def train_mask(self):
        return self._train_mask

    @property
    def val_mask(self):
        return self._val_mask

    @property
    def test_mask(self):
        return self._test_mask
        
    @property
    def graph(self):
        return self._graph
    
    def get_labels(self, nodes: Tensor = None) -> torch.Tensor:
        if nodes is not None:
            return self._labels[nodes]
        else:
            return self._labels
        
class GlobalGraphLoader(GraphLoader):
    _conf: DictConfig

    def __init__(self, conf: DictConfig, device_handler: DeviceHandler):
        super().__init__(conf, device_handler)
        self._conf = conf

    def load_graph(self, feat_loader: FeatHandler):
        self._graph, _, self.out_channels, idx = self._load_dataset()

        self._train_idx = idx[0].to(torch.int32)
        self._val_idx = idx[1].to(torch.int32)
        self._test_idx = idx[2].to(torch.int32)
        self._labels = self._graph.ndata['label']
        self._train_mask = self._graph.ndata['train_mask']
        self._val_mask = self._graph.ndata['val_mask']
        self._test_mask = self._graph.ndata['test_mask']

        gd = self.device_handler.inference_buffer_device
        
        feat_loader.set_input_feats_all_nodes(self._graph.ndata['feat'])
        
        self.part_graph()

        self._graph.ndata.pop('feat')
        self._graph.ndata.pop('label')
        self._graph.ndata.pop('train_mask')
        self._graph.ndata.pop('val_mask')
        self._graph.ndata.pop('test_mask')

        if gd != torch.device('cpu'):
            self._graph = self._graph.to(gd)


    def part_graph(self):
        graph_partition(self.graph, self._conf)

    def scale_batch_size(self, batch_size: int):
        return math.floor(batch_size * (self.num_total_nodes / self.num_train_nodes))

class LocalGraphLoader(GraphLoader):
    _conf: DictConfig
    _node_dict: Dict[str, Tensor]
    _inner_graph: DGLGraph
    _out_channels: int

    def __init__(self, conf: DictConfig, device_handler: DeviceHandler, out_channels: int):
        super().__init__(conf, device_handler)
        self._conf = conf
        self._out_channels = out_channels

    @property
    def out_channels(self):
        return self._out_channels

    @property
    def num_inner_nodes(self):
        return self.inner_nodes.shape[0]

    def _load_to_device(self):
        for key in self._node_dict.keys():
            self._node_dict[key] = self._node_dict[key].to(self.device)
        self._graph = self._graph.int().to(self.device)

    def _construct_id_map(self, gpb):
        """
        Construct a map from both gid to lid.
        """
        gpb_metadata: list = gpb.metadata()
        self.total_num_nodes = 0
        for metadata in gpb_metadata:
            self.total_num_nodes += metadata['num_nodes']
        map_gid2lid = torch.empty(self.total_num_nodes, dtype=torch.int32, device=self.device)
        map_gid2lid.fill_(-1)
        gids = self._node_dict[dgl.NID]
        lids = torch.arange(self._graph.number_of_nodes(), dtype=torch.int32, device=self.device)
        map_gid2lid[gids] = lids
        return map_gid2lid

    def _create_inner_graph(self):
        self._inner_graph = dgl.node_subgraph(self._graph, self.inner_nodes)

    def load_graph(self, feat_loader: FeatHandler):
        if self._conf.exp_settings.read_from_shm:
            ppid = os.getppid()
            subgraph, node_dict, gpb = load_partition_from_shm(self._conf, self.device_handler.rank, ppid)
        else:
            subgraph, node_dict, gpb = load_partition(self._conf, self.device_handler.rank)
        subgraph.create_formats_()
        self._graph = subgraph
        self._node_dict = node_dict
        self._map_gid2lid = self._construct_id_map(gpb)
        self._load_to_device()

        self._train_mask = self._node_dict['train_mask']
        self._val_mask = self._node_dict['val_mask']
        self._test_mask = self._node_dict['test_mask']
        self._train_idx = self._node_dict['train_mask'].nonzero().squeeze().to(torch.int32)
        self._val_idx = self._node_dict['val_mask'].nonzero().squeeze().to(torch.int32)
        self._test_idx = self._node_dict['test_mask'].nonzero().squeeze().to(torch.int32)
        self._labels = self._node_dict['label']

        feat_loader.set_input_feats_all_nodes(self._node_dict['feat'])

        self._create_inner_graph()

    @property
    def inner_nodes(self):
        return self._node_dict['inner_node'].nonzero().squeeze().to(torch.int32)
    
    @property
    def part_id(self):
        return self._node_dict['part_id']
    
    @property
    def inner_graph(self):
        return self._inner_graph

    def lid2gid(self, lid: Union[torch.Tensor, List[torch.Tensor]]) -> torch.Tensor:
        if isinstance(lid, torch.Tensor):
            return self._node_dict[dgl.NID][lid]
        else:
            raise NotImplementedError
    
    def gid2lid(self, gid: Union[torch.Tensor, List[torch.Tensor]]) -> torch.Tensor:
        """
        Transfer the global node id to local node id for current partition. 
        """
        if isinstance(gid, torch.Tensor):
            return self._map_gid2lid[gid]
        else:
            lid = []
            for x in gid:
                lid.append(self._map_gid2lid[x])

            return lid
    
    def get_degree(self, nodes: Tensor):
        return self._node_dict['in_degree'][nodes]