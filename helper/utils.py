from typing import Optional, Tuple, Dict

import dgl
import dgl.nn as dglnn
from dgl import AddSelfLoop
from dgl.data import DGLBuiltinDataset
from dgl.data import CoraGraphDataset
from dgl.data import CiteseerGraphDataset
from dgl.data import RedditDataset
from dgl.data import YelpDataset
from dgl.data import PubmedGraphDataset
from dgl.data import CoauthorCSDataset
from dgl.data import WikiCSDataset
from dgl.data import FlickrDataset
from dgl.dataloading import NeighborSampler, MultiLayerFullNeighborSampler
from dgl.data import AsNodePredDataset
from ogb.nodeproppred import DglNodePropPredDataset
import dgl.function as fn

from dgl.distributed import partition_graph

from .Metric import Metric

import os
import re

import torch
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter
from torch import Tensor

import json
import os
from functools import namedtuple

import dgl

import numpy as np
import scipy.sparse
import torch
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from multiprocessing.shared_memory import SharedMemory
from multiprocessing.resource_tracker import unregister
import pickle
import safetensors.torch as safetensor_torch

class GlobalIterater(object):
    def __init__(self):
        self.iter = 0

    def __call__(self):
        self.iter += 1
        return self.iter - 1

from pympler.asizeof import asizeof
def init_acclog_prof(acc_log: bool = False, profiling: bool = False, prof_path: Optional[str] = None):
    writer = None
    global_iter = None
    prof = None
    if acc_log:
        writer = SummaryWriter(prof_path)
        global_iter = GlobalIterater()

    if profiling:
        prof = torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            schedule=torch.profiler.schedule(
                skip_first=20,
                wait=20, 
                warmup=40,
                active=10, 
                repeat=2
            ),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(prof_path),
            with_stack=True,
            with_modules=True,
            profile_memory=True, 
            record_shapes=True
        )
    return writer, global_iter, prof

def load_data(dataset, dataset_path):
    multi_label = False
    if dataset == 'Cora':
        data = CoraGraphDataset(raw_dir=dataset_path)
        g = data[0]
        train_mask = g.ndata['train_mask']
        val_mask = g.ndata['val_mask']
        test_mask = g.ndata['test_mask']
        train_idx = train_mask.nonzero().squeeze()
        val_idx = val_mask.nonzero().squeeze()
        test_idx = test_mask.nonzero().squeeze()
    elif dataset == 'Reddit':
        data = RedditDataset(raw_dir=dataset_path)
        g = data[0]
        train_mask = g.ndata['train_mask']
        val_mask = g.ndata['val_mask']
        test_mask = g.ndata['test_mask']
        train_idx = train_mask.nonzero().squeeze()
        val_idx = val_mask.nonzero().squeeze()
        test_idx = test_mask.nonzero().squeeze()
    elif dataset == 'Yelp':
        multi_label = True
        data = YelpDataset(raw_dir=dataset_path)
        g = data[0]
        train_mask = g.ndata['train_mask']
        val_mask = g.ndata['val_mask']
        test_mask = g.ndata['test_mask']
        train_idx = train_mask.nonzero().squeeze()
        val_idx = val_mask.nonzero().squeeze()
        test_idx = test_mask.nonzero().squeeze()
    elif dataset == 'Amazon':
        multi_label = True
        data = load_raw_data(dataset_path, 'Amazon', multilabel=True)
        
        g = data[2]
        g = dgl.to_bidirected(g, copy_ndata=True)
        g.ndata['train_mask'] = g.ndata['train_mask'].bool()
        g.ndata['val_mask'] = g.ndata['val_mask'].bool()
        g.ndata['test_mask'] = g.ndata['test_mask'].bool()  
        train_idx = g.ndata['train_mask'].nonzero().squeeze()
        val_idx = g.ndata['val_mask'].nonzero().squeeze()
        test_idx = g.ndata['test_mask'].nonzero().squeeze()
    elif dataset == 'Twitter':
        data = load_raw_data(dataset_path, 'Twitter', multilabel=False)
        g = data[2]
        g.ndata['train_mask'] = g.ndata['train_mask'].bool()
        g.ndata['val_mask'] = g.ndata['val_mask'].bool()
        g.ndata['test_mask'] = g.ndata['test_mask'].bool()  
        train_idx = g.ndata['train_mask'].nonzero().squeeze()
        val_idx = g.ndata['val_mask'].nonzero().squeeze()
        test_idx = g.ndata['test_mask'].nonzero().squeeze()
    elif dataset == 'Friendster':
        data = load_raw_data(dataset_path, 'Friendster', multilabel=False)
        g = data[2]
        g.ndata['train_mask'] = g.ndata['train_mask'].bool()
        g.ndata['val_mask'] = g.ndata['val_mask'].bool()
        g.ndata['test_mask'] = g.ndata['test_mask'].bool()  
        train_idx = g.ndata['train_mask'].nonzero().squeeze()
        val_idx = g.ndata['val_mask'].nonzero().squeeze()
        test_idx = g.ndata['test_mask'].nonzero().squeeze()
    elif dataset == 'ogbn-products':
        data = AsNodePredDataset(DglNodePropPredDataset(dataset, root=dataset_path))
        g = data[0]
        train_idx = data.train_idx
        val_idx = data.val_idx
        test_idx = data.test_idx
    elif dataset == 'ogbn-arxiv':
        data = AsNodePredDataset(DglNodePropPredDataset(dataset, root=dataset_path))
        g = data[0]
        g = dgl.to_bidirected(g, copy_ndata=True)
        train_idx = data.train_idx
        val_idx = data.val_idx
        test_idx = data.test_idx
    elif dataset == 'ogbn-papers100M':
        data = AsNodePredDataset(DglNodePropPredDataset(dataset, root=dataset_path))
        g = data[0]
        g = dgl.to_bidirected(g, copy_ndata=True)
        train_idx = data.train_idx
        val_idx = data.val_idx
        test_idx = data.test_idx
    elif dataset == 'ogbn-papers100M-3L':
        data = load_raw_data(dataset_path, 'ogbn-papers100M-3L', multilabel=False)
        g = data[2]
        g = dgl.to_bidirected(g, copy_ndata=True)
        g.ndata['train_mask'] = g.ndata['train_mask'].bool()
        g.ndata['val_mask'] = g.ndata['val_mask'].bool()
        g.ndata['test_mask'] = g.ndata['test_mask'].bool()  
        train_idx = g.ndata['train_mask'].nonzero().squeeze()
        val_idx = g.ndata['val_mask'].nonzero().squeeze()
        test_idx = g.ndata['test_mask'].nonzero().squeeze()
    
    elif re.match(r"ogbn-papers100M-\d+L", dataset):
        print(f"Loading {dataset}")
        data = load_raw_data(dataset_path, dataset, multilabel=False)
        g = data[2]
        g = dgl.to_bidirected(g, copy_ndata=True)
        g.ndata['train_mask'] = g.ndata['train_mask'].bool()
        g.ndata['val_mask'] = g.ndata['val_mask'].bool()
        g.ndata['test_mask'] = g.ndata['test_mask'].bool()  
        train_idx = g.ndata['train_mask'].nonzero().squeeze()
        val_idx = g.ndata['val_mask'].nonzero().squeeze()
        test_idx = g.ndata['test_mask'].nonzero().squeeze()
    
    elif re.match(r"ogbn-papers100M-test-\d+L", dataset):
        print(f"Loading {dataset}")
        data = load_raw_data(dataset_path, dataset, multilabel=False)
        g = data[2]
        g = dgl.to_bidirected(g, copy_ndata=True)
        g.ndata['train_mask'] = g.ndata['train_mask'].bool()
        g.ndata['val_mask'] = g.ndata['val_mask'].bool()
        g.ndata['test_mask'] = g.ndata['test_mask'].bool()  
        train_idx = g.ndata['train_mask'].nonzero().squeeze()
        val_idx = g.ndata['val_mask'].nonzero().squeeze()
        test_idx = g.ndata['test_mask'].nonzero().squeeze()

    elif re.match(r"ogbn-papers100M-labeled-\d+L", dataset):
        print(f"Loading {dataset}")
        data = load_raw_data(dataset_path, dataset, multilabel=False)
        g = data[2]
        g = dgl.to_bidirected(g, copy_ndata=True)
        g.ndata['train_mask'] = g.ndata['train_mask'].bool()
        g.ndata['val_mask'] = g.ndata['val_mask'].bool()
        g.ndata['test_mask'] = g.ndata['test_mask'].bool()  
        train_idx = g.ndata['train_mask'].nonzero().squeeze()
        val_idx = g.ndata['val_mask'].nonzero().squeeze()
        test_idx = g.ndata['test_mask'].nonzero().squeeze()

    elif dataset == 'ogbn-proteins':
        multi_label = True
        data = DglNodePropPredDataset(dataset, root=dataset_path)
        # TODO: I haven't figure out why it needs a git_idx_split() function here. 
        splitted_idx = data.get_idx_split()
        train_idx, val_idx, test_idx = (
            splitted_idx["train"],
            splitted_idx["valid"],
            splitted_idx["test"],
        )
        g = data.graph[0]
        g.ndata["label"] = data.labels.float()
        g.edata["feat"] = g.edata["feat"].float()

        g.update_all(fn.copy_e('feat', 'm'), fn.sum('m', 'feat'))
        # transform the train, val, test index to mask, and add the masks to g.ndata
        train_mask = torch.zeros(g.num_nodes(), dtype=torch.bool)
        train_mask[train_idx] = True
        g.ndata['train_mask'] = train_mask
        val_mask = torch.zeros(g.num_nodes(), dtype=torch.bool)
        val_mask[val_idx] = True
        g.ndata['val_mask'] = val_mask
        test_mask = torch.zeros(g.num_nodes(), dtype=torch.bool)
        test_mask[test_idx] = True
        g.ndata['test_mask'] = test_mask
        
    else:
        raise ValueError('Unknown dataset: {}'.format(dataset))

    n_feat = g.ndata['feat'].shape[1]
    if dataset == 'ogbn-papers100M':
        n_class = data.num_classes
        g.ndata['label'] = g.ndata['label'].type(torch.int64)
    elif g.ndata['label'].dim() == 1:
        n_class = g.ndata['label'].max().item() + 1
    else:
        # one-hot encoding, multi-label tasks
        n_class = g.ndata['label'].shape[1]

    if multi_label is True:
        g.ndata['label'] = g.ndata['label'].float()

    if dataset not in ['Twitter']:
        g.edata.clear()
        g = dgl.remove_self_loop(g)
        g = dgl.add_self_loop(g)
    idx = (train_idx, val_idx, test_idx)
    g.ndata['in_degree'] = g.in_degrees()
    return g, n_feat, n_class, idx

def graph_partition(g, conf):
    graph_dir = os.path.join(conf.dataset.part_path, conf.dataset.name + '/')
    part_config = os.path.join(graph_dir, conf.dataset.name + '.json')

    # TODO: after being saved, a bool tensor becomes a uint8 tensor (including 'inner_node')
    if not os.path.exists(part_config):
        with g.local_scope():
            if conf.training_settings.inductive:
                g.ndata.pop('val_mask')
                g.ndata.pop('test_mask')
            g.ndata['in_degree'] = g.in_degrees()
            node_mapping, _ = partition_graph(g, conf.dataset.name, conf.dataset.num_parts, graph_dir, part_method=conf.dataset.partition_method, balance_edges=False, return_mapping=True)
            print(node_mapping)


def load_partition(conf, rank, random_feat=False) -> Tuple[dgl.DGLGraph, dict, dgl.distributed.GraphPartitionBook]:
    """
    Returns
    ----------
    DGLGraph
        the graph partition structure
    Dict[str, Tensor]
        including inner node features, labels, train_mask, etc.
    GraphPartitionBook
        The graph partition information, from the bigger picture (whole graph)
    """
    graph_dir = os.path.join(conf.dataset.part_path, conf.dataset.name + '/')
    part_config = os.path.join(graph_dir, conf.dataset.name + '.json')

    print('loading partitions')

    """
    @node_feat only contains feature for inner_nodes
    @subg contains the partition information for both inner_nodes and boundary_nodes
    @subg.edata['inner_edge'] is a bool tensor indicating the edges that ends to inner_nodes (including nodes that starts from boudary nodes and ends to inner_nodes)
    """
    load_feats = not random_feat
    subg, node_feat, _, gpb, _, node_type, _ = dgl.distributed.load_partition(part_config, rank, load_feats=load_feats)
    node_type = node_type[0]
    if random_feat:
        num_inner_nodes = subg.ndata['inner_node'].sum().item()
        pass
    node_feat[dgl.NID] = subg.ndata[dgl.NID]
    if 'part_id' in subg.ndata:
        print(f'part_id: {subg.ndata["part_id"]}')
        node_feat['part_id'] = subg.ndata['part_id']
    node_feat['inner_node'] = subg.ndata['inner_node'].bool()
    node_feat['label'] = node_feat[node_type + '/label']    
    node_feat['feat'] = node_feat[node_type + '/feat']
    node_feat['in_degree'] = node_feat[node_type + '/in_degree']
    node_feat['train_mask'] = node_feat[node_type + '/train_mask'].bool()
    node_feat['val_mask'] = node_feat[node_type + '/val_mask'].bool()
    node_feat['test_mask'] = node_feat[node_type + '/test_mask'].bool()
    node_feat.pop(node_type + '/label')
    node_feat.pop(node_type + '/feat')
    node_feat.pop(node_type + '/in_degree')
    node_feat.pop(node_type + '/train_mask')
    node_feat.pop(node_type + '/val_mask')
    node_feat.pop(node_type + '/test_mask')
    subg.ndata.clear()
    subg.edata.clear()

    return subg, node_feat, gpb

def load_raw_data(dataset_path: str, dataset_name: str, multilabel: bool):
    # if not os.path.exists("graphsaintdata") and not os.path.exists("data"):
    #     raise ValueError("The directory graphsaintdata does not exist!")
    # elif os.path.exists("graphsaintdata") and not os.path.exists("data"):
    #     os.rename("graphsaintdata", "data")
    graph_dir = os.path.join(dataset_path, dataset_name)
    DataType = namedtuple("Dataset", ["num_classes", "train_nid", "g"])

    adj_full = scipy.sparse.load_npz(os.path.join(graph_dir, 'adj_full.npz')).astype(
        bool
    )
    g = dgl.from_scipy(adj_full)
    num_nodes = g.num_nodes()
    print(f'Number of nodes in graph: {num_nodes}')

    # adj_train = scipy.sparse.load_npz(
    #     os.path.join(graph_dir, 'adj_train.npz')
    # ).astype(bool)
    # train_nid = np.array(list(set(adj_train.nonzero()[0])))

    role = json.load(open(os.path.join(graph_dir, 'role.json')))
    mask = np.zeros((num_nodes,), dtype=bool)
    train_mask = mask.copy()
    train_mask[role["tr"]] = True
    val_mask = mask.copy()
    val_mask[role["va"]] = True
    test_mask = mask.copy()
    test_mask[role["te"]] = True

    train_nid = np.array(role["tr"])

    feats = np.load(os.path.join(graph_dir, 'feats.npy'))
    scaler = StandardScaler()
    scaler.fit(feats[train_nid])
    feats = scaler.transform(feats)

    class_map = json.load(open(os.path.join(graph_dir, 'class_map.json')))
    class_map = {int(k): v for k, v in class_map.items()}
    print('preparing labels')
    if multilabel:
        # Multi-label binary classification
        num_classes = len(list(class_map.values())[0])
        class_arr = np.zeros((num_nodes, num_classes))
        for k, v in class_map.items():
            class_arr[k] = v
    else:
        num_classes = max(class_map.values()) - min(class_map.values()) + 1
        class_arr = np.zeros((num_nodes,))
        for k, v in class_map.items():
            class_arr[k] = v

    g.ndata["feat"] = torch.tensor(feats, dtype=torch.float)
    g.ndata["label"] = torch.tensor(
        class_arr, dtype=torch.float if multilabel else torch.long
    )
    g.ndata["train_mask"] = torch.tensor(train_mask, dtype=torch.bool)
    g.ndata["val_mask"] = torch.tensor(val_mask, dtype=torch.bool)
    g.ndata["test_mask"] = torch.tensor(test_mask, dtype=torch.bool)

    data = DataType(g=g, num_classes=num_classes, train_nid=train_nid)
    return data

class HostSharedMemoryPartLoader(object):
    def __init__(self, conf, pid) -> None:
        self.conf = conf
        self._pid = pid
        NUM_RANKS = self.conf.dataset.num_parts
        for i in range(NUM_RANKS):
            self._save_partition_to_shm(i)
    
    @property
    def _sm_prefix(self):
        return f'psm_{self._pid}'
    
    def _save_partition_bytes(self, data: bytes, name: str) -> None:
        shm = SharedMemory(name, create=True, size=len(data))
        shm.buf[:len(data)] = data
        shm.close()

    def _save_partition_book(self, gpb, rank: int) -> None:
        serialized_gpb = pickle.dumps(gpb, pickle.HIGHEST_PROTOCOL)
        name = f'{self._sm_prefix}_{rank}_gpb'
        self._save_partition_bytes(serialized_gpb, name)

    def _save_partition_subg(self, subg: dgl.DGLGraph, rank) -> None:
        serialized_subg = pickle.dumps(subg, pickle.HIGHEST_PROTOCOL)
        name = f'{self._sm_prefix}_{rank}_subg'
        self._save_partition_bytes(serialized_subg, name)
    
    def _save_partition_feat(self, feat: dict, rank) -> None:
        serialized_feat = safetensor_torch.save(feat)
        name = f'{self._sm_prefix}_{rank}_nfeat'
        self._save_partition_bytes(serialized_feat, name)

    def _save_partition_to_shm(self, rank) -> None: 
        subg, node_feat, gpb = load_partition(self.conf, rank)
        self._save_partition_subg(subg, rank)
        self._save_partition_feat(node_feat, rank)
        self._save_partition_book(gpb, rank)

class LocalSharedMemoryPartLoader(object):
    def __init__(self, conf, rank, pid):
        self.conf = conf
        self.rank = rank
        self._pid = pid

    @property
    def _sm_prefix(self):
        return f'psm_{self._pid}'
    
    def _load_partition_bytes(self, name) -> bytes:
        try:
            shm = SharedMemory(name)
            data = bytes(shm.buf[:])
            shm.close()
            return data
        except FileNotFoundError:
            print(f"Shared memory with name '{name}' does not exist.")
            return b""
        except Exception as e:
            print(f"An error occurred: {e}")
            return b""
    
    def _load_partition_book(self) -> dgl.distributed.GraphPartitionBook:
        gpb = pickle.loads(self._load_partition_bytes(
            name = f'{self._sm_prefix}_{self.rank}_gpb'
        ))
        return gpb
        
    def _load_partition_subg(self) -> dgl.DGLGraph:
        subg = pickle.loads(self._load_partition_bytes(
            name = f'{self._sm_prefix}_{self.rank}_subg'
        ))
        return subg
    
    def _load_partition_feat(self) -> Dict[str, torch.Tensor]:
        feat = safetensor_torch.load(self._load_partition_bytes(
            name = f'{self._sm_prefix}_{self.rank}_nfeat'
        ))
        return feat

    def load_partition_from_shm(self):
        return (
            self._load_partition_subg(),
            self._load_partition_feat(),
            self._load_partition_book()
        )

def load_partition_from_shm(conf, rank, pid) -> Tuple[dgl.DGLGraph, dict, dgl.distributed.GraphPartitionBook]:
    loader = LocalSharedMemoryPartLoader(conf, rank, pid)
    return loader.load_partition_from_shm()

class HostSharedMemoryDatasetLoader(object):
    def __init__(self, conf, pid: int) -> None:
        self._dataset = conf.dataset.name
        self._dataset_path = conf.dataset.dataset_path
        self._pid = pid

        """
        self.multi_label = False
        if self._dataset == 'Cora':
            data = CoraGraphDataset(raw_dir=self._dataset_path)
            g = data[0]
            train_mask = g.ndata['train_mask']
            val_mask = g.ndata['val_mask']
            test_mask = g.ndata['test_mask']
            train_idx = train_mask.nonzero().squeeze()
            val_idx = val_mask.nonzero().squeeze()
            test_idx = test_mask.nonzero().squeeze()
        elif self._dataset == 'Reddit':
            data = RedditDataset(raw_dir=self._dataset_path)
            g = data[0]
            train_mask = g.ndata['train_mask']
            val_mask = g.ndata['val_mask']
            test_mask = g.ndata['test_mask']
            train_idx = train_mask.nonzero().squeeze()
            val_idx = val_mask.nonzero().squeeze()
            test_idx = test_mask.nonzero().squeeze()
        elif self._dataset == 'Yelp':
            self.multi_label = True
            data = YelpDataset(raw_dir=self._dataset_path)
            g = data[0]
            train_mask = g.ndata['train_mask']
            val_mask = g.ndata['val_mask']
            test_mask = g.ndata['test_mask']
            train_idx = train_mask.nonzero().squeeze()
            val_idx = val_mask.nonzero().squeeze()
            test_idx = test_mask.nonzero().squeeze()
        elif self._dataset == 'Amazon':
            self.multi_label = True
            data = load_raw_data(self._dataset_path, 'Amazon', multilabel=True)
            
            g = data[2]
            g.ndata['train_mask'] = g.ndata['train_mask'].bool()
            g.ndata['val_mask'] = g.ndata['val_mask'].bool()
            g.ndata['test_mask'] = g.ndata['test_mask'].bool()  
            train_idx = g.ndata['train_mask'].nonzero().squeeze()
            val_idx = g.ndata['val_mask'].nonzero().squeeze()
            test_idx = g.ndata['test_mask'].nonzero().squeeze()
        elif self._dataset == 'ogbn-products':
            data = AsNodePredDataset(DglNodePropPredDataset(self._dataset, root=self._dataset_path))
            g = data[0]
            train_idx = data.train_idx
            val_idx = data.val_idx
            test_idx = data.test_idx
        elif self._dataset == 'ogbn-arxiv':
            data = AsNodePredDataset(DglNodePropPredDataset(self._dataset, root=self._dataset_path))
            g = data[0]
            g = dgl.to_bidirected(g, copy_ndata=True)
            train_idx = data.train_idx
            val_idx = data.val_idx
            test_idx = data.test_idx
        elif self._dataset == 'ogbn-papers100M':
            data = AsNodePredDataset(DglNodePropPredDataset(self._dataset, root=self._dataset_path))
            g = data[0]
            train_idx = data.train_idx
            val_idx = data.val_idx
            test_idx = data.test_idx    
        elif self._dataset == 'ogbn-proteins':
            self.multi_label = True
            data = DglNodePropPredDataset(self._dataset, root=self._dataset_path)
            # TODO: I haven't figure out why it needs a git_idx_split() function here. 
            splitted_idx = data.get_idx_split()
            train_idx, val_idx, test_idx = (
                splitted_idx["train"],
                splitted_idx["valid"],
                splitted_idx["test"],
            )
            g = data.graph[0]
            g.ndata["label"] = data.labels.float()
            g.edata["feat"] = g.edata["feat"].float()

            g.update_all(fn.copy_e('feat', 'm'), fn.sum('m', 'feat'))
            # transform the train, val, test index to mask, and add the masks to g.ndata
            train_mask = torch.zeros(g.num_nodes(), dtype=torch.bool)
            train_mask[train_idx] = True
            g.ndata['train_mask'] = train_mask
            val_mask = torch.zeros(g.num_nodes(), dtype=torch.bool)
            val_mask[val_idx] = True
            g.ndata['val_mask'] = val_mask
            test_mask = torch.zeros(g.num_nodes(), dtype=torch.bool)
            test_mask[test_idx] = True
            g.ndata['test_mask'] = test_mask
            
        else:
            raise ValueError('Unknown dataset: {}'.format(self._dataset))
        """
        
        g, _, _, (train_idx, val_idx, test_idx) = load_data(self._dataset, 
                                                            self._dataset_path)

        data_dict = {}
        data_dict['train_idx'] = train_idx
        data_dict['val_idx'] = val_idx
        data_dict['test_idx'] = test_idx
        data_dict['train_mask'] = g.ndata['train_mask']
        data_dict['val_mask'] = g.ndata['val_mask']
        data_dict['test_mask'] = g.ndata['test_mask']
        data_dict['node_feat'] = g.ndata['feat']
        data_dict['node_label'] = g.ndata['label']
        data_dict['edges'] = torch.vstack(tuple(g.edges()))
        
        serialized_feat = safetensor_torch.save(data_dict)
        self._save_partition_bytes(serialized_feat, self._sm_name)

    @property
    def _sm_name(self):
        return f'psm_{self._pid}_dataset_info'

    def _save_partition_bytes(self, data: bytes, name: str) -> None:
        shm = SharedMemory(name, create=True, size=len(data))
        shm.buf[:] = data
        shm.close()
    
class LocalSharedMemoryDatasetLoader(object):
    def __init__(self, dataset, dataset_path, pid):
        self._dataset = dataset
        self._dataset_path = dataset_path
        self._multi_label = False
        self._pid = pid
        if dataset in ['Yelp', 'Amazon', 'ogbn-proteins']:
            self._multi_label = True
        
    @property
    def _sm_name(self):
        return f'psm_{self._pid}_dataset_info'

    def _load_partition_bytes(self, name) -> bytes:
        try:
            shm = SharedMemory(name)
            data = bytes(shm.buf[:])
            shm.close()
            return data
        except FileNotFoundError:
            print(f"Shared memory with name '{name}' does not exist.")
            return b""
        except Exception as e:
            print(f"An error occurred: {e}")
            return b""

    def load_data(self):
        data_dict = safetensor_torch.load(self._load_partition_bytes(
            self._sm_name
        ))
        edges = data_dict['edges']
        g = dgl.graph((edges[0], edges[1]))
        g.ndata['feat'] = data_dict['node_feat']
        feat = data_dict['node_feat']

        g.ndata['label'] = data_dict['node_label']

        n_feat = g.ndata['feat'].shape[1]
        if g.ndata['label'].dim() == 1:
            n_class = g.ndata['label'].max().item() + 1
        else:
            # one-hot encoding, multi-label tasks
            n_class = g.ndata['label'].shape[1]

        if self._multi_label:
            g.ndata['label'] = g.ndata['label'].float()

        g.edata.clear()
        g = dgl.remove_self_loop(g)
        g = dgl.add_self_loop(g)

        g.ndata['train_mask'] = data_dict['train_mask']
        g.ndata['val_mask'] = data_dict['val_mask']
        g.ndata['test_mask'] = data_dict['test_mask']
        train_idx = data_dict['train_idx']
        val_idx = data_dict['val_idx']
        test_idx = data_dict['test_idx']

        idx = (train_idx, val_idx, test_idx)
        g.ndata['in_degree'] = g.in_degrees()
        return g, n_feat, n_class, idx

def load_data_from_shm(dataset, dataset_path, pid):
    shm_dataset_loader = LocalSharedMemoryDatasetLoader(dataset, 
                                                        dataset_path,
                                                        pid)
    return shm_dataset_loader.load_data()
