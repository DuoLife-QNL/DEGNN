import torch
import dgl
from dgl import DGLGraph

def load_test_dataset() -> DGLGraph:
    # init a dgl graph with 8 nodes and edges
    g = dgl.graph(([0, 0, 0, 1, 2, 2, 3, 4, 4, 6], [1, 2, 6, 5, 3, 4, 7, 5, 6, 7]), num_nodes=8)
    # make g undirected
    g = dgl.to_bidirected(g)
    # assign node (type) labels
    n_classes = 2
    # g.ndata['label'] = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])
    g.ndata['label'] = torch.arange(0, 8)
    # assign node features
    n_feat = 1
    g.ndata['feat'] = torch.tensor([
        [0],
        [1],
        [2],
        [3],
        [4],
        [5],
        [6],
        [7]
    ], dtype=torch.float32)
    g.ndata['train_mask'] = torch.tensor([True, True, True, True, True, True, True, True])
    return g, n_feat, n_classes