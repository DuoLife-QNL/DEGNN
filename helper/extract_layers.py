import dgl
import argparse
import torch
import numpy as np
import os
import json

from helper.utils import load_data, load_raw_data
from dgl.dataloading import MultiLayerFullNeighborSampler
from dgl.heterograph import DGLBlock
from scipy.sparse import coo_matrix, save_npz

def save_layer_subgraph(layer: int, 
                        block: DGLBlock, 
                        root_dir: str,
                        dataset: str,
                        mode='train') -> None:
    """
    Saves the specified layer of the extracted DGLBlock from the graph and outputs five files:
    1. adj_full.npz: The adjacency matrix of the graph structure in compressed sparse format.
    2. role.json: The roles of the nodes in the graph.
    3. feats.npy: The features of the nodes in the graph.
    4. class_map.json: A mapping of each node to its class label.
    5. id_map.json: A mapping of each node to its original graph id.

    Parameters:
    - layer (int): The layer index to be saved.
    - g (dgl.DGLGraph): The original DGL graph.
    - block (DGLBlock): The DGLBlock representing the subgraph layer.
    - root_dir (str): The directory path to save the output files.
    - mode (str): Extraction mode.

    Returns:
    None
    """

    num_src = block.num_src_nodes()
    nodes = torch.arange(0, num_src, dtype=torch.int64)
    id_map = block.srcdata[dgl.NID].numpy()
    feats = block.srcdata['feat'].numpy()

    if mode == 'train':
        desc = ""
    else:
        desc = f"-{mode}"
    output_path = os.path.join(root_dir, f"{dataset}{desc}-{layer}L")
    if not os.path.exists(output_path):
        os.mkdir(output_path)

    np.save(os.path.join(output_path, 'id_map.npy'), id_map)
    np.save(os.path.join(output_path, 'feats.npy'), feats)
    del id_map
    del feats
    
    class_map = {}
    for i in range(num_src):
        class_map[i] = block.srcdata['label'][i].item()
    with open(os.path.join(output_path, 'class_map.json'), 'w') as f:
        json.dump(class_map, f)

    role = {
        'tr': nodes[block.srcdata['train_mask']].tolist(),
        'va': nodes[block.srcdata['val_mask']].tolist(),
        'te': nodes[block.srcdata['test_mask']].tolist(),
    }
    with open(os.path.join(output_path, 'role.json'), 'w') as f:
        json.dump(role, f)

    src, dst = block.edges()
    data = np.ones(len(src))
    adj = coo_matrix((data, (src.numpy(), dst.numpy())), shape=(num_src, num_src))
    save_npz(os.path.join(output_path, 'adj_full.npz'), adj)

def extract(args):
    assert args.dataset in ['ogbn-products', 'ogbn-papers100M']
    g, _, _, idx = load_data(args.dataset, args.data_path)
    if args.mode == 'train':
        extract_idx = idx[0]
    elif args.mode == 'test':
        extract_idx = idx[2]
    elif args.mode == 'labeled':
        extract_idx = torch.cat(idx)
    else:
        raise ValueError

    sampler = MultiLayerFullNeighborSampler(
        num_layers=args.num_layers
    )
    _, _, blocks = sampler.sample_blocks(g, extract_idx)
    for l, block in enumerate(reversed(blocks)):
        save_layer_subgraph(l + 1, 
                            block, 
                            args.root_dir, 
                            args.dataset, 
                            args.mode)

def load_layer_graph(args, layer: int):
    data = load_raw_data(os.path.join(args.root_dir, f'{layer}'), "", multilabel=False)
    print(data)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-d', '--dataset', type=str, default='ogbn-products', help='Dataset to process')
    parser.add_argument('-p', '--data_path', type=str, default='datasets/ogbn-datasets/datasets', help='Dataset path')
    parser.add_argument('-l', '--num_layers', type=int, default=2, help='Number of layers to extract')
    parser.add_argument('--mode', type=str, default='train', help='extract train/test/labeled subgraph')
    parser.add_argument('--root_dir', type=str, default='datasets/other-datasets/datasets', help="Root output directory")
    args = parser.parse_args()
    extract(args)
    # load_layer_graph(args, 1)