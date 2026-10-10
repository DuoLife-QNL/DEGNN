import sys
sys.path.append(".")

import torch
import torch.distributed as dist
from helper.utils import *

from typing import Dict, Optional, Tuple

from dgl import DGLGraph
from dgl.heterograph import DGLBlock

from loaders import LocalGraphLoader

class SubgraphConstructor(object):
    _graph_loader: LocalGraphLoader

    def __init__(self, graph_loader: LocalGraphLoader):
        self._graph_loader = graph_loader

    def construct_subgraph(self, IB_nodes: Tensor):
        raise NotImplementedError
    
    def construct_subgraph_inner(self, IB_nodes: Tensor):
        raise NotImplementedError
    
class GASSubgConstructor(SubgraphConstructor):
    def __init__(self, graph_loader: LocalGraphLoader):
        super().__init__(graph_loader)
        
    def construct_blocks(self, IB_nodes: Tensor, is_naive_gas: bool, is_local_rank: bool) -> Tuple[DGLBlock, DGLBlock, Optional[DGLBlock], DGLGraph]:
        # TODO: to be tested 
        if not is_naive_gas and is_local_rank:
            subgraph_all2IB = self.construct_subgraph_inner(IB_nodes)
        else:
            subgraph_all2IB = self.construct_subgraph(IB_nodes)

        if (
            (not is_naive_gas and is_local_rank) # local rank for distributed scenario
            or (is_naive_gas) # naive gas block construction 
        ):
            block_all2IB = dgl.to_block(subgraph_all2IB, dst_nodes=IB_nodes, include_dst_in_src=True)
            num_IB_nodes = IB_nodes.size(0)
            OB_nodes = block_all2IB.srcdata[dgl.NID][num_IB_nodes:]
            subgraph_OB2IB = dgl.out_subgraph(subgraph_all2IB, OB_nodes)
            subgraph_IB2IB = dgl.out_subgraph(subgraph_all2IB, IB_nodes)
            block_OB2IB = dgl.to_block(subgraph_OB2IB, dst_nodes=IB_nodes, include_dst_in_src=False)
            block_IB2IB = dgl.to_block(subgraph_IB2IB, dst_nodes=IB_nodes, include_dst_in_src=True)
        elif (not is_naive_gas and not is_local_rank):
            block_all2IB = dgl.to_block(subgraph_all2IB, dst_nodes=IB_nodes, include_dst_in_src=False)
            block_OB2IB = block_all2IB
            block_IB2IB = None
        else:
            raise ValueError(f"Invalid combination of is_naive_gas and is_local_rank: {is_naive_gas}, {is_local_rank}")
        
        return block_all2IB, block_OB2IB, block_IB2IB, subgraph_all2IB

    def construct_blocks_gas(self, IB_nodes: Tensor) -> Tuple[DGLBlock, DGLBlock, Optional[DGLBlock], DGLGraph]:
        # local_only: only construct blocks from inner graph. No boundary nodes included
        subgraph_all2IB = self.construct_subgraph(IB_nodes)

        block_all2IB = dgl.to_block(subgraph_all2IB, dst_nodes=IB_nodes, include_dst_in_src=True)
        block_OB2IB = block_all2IB
        block_IB2IB = None
        
        return block_all2IB, block_OB2IB, block_IB2IB, subgraph_all2IB
    
    def construct_subgraph(self, IB_nodes: Tensor) -> DGLGraph:
        full_subgraph = self._construct_subgraph_1hop_neighbors(self._graph_loader.graph, IB_nodes)
        return full_subgraph

    def construct_subgraph_inner(self, IB_nodes: torch.Tensor):
        return self._construct_subgraph_1hop_neighbors(self._graph_loader.inner_graph, IB_nodes)

    def _construct_subgraph_1hop_neighbors(self, graph: DGLGraph, IB_nodes: torch.Tensor) -> DGLGraph:
        subgraph = dgl.in_subgraph(graph, IB_nodes)
        return subgraph