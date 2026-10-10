import torch
from torch import Tensor
import dgl
from typing import List, Optional

from .Batch import Batch, BatchState, SeedID

class SuperBatch(Batch):
    """超级batch类，用于存储一个period内的所有batch合并后的信息"""
    
    def __init__(self, state: int, num_layers: int = 0):
        super().__init__(state, num_layers)
        self.original_batch_size = 0
        self.original_seeds = []  # 保存原始batch的种子节点列表
        self.batch_count = 0
    
    @classmethod
    def from_batches(cls, batches: List[Batch]) -> 'SuperBatch':
        """
        类方法：将多个batch合并为一个SuperBatch
        
        Args:
            batches: 要合并的batch列表
            
        Returns:
            SuperBatch: 合并后的超级batch
        """
        if not batches:
            return None
            
        # 创建SuperBatch对象
        super_batch = cls(batches[0].state, batches[0].num_layers)
        super_batch.batch_count = len(batches)
        super_batch.original_batch_size = batches[0].seeds.original_ID.size(0)
        
        # 记录原始种子节点信息
        super_batch.original_seeds = [batch.seeds.original_ID for batch in batches]
        
        # 合并所有种子节点
        all_seeds = torch.cat([batch.seeds.original_ID for batch in batches])
        super_batch.set_seeds(all_seeds)
        
        # 如果有全局ID，也进行合并
        if batches[0].seeds.global_ID is not None:
            all_global_ids = torch.cat([batch.seeds.global_ID for batch in batches])
            super_batch.set_global_ID(all_global_ids)
        
        # 设置目标rank
        if hasattr(batches[0], '_for_rank'):
            super_batch.set_target_rank(batches[0]._for_rank)
        
        return super_batch
    
    def split_to_batches(self, graph_loader=None) -> List[Batch]:
        """
        实例方法：将超级batch拆分回原始的batch列表
        
        Args:
            graph_loader: 可选，用于构建子图的图加载器
            
        Returns:
            List[Batch]: 拆分后的batch列表
        """
        split_batches = []
        
        for i in range(self.batch_count):
            # 基本信息计算
            start_idx = i * self.original_batch_size
            end_idx = start_idx + self.original_batch_size
            
            # 创建新batch
            batch = Batch(self._state, self._num_layers)
            
            # 处理seeds
            if self.state == BatchState.PREAGGED_LOCAL:
                batch.set_seeds(self.original_seeds[i])
            
            if self.seeds.global_ID is not None:
                batch.set_global_ID(self.seeds.global_ID[start_idx:end_idx])
            
            if self.seeds.block_ID is not None:
                batch.seeds.block_ID = self.seeds.block_ID[start_idx:end_idx]
            
            if hasattr(self.seeds, 'unpurged_LID') and self.seeds.unpurged_LID is not None:
                batch.seeds.unpurged_LID = self.seeds.unpurged_LID[start_idx:end_idx]
            
            if hasattr(self.seeds, 'unpurged_GID') and self.seeds.unpurged_GID is not None:
                batch.seeds.unpurged_GID = self.seeds.unpurged_GID[start_idx:end_idx]
            
            if hasattr(self.seeds, 'valid_pos') and self.seeds.valid_pos is not None:
                batch.seeds.valid_pos = self.seeds.valid_pos[start_idx:end_idx]
            
            # 设置目标rank
            if hasattr(self, '_for_rank'):
                batch._for_rank = self._for_rank
            
            # 处理IB2IB块
            if self.state == BatchState.PREAGGED_LOCAL:
                assert self.subgraph_all2IB is not None, "subgraph_all2IB is not set for SuperBatch with state PREAGGED_LOCAL"
                current_seeds = self.original_seeds[i]
                
            # 优先使用subgraph_all2IB创建子图
            if hasattr(self, 'subgraph_all2IB') and self.subgraph_all2IB is not None:
                # 从subgraph_all2IB创建子图
                subgraph = dgl.in_subgraph(self.subgraph_all2IB, current_seeds)
                subgraph_IB2IB = dgl.out_subgraph(subgraph, current_seeds)
                block_IB2IB = dgl.to_block(subgraph_IB2IB, dst_nodes=current_seeds, include_dst_in_src=True)
                batch.set_block_IB2IB(block_IB2IB)
            elif hasattr(self, '_block_IB2IB') and self._block_IB2IB is not None:
                # 兼容处理：如果没有subgraph_all2IB，尝试从_block_IB2IB创建子图
                # 注意：这种方法可能会在某些场景下失败，因为DGL不允许从block再进行子图提取
                try:
                    subgraph = dgl.in_subgraph(self._block_IB2IB, current_seeds)
                    subgraph_IB2IB = dgl.out_subgraph(subgraph, current_seeds)
                    block_IB2IB = dgl.to_block(subgraph_IB2IB, dst_nodes=current_seeds, include_dst_in_src=True)
                    batch.set_block_IB2IB(block_IB2IB)
                except Exception as e:
                    print(f"Warning: Failed to extract subgraph from _block_IB2IB: {e}")
                    print("Please ensure subgraph_all2IB is set for SuperBatch when using split_to_batches.")
            
            # 处理输入特征
            if hasattr(self, '_feat_IB') and self._feat_IB is not None:
                batch._feat_IB = self._feat_IB[start_idx:end_idx]
            
            # 处理聚合特征（如果有）
            for l in range(self._num_layers):
                if self._feat_agged[l] is not None:
                    batch.set_agged(self._feat_agged[l][start_idx:end_idx], l)
                
                if len(self._reduced_agged) > l and self._reduced_agged[l] is not None:
                    batch.set_agged(self._reduced_agged[l][start_idx:end_idx], l, set_reduced=True)
            
            # 处理度信息（如果有）
            if hasattr(self, '_deg_IB') and self._deg_IB is not None:
                batch._deg_IB = self._deg_IB[start_idx:end_idx]
            
            # 处理临时特征（如果有）
            if hasattr(self, '_tmp_IB_layer_output') and self._tmp_IB_layer_output is not None:
                batch._tmp_IB_layer_output = self._tmp_IB_layer_output[start_idx:end_idx]
            
            # 处理历史嵌入（如果有）
            for l in range(len(self._latest_hists)):
                if self._latest_hists[l] is not None:
                    batch._latest_hists[l] = self._latest_hists[l][start_idx:end_idx]
                    
            # 如果有输出特征，也要拆分
            if hasattr(self, '_IB_outputs') and self._IB_outputs is not None:
                batch._IB_outputs = self._IB_outputs[start_idx:end_idx]
            
            split_batches.append(batch)
        
        return split_batches 