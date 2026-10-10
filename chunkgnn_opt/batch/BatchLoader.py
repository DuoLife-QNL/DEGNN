from typing import Union, List, Tuple, Optional, Callable
import torch
from torch import Tensor
from torch.utils.data import DataLoader as TorchDataLoader
import torch.nn.functional as F
from dgl import DGLGraph
from dgl.heterograph import DGLBlock
from omegaconf import DictConfig
import math

from torch.distributed import Work as DistWork
from communicator import ChunkGNNCommunicator
from loaders import LocalGraphLoader, FeatHandler

from .Batch import Batch, BatchList, BatchState
from .DataLoader import DataLoader
from .SuperBatch import SuperBatch

from .SubgraphConstructor import GASSubgConstructor

class BatchLoader(object):
    conf: DictConfig
    batch_size: int
    _drop_last: bool = True

    _iterate_nodes: Tensor
    _num_it: int
    _it_count: int

    communicator: ChunkGNNCommunicator

    graph_loader: LocalGraphLoader
    feat_loader: FeatHandler

    # dataloader: TorchDataLoader
    dataloader: DataLoader
    iterator: iter
    current_batch: Batch

    subg_constructor: GASSubgConstructor

    _FUSE_REMOTE: bool
    is_gcn2: bool
    dropout: Optional[Callable[[torch.Tensor], torch.Tensor]]
    in_linear: Optional[Callable[[torch.Tensor], torch.Tensor]]

    def __init__(self, conf: DictConfig, graph_loader: LocalGraphLoader, feat_handler: FeatHandler, communicator: ChunkGNNCommunicator, metric):
        params = conf.model.params
        self.batch_size = params.batch_size
        self.communicator = communicator
        self.graph_loader = graph_loader
        self.subg_constructor = GASSubgConstructor(graph_loader)
        self.feat_handler = feat_handler
        self._train_nodes_only = conf.training_settings.train_nodes_only
        self._iterate_nodes = graph_loader.train_idx if self._train_nodes_only else graph_loader.inner_nodes
        # self.dataloader = TorchDataLoader(dataset=self._iterate_nodes.tolist(), batch_size=self.batch_size, shuffle=conf.dataset.shuffle_data, drop_last=self._drop_last, num_workers=0)
        self.dataloader = DataLoader(nodes=self._iterate_nodes, batch_size=self.batch_size, shuffle_data=conf.dataset.shuffle_data, drop_last=self._drop_last)
        self.conf = conf
        self._FUSE_REMOTE = conf.training_settings.fuse_remote
        if conf.model.name == 'GCN2':
            self.is_gcn2 = True
        else:
            self.is_gcn2 = False
        self.dropout = lambda x: x

    def set_dropout(self, dropout: Callable[[torch.Tensor], torch.Tensor]):
        self.dropout = dropout

    def set_in_linear(self, in_linear: Callable[[torch.Tensor], torch.Tensor]):
        self.in_linear = in_linear

    def sync_num_it(self):
        num_iters = self.num_batches
        num_iters_all = self.communicator.exchange_single_number([num_iters for _ in range(self.communicator.world_size)])
        min_iterations = min(num_iters_all)
        self._num_it = min_iterations

    def new_epoch(self):
        self._it_count = 0
        self.iterator = iter(self.dataloader)

    def has_next(self):
        if self._it_count >= self._num_it:
            return False
        try:
            self.current_batch = Batch(BatchState.LOCAL, self.feat_handler.num_layers)
            self.current_batch.set_seeds(next(self.iterator))
        except StopIteration:
            return False

        self._it_count += 1
        return True
    
    @property
    def num_batches(self):
        num_nodes = self.graph_loader.num_train_nodes if self._train_nodes_only else self.graph_loader.num_inner_nodes
        ret = num_nodes / self.batch_size
        if self._drop_last:
            ret = math.floor(ret)
        else:
            ret = math.ceil(ret)
        return ret

    @property
    def batch(self):
        return self.current_batch
    
    def sync_batches(self, batch: Batch, num_nodes_in_batch: Optional[int] = None) -> BatchList:
        if self._FUSE_REMOTE:
            return self.sync_batches_fuse_remote(batch, num_nodes_in_batch)
        else:
            return self.sync_batches_naive(batch, num_nodes_in_batch)
        
    def sync_batches_naive(self, batch: Batch, num_nodes_in_batch: Optional[int] = None) -> BatchList:
        def prepare_batch(i: int, batch: Batch, recv_nodes_i: Tensor = None):
            if batch.state == BatchState.LOCAL:
                _, block_OB2IB, block_IB2IB, subgraph_all2IB = self.subg_constructor.construct_blocks(batch.seeds.original_ID, is_naive_gas=False, is_local_rank=True)
                batch.set_block_IB2IB(block_IB2IB)
                if isinstance(batch, SuperBatch):
                    batch.set_subgraph_all2IB(subgraph_all2IB)
            elif batch.state == BatchState.REMOTE:
                batch.set_global_ID(recv_nodes_i)
                batch.compute_local_ID(graph_loader=self.graph_loader)
                _, block_OB2IB, _, _ = self.subg_constructor.construct_blocks(batch.seeds.original_ID, is_naive_gas=False, is_local_rank=False)
            else:
                raise ValueError(f"Batch state {batch.state} invalid.")

            batch.set_block_OB2IB(block_OB2IB)
            batch.set_target_rank(i)
            self.fill_batch(batch)

        batch.set_global_ID(graph_loader=self.graph_loader)
        nodes = [batch.seeds.global_ID for _ in range(self.communicator.world_size)]

        # 使用传入的批次大小或默认的批次大小
        batch_size = num_nodes_in_batch if num_nodes_in_batch is not None else self.batch_size
        
        # Perform communication
        recv_nodes, comm = self.communicator.exchange_nodes(nodes, batch_size, True)

        # Prepare local first
        # TODO: Optimize this snippet, you only need to create a null list, fill n_rank-1 remote batches, and then fill the local batch in the according position
        batch_states = [BatchState.REMOTE if i != self.communicator.rank else BatchState.LOCAL 
                        for i in range(self.communicator.world_size)]
        batch_list = BatchList(batch_state=batch_states, num_layers=self.feat_handler.num_layers, num_batches=self.communicator.world_size)
        batch_list[self.communicator.rank] = batch

        i = self.communicator.rank
        batch = batch_list[i]
        prepare_batch(i, batch, recv_nodes[i])

        comm.wait()

        # Prepare remote batches
        for i, batch in enumerate(batch_list):
            if i == self.communicator.rank:
                continue
            else:
                prepare_batch(i, batch, recv_nodes[i])

        return batch_list
    
    def sync_batches_fuse_remote(self, batch: Batch, num_nodes_in_batch: Optional[int] = None) -> BatchList:
        local_batch = batch
        local_batch.set_global_ID(graph_loader=self.graph_loader)
        nodes = [local_batch.seeds.global_ID for _ in range(self.communicator.world_size)]

        # 使用传入的批次大小或默认的批次大小
        batch_size = num_nodes_in_batch if num_nodes_in_batch is not None else self.batch_size
        
        # Perform communication
        recv_nodes, comm = self.communicator.exchange_nodes(nodes, batch_size, async_comm=True)
        
        # Prepare Local Batch
        _, block_OB2IB, block_IB2IB, subgraph_all2IB = self.subg_constructor.construct_blocks(local_batch.seeds.original_ID, is_naive_gas=False, is_local_rank=True)
        local_batch.set_block_IB2IB(block_IB2IB)
        local_batch.set_block_OB2IB(block_OB2IB)
        if isinstance(local_batch, SuperBatch):
            local_batch.set_subgraph_all2IB(subgraph_all2IB)
        local_batch.set_target_rank(self.communicator.rank)
        self.fill_batch(local_batch)

        comm.wait()

        # Prepare Fused Remote Batch
        remote_batch = Batch(BatchState.REMOTE_FUSED, self.feat_handler.num_layers)
        recv_nodes_remote = recv_nodes[:self.communicator.rank] + recv_nodes[self.communicator.rank+1:]
        remote_batch.set_global_ID(torch.cat(recv_nodes_remote, dim=0))
        remote_batch.set_target_rank(-1)
        remote_batch.compute_local_ID(graph_loader=self.graph_loader)
        _, block_OB2IB, _, _ = self.subg_constructor.construct_blocks(remote_batch.seeds.original_ID, is_naive_gas=False, is_local_rank=False)
        remote_batch.set_block_OB2IB(block_OB2IB)
        self.fill_batch(remote_batch)

        batch_list = BatchList(None, self.feat_handler.num_layers)
        batch_list.append_batch((local_batch, remote_batch))

        return batch_list

    def sync_preagged_batches(self, batches: BatchList, stream: torch.cuda.Stream = None, async_comm: bool = False, skip_first: bool = False, num_nodes_in_batch: Optional[int] = None) -> Union[BatchList, Tuple[BatchList, torch.cuda.Stream]]:
        if self._FUSE_REMOTE:
            return self.sync_preagged_batches_fuse_remote(batches, stream, async_comm, skip_first, num_nodes_in_batch)
        else:
            return self.sync_preagged_batches_naive(batches, stream, async_comm, skip_first, num_nodes_in_batch)
    
    def sync_preagged_batches_naive(
            self, 
            batches: BatchList, 
            stream: torch.cuda.Stream = None, 
            async_comm: bool = False,
            skip_first: bool = False,
            num_nodes_in_batch: Optional[int] = None
    ) -> BatchList:
        local_ready = not async_comm
        if stream is not None:
            stream.wait_stream(torch.cuda.default_stream())
        else:
            stream = torch.cuda.default_stream()
        
        # 使用传入的批次大小或默认的批次大小
        batch_size = num_nodes_in_batch if num_nodes_in_batch is not None else self.batch_size
        
        with torch.cuda.stream(stream):
            num_remote_batches = self.communicator.world_size - 1
            local_batch = batches[self.communicator.rank]
            
            # 检查是否是SuperBatch类型，如果是，则创建SuperBatch类型的远程批次
            is_super_batch = isinstance(local_batch, SuperBatch)
            
            # 根据批次类型创建相应的远程批次
            if is_super_batch:
                # 对于SuperBatch类型，创建SuperBatch类型的远程批次
                recv_batches = BatchList(batch_state=[BatchState.NULL_STATE for _ in range(num_remote_batches)], num_layers=self.feat_handler.num_layers, num_batches=num_remote_batches)
                # 替换基础Batch为SuperBatch
                for i in range(recv_batches.size()):
                    super_batch = SuperBatch(BatchState.NULL_STATE, self.feat_handler.num_layers)
                    # 复制SuperBatch特有的属性
                    super_batch.batch_count = local_batch.batch_count
                    super_batch.original_batch_size = local_batch.original_batch_size
                    super_batch.original_seeds = [] # 暂时为空，之后可能需要设置
                    recv_batches[i] = super_batch
            else:
                # 对于普通Batch类型，创建普通Batch类型的远程批次
                recv_batches = BatchList(batch_state=[BatchState.NULL_STATE for _ in range(num_remote_batches)], num_layers=self.feat_handler.num_layers, num_batches=num_remote_batches)
            
            if local_ready:
                assert local_batch.state == BatchState.PREAGGED_LOCAL, f"Local pre-aggregated batch state is {local_batch.state}"
            else:
                assert local_batch.state == BatchState.LOCAL, f"Local batch state is {local_batch.state}"
            recv_batches.insert_batch(self.communicator.rank, local_batch)

            num_layers = local_batch.num_layers
            dist_works = []
            recv_feat_list_layers = []
            for l in range(num_layers):
                if l == 0 and skip_first:
                    dist_works.append(None)
                    recv_feat_list_layers.append(None)
                    continue

                feat_list = []
                for i in range(self.communicator.world_size):
                    batch = batches[i]
                    if i == self.communicator.rank:
                        if not local_ready:
                            feat = torch.zeros((batch_size, self.feat_handler.feat_dim(l)), device=self.communicator.device)
                        else:
                            feat = local_batch.get_agged(l)
                    else:
                        feat = batch.get_agged(l)
                    feat_list.append(feat)
                recv_feat_list, work = self.communicator.exchange_embeddings_single_layer(feat_list, batch_size, async_comm)
                dist_works.append(work)
                recv_feat_list_layers.append(recv_feat_list)

            for l in range(num_layers):
                if l == 0 and skip_first:
                    continue

                if async_comm:
                    dist_works[l].wait()
                for i, (batch, feat) in enumerate(zip(recv_batches, recv_feat_list_layers[l])):
                    if i != self.communicator.rank:
                        batch.set_agged(feat, l, set_reduced=False)
            
            for i, batch in enumerate(recv_batches):
                if i != self.communicator.rank:
                    batch.set_state(BatchState.PREAGGED_FROM_REMOTE)
        
        return recv_batches
    
    def sync_preagged_batches_fuse_remote(self, 
                                          batches: BatchList, 
                                          s: torch.cuda.Stream, 
                                          async_comm: bool = False,
                                          skip_first: bool = False,
                                          num_nodes_in_batch: Optional[int] = None
    ) -> Tuple[BatchList, torch.cuda.Stream]:
        local_ready = not async_comm
        if s is not None:
            s.wait_stream(torch.cuda.default_stream())
        else:
            s = torch.cuda.default_stream()
        
        # 使用传入的批次大小或默认的批次大小
        batch_size = num_nodes_in_batch if num_nodes_in_batch is not None else self.batch_size
        
        with torch.cuda.stream(s):
            assert batches.size() == 2, "Only two batches are allowed for remote fused batches"
            for batch in batches:
                if batch.state in [BatchState.LOCAL, BatchState.PREAGGED_LOCAL]:
                    if batch.state == BatchState.LOCAL:
                        assert not local_ready, "Batch state is local only when async_comm and not local_ready"
                    local_batch = batch
                elif batch.state == BatchState.PREAGGED_FOR_REMOTE_FUSED:
                    remote_batch_fused = batch
                else:
                    raise ValueError(f"Batch state {batch.state} invalid.")
            num_remote_batches = self.communicator.world_size - 1
            
            # 检查是否是SuperBatch类型，如果是，则创建SuperBatch类型的远程批次
            is_super_batch = isinstance(local_batch, SuperBatch)
            
            # 根据批次类型创建相应的远程批次
            if is_super_batch:
                # 对于SuperBatch类型，创建SuperBatch类型的远程批次
                recv_batches = BatchList(batch_state=[BatchState.NULL_STATE for _ in range(num_remote_batches)], num_layers=self.feat_handler.num_layers, num_batches=num_remote_batches)
                # 替换基础Batch为SuperBatch
                for i in range(recv_batches.size()):
                    super_batch = SuperBatch(BatchState.NULL_STATE, self.feat_handler.num_layers)
                    # 复制SuperBatch特有的属性
                    super_batch.batch_count = local_batch.batch_count
                    super_batch.original_batch_size = local_batch.original_batch_size
                    super_batch.original_seeds = [] # 暂时为空，之后可能需要设置
                    recv_batches[i] = super_batch
            else:
                # 对于普通Batch类型，创建普通Batch类型的远程批次
                recv_batches = BatchList(batch_state=[BatchState.NULL_STATE for _ in range(num_remote_batches)], num_layers=self.feat_handler.num_layers, num_batches=num_remote_batches)
            
            recv_batches.insert_batch(self.communicator.rank, local_batch)

            num_layers = local_batch.num_layers
            dist_works = []
            recv_feat_list_layers = []
            for l in range(num_layers):
                if l == 0 and skip_first:
                    dist_works.append(None)
                    recv_feat_list_layers.append(None)
                    continue

                feat_list = []
                start_idx = 0
                remote_feat = remote_batch_fused.get_agged(l)
                for i in range(self.communicator.world_size):
                    if i == self.communicator.rank:
                        if not local_ready:
                            feat = torch.zeros((batch_size, remote_feat.size(1)), dtype=remote_feat.dtype, device=remote_feat.device)
                        else:
                            feat = local_batch.get_agged(l)
                        feat_list.append(feat)
                    else:
                        end_idx = start_idx + batch_size
                        feat = remote_feat[start_idx:end_idx]
                        feat_list.append(feat)
                        start_idx = end_idx
                
                recv_feat_list, work = self.communicator.exchange_embeddings_single_layer(feat_list, batch_size, async_comm)
                dist_works.append(work)
                recv_feat_list_layers.append(recv_feat_list)

            for l in range(num_layers):
                if l == 0 and skip_first:
                    continue

                if async_comm:
                    dist_works[l].wait()
                for i, (batch, feat) in enumerate(zip(recv_batches, recv_feat_list_layers[l])):
                    if i != self.communicator.rank:
                        batch.set_agged(feat, l, set_reduced=False)
            
            for i, batch in enumerate(recv_batches):
                if i != self.communicator.rank:
                    batch.set_state(BatchState.PREAGGED_FROM_REMOTE)
        
        return recv_batches
    
    def fill_batch(self, batch: Batch):
        # fill input feats
        OB_feat = self.feat_handler.get_input_feats(batch.OB)
        batch.set_input_feat(OB_feat, 'OB')
        if batch.state == BatchState.LOCAL:
            IB_feat = self.feat_handler.get_input_feats(batch.seeds.block_ID)
            batch.set_input_feat(IB_feat, 'IB')

        # fill history feats
        for layer in range(1, self.feat_handler.num_layers):
            hist = self.feat_handler.get_hist(batch.OB, layer)
            if self.conf.training_settings.record_importance:
                hist = hist.detach().requires_grad_()
            batch.set_OB_hist(self.dropout(hist), layer)

        if self.is_gcn2:
            with torch.no_grad():
                batch.set_input_feat(
                    self.dropout(
                        F.relu(
                            self.in_linear(batch.get_input_feat('OB'))
                        )
                    ),
                    'OB'
                )

    def generate_period_batches(self, period_size=10):
        """一次性生成一个period内所有batch的种子节点"""
        period_batches = []
        period_batches.append(self.batch) # outer while already called has_next()
        for _ in range(period_size - 1):
            if not self.has_next(): # 这里判断操作使得batch idx自增了
                break
            else:
                period_batches.append(self.batch)
        return period_batches
