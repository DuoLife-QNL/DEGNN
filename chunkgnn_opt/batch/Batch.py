import copy
from typing import List, Optional, Union, Tuple
import torch
from torch import Tensor
import dgl
from dgl.heterograph import DGLBlock, DGLGraph
from loaders import LocalGraphLoader

class BatchState:
    ## Init states
    NULL_STATE = 0
    LOCAL = 1
    REMOTE = 2
    REMOTE_FUSED = 3  # Used for batch fusion (fuse_remote=True)

    # Agged Batch before Partial Result Sync (PRSync) 
    PREAGGED_LOCAL = 4
    PREAGGED_FOR_REMOTE = 5
    PREAGGED_FOR_REMOTE_FUSED = 6  # Used for batch fusion (fuse_remote=True)

    # Agged Batch after Partial Result Sync (PRSync)
    PREAGGED_FROM_REMOTE = 7
    FOR_TRAIN = 8
    TRAINED = 9
    
    # Map state values to names for debugging and logging
    _STATE_NAMES = {
        0: 'null_state',
        1: 'local',
        2: 'remote',
        3: 'remote_fused',
        4: 'preagged_local',
        5: 'preagged_for_remote',
        6: 'preagged_for_remote_fused',
        7: 'preagged_from_remote',
        8: 'for_train',
        9: 'trained'
    }
    
    @staticmethod
    def state_name(state_value):
        """Return string representation of a state value for debugging"""
        return BatchState._STATE_NAMES.get(state_value, f"Unknown state {state_value}")

class SeedID:
    # -1 means that node does not exists as a node in current rank
    original_ID: Tensor
    global_ID: Tensor

    unpurged_LID: Tensor
    unpurged_GID: Tensor
    valid_pos: Tensor
    
    # The seed IDs under DGLBlock Structure
    block_ID: Tensor

    def __init__(self) -> None:
        self.original_ID = None
        self.unpurged_LID = None
        self.unpurged_GID = None
        self.valid_pos = None
        self.global_ID = None
        self.block_ID = None

    def set_original(self, nid: Tensor):
        self.original_ID = nid
        self.valid_pos = torch.ones(nid.size(0), dtype=torch.bool)

    def lid_to_gid(self, graph_loader: LocalGraphLoader):
        if self.original_ID is not None:
            self.global_ID = graph_loader.lid2gid(self.original_ID)
        if self.unpurged_GID is not None:
            self.unpurged_LID = graph_loader.gid2lid(self.unpurged_GID)

    def set_LID(self, nid: Tensor):
        self.unpurged_LID = nid
        self.purge_ID()

    def purge_ID(self):
        self.set_valid_pos()
        self.original_ID = self.unpurged_LID[self.valid_pos]
    
    def set_valid_pos(self):
        self.valid_pos = self.unpurged_LID >= 0


class Batch(object):
    seeds: SeedID
    _state: BatchState
    _for_rank: int
    _OB: Tensor

    _embed_OB: List[Tensor]
    _feat_IB: Tensor
    _tmp_IB_layer_output: Tensor
    _feat_agged: List[Tensor]
    _reduced_agged: List[Tensor]
    _latest_hists: List[Tensor]

    _block_OB2IB: DGLBlock
    _block_IB2IB: DGLBlock
    _deg_IB: Tensor
    _deg_OB: Tensor

    gcn2_IB_input_projected: Tensor

    def __init__(self, state: int, num_layers: int = 0) -> None:
        self.seeds = SeedID()
        self.seeds.original_ID = None
        self.seeds.global_ID = None
        self.seeds.block_ID = None
        self._feat_agged = []
        self._reduced_agged = []
        self._latest_hists = []
        self.in_train_layer_increment = True 
        self.gcn2_IB_input_projected: Optional[torch.Tensor] = None
        self._tmp_IB_layer_output: Optional[torch.Tensor] = None
        self.subgraph_all2IB: Optional[DGLGraph] = None
        """
        Initiated States can be: 
        - LOCAL: A local batch is first created.
        - REMOTE: A recv buffer for a batch is created on the remote.
        - NULL_STATE: A batch with no state.
        """
        
        if not state in [
            BatchState.LOCAL, BatchState.REMOTE, BatchState.REMOTE_FUSED, BatchState.NULL_STATE,
            BatchState.PREAGGED_LOCAL, BatchState.PREAGGED_FROM_REMOTE # used only when create batch from a super batch 
                         ]:
            raise ValueError("Invalid batch state initiation.")
        if num_layers <= 0:
            raise ValueError("Number of layers must be greater than 0")
        
        self._state = state
        self._num_layers = num_layers

        # _embed_OB[0] is the input feat of OB, remainings are historical embeddings
        self._embed_OB = [None] * num_layers

        self._feat_agged = [None] * num_layers
        self._reduced_agged = [None] * num_layers
        # Below are only for hist storing, thus only with len (num_layers - 1)
        if state in [BatchState.LOCAL, BatchState.PREAGGED_LOCAL]: # preagged_local only for super batch
            self._latest_hists = [None] * (num_layers - 1)

    @property
    def IB(self):
        if self.state == BatchState.TRAINED:
            return self.seeds.block_ID
        
    @property
    def state(self) -> str:
        return self._state

    @property
    def OB(self):
        return self._OB
    
    @property
    def block_OB2IB(self):
        return self._block_OB2IB

    @property
    def num_layers(self):
        return self._num_layers
    
    @property
    def for_rank(self):
        return self._for_rank

    @property
    def feat_IB(self):
        return self._feat_IB

    @property
    def graph(self):
        return self._block_IB2IB
    
    @property
    def degree_src(self):
        return self._deg_OB

    @property
    def degree_dst(self):
        return self._deg_IB
    
    @property
    def intermediate_IB_feat(self):
        # Only used in training, for storing intermediate IB layer output after previous layer
        return self._tmp_IB_layer_output
        
    @property
    def logits(self):
        return self._IB_outputs

    def set_state(self, state: str):
        assert self.state in [
            BatchState.LOCAL, 
            BatchState.REMOTE, 
            BatchState.REMOTE_FUSED,
            BatchState.PREAGGED_LOCAL, 
            BatchState.PREAGGED_FOR_REMOTE, 
            BatchState.PREAGGED_FOR_REMOTE_FUSED,
            BatchState.PREAGGED_FROM_REMOTE,
            BatchState.FOR_TRAIN, 
            BatchState.TRAINED,
            BatchState.NULL_STATE
        ], "Batch state must be one of the following: LOCAL, REMOTE, LOCAL_PREAGGED, REMOTE_PREAGGED, FOR_TRAIN, TRAINED"

        if state == BatchState.PREAGGED_LOCAL:
            assert self.state == BatchState.LOCAL, "Only local batch can be marked as pre-agged local, but got state: {}".format(self.state)
        elif state == BatchState.PREAGGED_FOR_REMOTE:
            assert self.state == BatchState.REMOTE, "Only remote batch can be marked as pre-agged for remote, but got state: {}".format(self.state)
        elif state == BatchState.PREAGGED_FOR_REMOTE_FUSED:
            assert self.state == BatchState.REMOTE_FUSED, "Only remote fused batch can be marked as pre-agged for remote fused, but got state: {}".format(self.state)
        elif state == BatchState.PREAGGED_FROM_REMOTE:
            try:
                assert self.state == BatchState.NULL_STATE, "Only null batch can be marked as pre-agged from remote, but got state: {}".format(self.state)
            except AssertionError:
                pass
        elif state == BatchState.FOR_TRAIN:
            assert self.state == BatchState.PREAGGED_LOCAL, "Only local pre-agged batch can be marked for training, but got state: {}".format(self.state)
        elif state == BatchState.TRAINED:
            assert self.state == BatchState.FOR_TRAIN, "Only batch for training can be marked as trained, but got state: {}".format(self.state)
        elif state == BatchState.NULL_STATE:
            pass
        else:
            raise ValueError("Invalid batch state")

        self._state = state
    
    def mark_for_train(self):
        """
        @deprecated: This method is deprecated. Please use set_state() instead.
        """
        if self.state == BatchState.PREAGGED_LOCAL:
            self._state = BatchState.FOR_TRAIN
        else:
            raise ValueError("Only local pre-agged batch can be marked for training")

    def mark_trained(self):
        if self.state == BatchState.FOR_TRAIN:
            self._state = BatchState.TRAINED
        else:
            raise ValueError("Only batch for training can be marked as trained")

    def set_seeds(self, seeds: Tensor) -> None:
        self.seeds.original_ID = seeds

    def set_global_ID(self, global_ID: Tensor = None, graph_loader: LocalGraphLoader = None):
        if self.seeds.global_ID is not None:
            return

        if global_ID is not None:
            self.seeds.global_ID = global_ID
        else:
            self.seeds.lid_to_gid(graph_loader)

    def compute_local_ID(self, graph_loader: LocalGraphLoader):
        if self.state not in [BatchState.REMOTE, BatchState.REMOTE_FUSED]:
            raise ValueError("Only remote batch can set local ID from global ID")
        lids = graph_loader.gid2lid(self.seeds.global_ID)
        self.seeds.set_LID(lids)

    def set_target_rank(self, rank: int):
        # -1 means all remote ranks
        self._for_rank = rank

    def set_seeds_blockID_only(self, nids: Tensor):
        self.seeds.block_ID = nids

    def set_subgraph_all2IB(self, subgraph_all2IB: DGLGraph):
        self.subgraph_all2IB = subgraph_all2IB

    def set_block_OB2IB(self, block_OB2IB: DGLBlock) -> None:
        if self.seeds.block_ID is not None:
            if not torch.equal(self.seeds.block_ID, block_OB2IB.dstdata[dgl.NID]):
                raise RuntimeError("IB ID of block_OB2IB and block IB2IB does not match")
        else:
            self.seeds.block_ID = block_OB2IB.dstdata[dgl.NID]
        self._OB = block_OB2IB.srcdata[dgl.NID]
        self._block_OB2IB = block_OB2IB

    def set_block_IB2IB(self, block_IB2IB: DGLBlock):
        if self.seeds.block_ID is not None:
            if not torch.equal(self.seeds.block_ID, block_IB2IB.srcdata[dgl.NID]) or not torch.equal(self.seeds.block_ID, block_IB2IB.dstdata[dgl.NID]):
                raise RuntimeError("IB ID of block_OB2IB and block IB2IB does not match")
        else:
            self.seeds.block_ID = block_IB2IB.srcdata[dgl.NID]
        self._block_IB2IB = block_IB2IB

    def check_hist_layer_valid(self, layer: int):
        if layer < 1:
            raise ValueError("Cannot set history for input layer")
        elif layer >= self.num_layers:
            raise ValueError(f"Layer {layer} is out of range, current max layer is {self.num_layers - 1}")

    def set_input_feat(self, feat: Tensor, node_type: str):
        if node_type == 'IB':
            self._feat_IB = feat
        elif node_type == 'OB':
            if len(self._embed_OB) == 0:
                raise ValueError("_embed_OB is not initialized.")
            self._embed_OB[0] = feat
        else:
            raise ValueError(f"Invalid node type: {node_type}")
    
    def set_intermediate_IB_feat(self, feat: Tensor):
        self._tmp_IB_layer_output = feat

    def set_IB_latest_hist(self, hist: Tensor, layer: int):
        self.check_hist_layer_valid(layer)
        self._latest_hists[layer - 1] = hist

    def set_OB_hist(self, hist: Tensor, layer: int):
        self.check_hist_layer_valid(layer)
        self._embed_OB[layer] = hist

    def set_agged(self, feat: Tensor, layer: int, set_reduced: bool = False):
        """Set aggregated feature for a specific layer.
        
        Args:
            feat: The feature tensor to set
            layer: Layer index
            set_reduced: If True, sets reduced aggregated feature, otherwise sets regular aggregated feature
        """
        if set_reduced:
            if not (self.state == BatchState.PREAGGED_LOCAL):
                raise ValueError("Only local pre-agged batch can set reduced agged features")
            target = self._reduced_agged
        else:
            target = self._feat_agged

        if not (layer >= 0 and layer < self.num_layers):
            raise ValueError(f"Layer {layer} is out of range, must be in [0, {self.num_layers - 1}]")
        try:
            target[layer] = feat
        except:
            print(f"feat: {feat.shape}, layer: {layer}, target: {target[layer].shape}")
            raise ValueError("Failed to set agged feature")

    def get_input_feat(self, node_type: str) -> Tensor:
        """Get input features for a specific node type.
        
        Args:
            node_type: The type of node ('IB' or 'OB')
            
        Returns:
            The feature tensor for the specified node type
        """
        if node_type == 'IB':
            if self._feat_IB is None:
                raise ValueError("No features available for IB nodes")
            return self._feat_IB
        elif node_type == 'OB':
            if self._embed_OB[0] is None:
                raise ValueError("No features available for OB nodes")
            return self._embed_OB[0]
        else:
            raise ValueError(f"Invalid node type: {node_type}")
    
    def get_IB_latest_hist(self, layer: int) -> Tensor:
        """Get the latest historical embeddings for IB nodes at a specific layer.
        
        Args:
            layer: Layer index
            
        Returns:
            The historical embeddings tensor
        """
        self.check_hist_layer_valid(layer)
        hist = self._latest_hists[layer - 1]
        if hist is None:
            raise ValueError(f"No historical embeddings available for IB nodes at layer {layer}")
        return hist
    
    def get_OB_hist(self, layer: int) -> Tensor:
        """Get historical embeddings for OB nodes at a specific layer.
        
        Args:
            layer: Layer index
            
        Returns:
            The historical embeddings tensor
        """
        self.check_hist_layer_valid(layer)
        hist = self._embed_OB[layer]
        if hist is None:
            raise ValueError(f"No historical embeddings available for OB nodes at layer {layer}")
        return hist
    
    def get_agged(self, layer: int, get_reduced: bool = False) -> Tensor:
        """Get aggregated feature for a specific layer.
        
        Args:
            layer: Layer index
            set_reduced: If True, gets reduced aggregated feature, otherwise gets regular aggregated feature
            
        Returns:
            The aggregated feature tensor
        """
        if not (layer >= 0 and layer < self.num_layers):
            raise ValueError(f"Layer {layer} is out of range, must be in [0, {self.num_layers - 1}]")
        if get_reduced:
            if self.state not in [
                BatchState.FOR_TRAIN, # forward
                BatchState.PREAGGED_LOCAL, # backward
            ]:
                raise ValueError("Only local pre-agged batch or batch for training can get reduced agged features")
            feat = self._reduced_agged[layer]
        else:
            valid_states = [
                BatchState.PREAGGED_LOCAL, 
                BatchState.PREAGGED_FOR_REMOTE, 
                BatchState.PREAGGED_FOR_REMOTE_FUSED, 
                BatchState.PREAGGED_FROM_REMOTE, 
                BatchState.TRAINED, 
            ]
            if self.state not in valid_states:
                raise ValueError(f"When trying to get non-reduced feats, BatchState must be one of {valid_states}, but got {self.state}")
            feat = self._feat_agged[layer]
            
            if self.state in [
                BatchState.PREAGGED_FOR_REMOTE, 
                BatchState.PREAGGED_FOR_REMOTE_FUSED,
            ]:
                res = torch.zeros(self.seeds.unpurged_LID.size(0), feat.size(1), device=feat.device)
                res[self.seeds.valid_pos] = feat
                feat = res
                
        if feat is None:
            raise ValueError(f"No aggregated features available for layer {layer}")
        return feat

    def set_degree(self, graph_loader: LocalGraphLoader, src_nodes: bool = False, dst_nodes: bool = True):
        """
        By default, only set degree for dst nodes, which is the IB nodes. However, for models like GCN, the degree of the src nodes is also needed to perform the degree normalization. 
        If src_nodes is set to True, then the degree of the src nodes will also be set.
        """
        if src_nodes:
            self._deg_OB = graph_loader.get_degree(self.OB).float().clamp(min=1).unsqueeze(-1)
        if dst_nodes:
            self._deg_IB = graph_loader.get_degree(self.seeds.block_ID).float().clamp(min=1).unsqueeze(-1)
    
    def set_IB_outputs(self, outputs: Tensor):
        self._IB_outputs = outputs

    def clear_grad(self):
        if self.state in [BatchState.TRAINED, BatchState.PREAGGED_FOR_REMOTE, BatchState.PREAGGED_FOR_REMOTE_FUSED]:
            for layer in range(len(self._embed_OB)):
                self._embed_OB[layer].grad = None
        elif self.state == BatchState.PREAGGED_FROM_REMOTE:
            for layer in range(len(self._feat_agged)):
                self._feat_agged[layer].grad = None
        else:
            raise ValueError(f"Invalid batch state: {self.state}")

class BatchList(object):
    _batches: List[Batch]
    
    def __init__(self, batch_state: Optional[Union[str, List[str]]], num_layers: int, num_batches: int = 0):
        self._batches = []
        if num_batches != 0:
            if isinstance(batch_state, str):
                batch_states = [batch_state for _ in range(num_batches)]
            elif isinstance(batch_state, List):
                batch_states = batch_state
            elif batch_state is None:
                return
            for i in range(num_batches):
                self._batches.append(Batch(batch_states[i], num_layers))
    
    def append_batch(self, batch: Union[Batch, List[Batch], Tuple[Batch, ...]]):
        """
        Add a batch to the list.
        """
        if isinstance(batch, Batch):
            self._batches.append(batch)
        elif isinstance(batch, List):
            self._batches.extend(batch)
        elif isinstance(batch, Tuple):
            self._batches.extend(list(batch))
        
    def set_batch(self, index: int, value: Batch):
        """
        Set a batch at a specified index.
        """
        if index >= len(self._batches):
            raise IndexError("Batch index out of range")
        self._batches[index] = value
    
    def get_batch(self, index: int) -> Batch:
        """
        Get a batch by its index.
        """
        return self._batches[index]
    
    def size(self) -> int:
        """
        Return the number of batches stored.
        """
        return len(self._batches)

    def __iter__(self):
        """
        Allow iteration over all batches in the list.
        """
        return iter(self._batches)

    def __getitem__(self, index: int) -> Batch:
        """
        Allow array-style indexing to access batches.
        """
        return self.get_batch(index)
    
    def __setitem__(self, index: int, value: Batch):
        """
        Allow array-style indexing to set batches.
        """
        self.set_batch(index, value)

    def insert_batch(self, index: int, batch: Union[Batch, List[Batch], Tuple[Batch, ...]]):
        """
        Insert a batch or multiple batches at the specified index.
        
        Args:
            index: The index at which to insert the batch(es)
            batch: A single Batch object or a list/tuple of Batch objects to insert
        """
        if isinstance(batch, Batch):
            self._batches.insert(index, batch)
        elif isinstance(batch, (List, Tuple)):
            for i, b in enumerate(batch):
                self._batches.insert(index + i, b)