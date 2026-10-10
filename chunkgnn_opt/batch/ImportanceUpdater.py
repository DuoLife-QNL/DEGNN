import torch
from torch import Tensor
from typing import List, Dict
from .Batch import Batch, BatchList, BatchState
from loaders import FeatHandler
from communicator import ChunkGNNCommunicator
from omegaconf import DictConfig
from typing import Union

class ImportanceUpdater:
    """Handles updating importance scores for OB nodes based on gradient information"""
    
    def __init__(self, 
                conf: DictConfig, 
                feat_handler: FeatHandler, 
                communicator: ChunkGNNCommunicator, 
                use_decay: bool = True,
                decay_factor: float = 0.999, 
                deduplicate_nodes: bool = True):
        self.batch_size = conf.model.params.batch_size

        self.decay_factor = decay_factor
        self.use_decay = use_decay
        self.feat_handler = feat_handler
        self.communicator = communicator
        self.deduplicate_nodes = deduplicate_nodes
        
    def _update_scores(self, layer: int, nodes: Tensor, scores_incre: Tensor):
        """Update importance scores for given nodes
        
        Args:
            layer: Layer number (1-based indexing)
            nodes: Node IDs to update
            scores: New importance scores for the nodes
        """
        # Get existing scores from feat_handler
        existing_scores = self.feat_handler.get_importance_scores(layer, nodes)
        # Check if all elements in existing_scores are >= 0
        if existing_scores is None:
            raise ValueError(f"Existing importance scores for layer {layer} are None")
        
        if torch.any(existing_scores < 0):
            raise ValueError(f"All importance scores must be greater than 0, but found non-positive values in layer {layer}")
        
        # Calculate new scores with decay
        new_scores = self.decay_factor * existing_scores + (1 - self.decay_factor) * scores_incre
        
        # Update scores in feat_handler
        self.feat_handler.update_importance_scores(layer, nodes, new_scores)
        

    def _exchange_gradients(self, agged_batches_after_PRSync: BatchList, agged_batches_before_PRSync: BatchList, layer: int) -> Union[List[Tensor], Tensor]:
        """Exchange gradients between ranks for a single layer
        
        Returns:
            List of gradients for each rank's nodes
        """
        # Collect gradients from received batches
        grad_tensors = []
        for batch in agged_batches_after_PRSync:
            if batch.state == BatchState.TRAINED:
                grad = torch.zeros((self.batch_size, self.feat_handler.feat_dim(layer)), device=self.communicator.device)
            elif batch.state == BatchState.PREAGGED_FROM_REMOTE:
                agged_feats = batch.get_agged(layer)
                if agged_feats.grad is None:
                    raise ValueError(f"Gradient is None for aggregated features in layer {layer}")
                grad = agged_feats.grad
            else:
                raise ValueError(f"Batch state {batch.state} invalid.")
            
            grad_tensors.append(grad)

        # Exchange gradients back to original ranks
        recv_grads, _ = self.communicator.exchange_embeddings_single_layer(
            grad_tensors,
            size=agged_batches_before_PRSync[0].get_agged(layer).size(0),  # Assuming same batch size
            async_op=False
        )

        if agged_batches_before_PRSync.size() == 2 and any(batch.state == BatchState.PREAGGED_FOR_REMOTE_FUSED for batch in agged_batches_before_PRSync):
            # fuse remote is enabled, we need to cat the grads, to match the length of agged feats of
            # agged_batch_for_remote_fused
            grads = torch.cat(recv_grads[:self.communicator.rank] + recv_grads[self.communicator.rank + 1:])
        else:
            grads = recv_grads
        return grads
        
    def _backpropagate_gradients(self, agged_batches_before_PRSync: BatchList, recv_grads: Union[List[Tensor], Tensor], layer: int):
        """Backpropagate gradients through the computation graph
        
        Args:
            agged_batches_before_PRSync: List of batches sent to remote ranks
            recv_grads: List of gradients from remote ranks
            layer: Layer number
        """
        if agged_batches_before_PRSync.size() == 2:
            assert any(batch.state == BatchState.PREAGGED_FOR_REMOTE_FUSED for batch in agged_batches_before_PRSync), "Only remote fused batch can be marked as pre-agged for remote fused, but got state: {}".format(agged_batches_before_PRSync[0].state)
            assert isinstance(recv_grads, Tensor), "recv_grads must be a tensor when agged_batches_before_PRSync.size() == 2, which is for remote fused batches"
            for agged_batch in agged_batches_before_PRSync:
                if agged_batch.state == BatchState.PREAGGED_FOR_REMOTE_FUSED:
                    agged_batch.get_agged(layer).backward(recv_grads)
                else:
                    continue
        else:
            for batch, grad in zip(agged_batches_before_PRSync, recv_grads):
                if batch.state == BatchState.TRAINED:
                    continue  # No need to backprop for trained batches
                elif batch.state == BatchState.PREAGGED_FOR_REMOTE:
                    # Get the aggregated features that need gradient
                    agged_feat = batch.get_agged(layer)
                    
                    # Backward pass through aggregation
                    agged_feat.backward(grad)
                else:
                    raise ValueError(f"Batch state {batch.state} invalid.")
    
    def _calculate_importance(self, agged_batches_before_PRSync: BatchList, layer: int) -> List[Dict]:
        """Calculate importance scores from gradients
        
        Args:
            agged_batches_before_PRSync: List of batches with gradients
            layer: Layer number
            
        Returns:
            List of dictionaries containing nodes and their importance scores
        """
        importance_scores = []
        
        for batch in agged_batches_before_PRSync:
            if batch.state not in [BatchState.TRAINED, BatchState.PREAGGED_FOR_REMOTE, BatchState.PREAGGED_FOR_REMOTE_FUSED]:
                raise ValueError(f"Batch state {batch.state} invalid.")

            if not layer >= 1: 
                raise ValueError(f"Layer {layer} must be greater than or equal to 1")

            grads = batch.get_OB_hist(layer).grad
            
            if grads is None:
                raise ValueError(f"Gradient is None for OB nodes in layer {layer}. Batch state: {batch.state}")
                
            # Get nodes from batch
            nodes = batch.OB
            
            # Calculate importance scores from gradients
            scores = torch.norm(grads, dim=1)  # L2 norm of gradients
            
            importance_scores.append({"nodes": nodes, "scores": scores})
            
        return importance_scores
        
    def _update_importance_scores(self, agged_batches_before_PRSync: BatchList, importance_scores: List[Dict], layer: int):
        """Update importance scores in the feature handler
        
        Args:
            agged_batches_before_PRSync: List of batches
            importance_scores: List of dictionaries containing nodes and their importance scores
            layer: Layer number
        """
        if self.deduplicate_nodes:
            # Aggregate scores for duplicate nodes
            node_to_score = {}
            
            # Process all dictionaries and aggregate scores for duplicate nodes
            for score_dict in importance_scores:
                nodes = score_dict["nodes"]
                scores = score_dict["scores"]
                
                # Ensure nodes is a tensor
                if not isinstance(nodes, torch.Tensor):
                    raise TypeError(f"nodes must be a torch.Tensor, but got {type(nodes)}")
                
                # Ensure scores is a tensor
                if not isinstance(scores, torch.Tensor):
                    raise TypeError(f"scores must be a torch.Tensor, but got {type(scores)}")
                
                # Convert to CPU for dictionary operations
                nodes_cpu = nodes.cpu()
                
                # Aggregate scores for each node
                for i, node in enumerate(nodes_cpu):
                    node_id = node.item()
                    if node_id in node_to_score:
                        node_to_score[node_id] += scores[i].item()
                    else:
                        node_to_score[node_id] = scores[i].item()
            
            # Convert the aggregated data back to tensors
            if node_to_score:
                unique_nodes = torch.tensor(list(node_to_score.keys()), dtype=torch.long, device=self.communicator.device)
                aggregated_scores = torch.tensor(list(node_to_score.values()), dtype=torch.float, device=self.communicator.device)
                
                # Update importance scores with deduplicated nodes and aggregated scores
                self._update_scores(layer, unique_nodes, aggregated_scores)
        else:
            # No deduplication, update scores for each dictionary separately
            for score_dict in importance_scores:
                nodes = score_dict["nodes"]
                scores = score_dict["scores"]
                
                # Ensure nodes is a tensor
                if not isinstance(nodes, torch.Tensor):
                    raise TypeError(f"nodes must be a torch.Tensor, but got {type(nodes)}")
                
                # Ensure scores is a tensor
                if not isinstance(scores, torch.Tensor):
                    raise TypeError(f"scores must be a torch.Tensor, but got {type(scores)}")
                
                # Update importance scores directly
                self._update_scores(layer, nodes, scores)

    def update_importance(self, agged_batches_after_PRSync: BatchList, agged_batches_before_PRSync: BatchList):
        """Update importance scores based on gradients from aggregated features
        
        Args:
            agged_batches_after_PRSync: List of batches received from remote ranks after pre-aggregation
            agged_batches_before_PRSync: List of batches that have been pre-aggregated and ready to be sent to remote ranks
        """
        # Get number of layers from first batch
        num_layers = self.feat_handler.num_layers
        
        # Process each layer
        for layer in range(1, num_layers):
            # Stage 1: Exchange gradients for the layer
            recv_grads = self._exchange_gradients(agged_batches_after_PRSync, agged_batches_before_PRSync, layer)
            
            # Stage 2: Backpropagate gradients
            self._backpropagate_gradients(agged_batches_before_PRSync, recv_grads, layer)
            
            # Stage 3: Calculate importance scores
            importance_scores = self._calculate_importance(agged_batches_before_PRSync, layer)
            
            # Stage 4: Update importance scores
            self._update_importance_scores(agged_batches_before_PRSync, importance_scores, layer)

        # Clear gradients after processing
        for batch in agged_batches_after_PRSync:
            batch.clear_grad()

        for batch in agged_batches_before_PRSync:
            batch.clear_grad()