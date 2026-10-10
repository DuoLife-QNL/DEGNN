from typing import Optional, List

import sys
sys.path.append("..")

import torch
from torch import Tensor
from helper import Metric
from dgl import DGLGraph
from dgl.heterograph import DGLBlock

from .DeviceHandler import DeviceHandler

class History(object):
    def __init__(
            self, num_embeddings: int, embedding_dim: int,
            device: Optional[torch.device] = None,
            conf = None
        ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.conf = conf
        requires_grad = True if self.conf.training_settings.record_importance else False
        # Enable gradient computation for embeddings
        self.emb = torch.empty(num_embeddings, embedding_dim, device=device, requires_grad=requires_grad)
        
        if device is None:
            self.device = torch.device('cpu')
        else:
            self.device = device
            
        self.reset_parameters()

    def reset_parameters(self):
        with torch.no_grad():
            self.emb.fill_(0)

    def pull(self, n_id: Optional[Tensor] = None) -> Tensor:
        with torch.no_grad():
            return self.emb[n_id] if n_id is not None else self.emb
    
    def push(self, x: Tensor, n_id: Optional[Tensor]):
        with torch.no_grad():
            self.emb[n_id] = x
            
    def memory_usage(self) -> float:
        """Calculate memory usage of embeddings in GB"""
        # Calculate bytes used: num_elements * element_size
        num_elements = self.num_embeddings * self.embedding_dim
        element_size = self.emb.element_size()  # bytes per element
        bytes_used = num_elements * element_size
        
        # Convert to GB
        return bytes_used / (1024 ** 3)

class QuantizedHistory(object):
    def __init__(
            self, num_embeddings: int, embedding_dim: int,
            device: Optional[torch.device] = None,
            conf = None
        ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.conf = conf
        
        if device is None:
            self.device = torch.device('cpu')
        else:
            self.device = device
            
        # Scale and zero point for quantization
        self.scale = torch.ones(1, device=self.device)
        self.zero_point = torch.zeros(1, device=self.device, dtype=torch.int32)
        
        # Quantized storage (int8)
        self.quantized_emb = torch.zeros(num_embeddings, embedding_dim, device=self.device, dtype=torch.int8)
        
        # Keep track of min/max values
        self.min_val = torch.tensor(0.0, device=self.device)
        self.max_val = torch.tensor(0.0, device=self.device)
        
        # Determine which quantization scheme to use
        # 'full_range' maps [min_val, max_val] to [-128, 127] 
        # 'legacy' maps [min_val, max_val] to approximately [0, 255] then clamps within [-128, 127]
        self.quant_scheme = conf.training_settings.get('quantization_scheme', 'full_range')
        
        self.reset_parameters()

    def reset_parameters(self):
        with torch.no_grad():
            self.quantized_emb.fill_(0)
            self.min_val = torch.tensor(0.0, device=self.device)
            self.max_val = torch.tensor(0.0, device=self.device)
            self.scale = torch.ones(1, device=self.device)
            self.zero_point = torch.zeros(1, device=self.device, dtype=torch.int32)

    def quantize(self, x: Tensor) -> Tensor:
        """Convert floating point tensor to int8 quantized tensor"""
        with torch.no_grad():
            # Update min/max values from the new data
            batch_min = x.min()
            batch_max = x.max()
            
            # Update global min/max
            if batch_min < self.min_val:
                self.min_val = batch_min
            if batch_max > self.max_val:
                self.max_val = batch_max
                
            # Calculate scale for int8 range 
            scale = (self.max_val - self.min_val) / 255.0 if self.max_val > self.min_val else torch.ones(1, device=self.device)
            
            # Calculate zero point based on selected quantization scheme
            if self.quant_scheme == 'full_range':
                # Maps min_val exactly to -128 and max_val to 127
                zero_point = (-128 - (self.min_val / scale).round()).to(torch.int32) if scale.item() != 0 else torch.zeros(1, device=self.device, dtype=torch.int32)
            else:  # legacy scheme
                # Original method that mapped min_val close to 0
                zero_point = (-self.min_val / scale).round().clamp(-128, 127).to(torch.int32) if scale.item() != 0 else torch.zeros(1, device=self.device, dtype=torch.int32)
            
            # Update scale and zero point
            self.scale = scale
            self.zero_point = zero_point
            
            # Quantize using the full INT8 range
            quantized = ((x / scale) + zero_point).round().clamp(-128, 127).to(torch.int8)
            return quantized
            
    def dequantize(self, q: Tensor) -> Tensor:
        """Convert int8 quantized tensor back to floating point"""
        with torch.no_grad():
            # Dequantize
            return (q.to(torch.float32) - self.zero_point) * self.scale
    
    def pull(self, n_id: Optional[Tensor] = None) -> Tensor:
        """Get dequantized embeddings"""
        with torch.no_grad():
            quantized = self.quantized_emb[n_id] if n_id is not None else self.quantized_emb
            return self.dequantize(quantized)
    
    def push(self, x: Tensor, n_id: Optional[Tensor]):
        """Quantize and store embeddings"""
        with torch.no_grad():
            x = x.to(self.device)
            quantized = self.quantize(x)
            
            if n_id is not None:
                self.quantized_emb[n_id] = quantized
            else:
                self.quantized_emb = quantized
                
    def memory_usage(self) -> float:
        """Calculate memory usage of quantized embeddings in GB"""
        # Calculate bytes used: num_elements * element_size
        num_elements = self.num_embeddings * self.embedding_dim
        element_size = self.quantized_emb.element_size()  # bytes per element
        bytes_used = num_elements * element_size
        
        # Add overhead for scale and zero_point
        scale_bytes = self.scale.element_size() * self.scale.numel()
        zero_point_bytes = self.zero_point.element_size() * self.zero_point.numel()
        bytes_used += scale_bytes + zero_point_bytes
        
        # Convert to GB
        return bytes_used / (1024 ** 3)

class FeatHandler(object):    
    device_handler: DeviceHandler
    hist_device: torch.device
    _num_nodes: int
    _input_feats: Tensor
    _in_channels: int
    _hidden_channels: int
    _histories: List[History]
    _num_layers: int
    _record_importance: bool
    _use_importance_masking: bool
    _importance_threshold: float
    _prev_masks: List[Optional[Tensor]]
    _curr_masks: List[Optional[Tensor]]
    _importance_scores: List[Tensor]
    _use_quantization: bool

    def __init__(self, device_handler, conf) -> None:
        self.conf = conf
        self.device_handler = device_handler
        self._num_layers = conf.model.params.architecture.num_layers
        self._in_channels = None
        self._input_feats = None
        self._record_importance = conf.training_settings.record_importance
        self._use_importance_masking = conf.training_settings.use_importance_masking
        self._importance_threshold = conf.training_settings.importance_threshold
        self._prev_masks = None
        self._curr_masks = None
        self._importance_scores = None
        # Default to False if not specified in conf
        self._use_quantization = conf.training_settings.get('use_quantization', False)

    def _initialize_importance_scores(self):
        """Initialize importance scores tensor for each layer"""
        if not hasattr(self, '_num_nodes'):
            return  # Wait until num_nodes is set
            
        if self._record_importance:
            # Create a list of tensors, one for each layer (except input layer)
            self._importance_scores = [
                torch.zeros(self._num_nodes, device=self.hist_device)
                for _ in range(self._num_layers - 1)
            ]

    def set_input_feats_all_nodes(self, input_features: Tensor):
        self._input_feats = input_features
        self._num_nodes = input_features.shape[0]
        self._in_channels = input_features.shape[1]
        
    @property
    def num_layers(self):
        return len(self._histories) + 1
    
    def init_hist(self, hidden_channels: int, num_layers: int):
        self._hidden_channels = hidden_channels
        self._num_layers = num_layers
        self.hist_device = self.device_handler.device
        
        # Initialize histories with appropriate type based on quantization setting
        if self._use_quantization:
            self._histories = [
                QuantizedHistory(self._num_nodes, hidden_channels, device=self.hist_device, conf=self.conf)
                for _ in range(num_layers - 1)
            ]
        else:
            self._histories = [
                History(self._num_nodes, hidden_channels, device=self.hist_device, conf=self.conf)
                for _ in range(num_layers - 1)
            ]
        
        # Initialize importance tracking structures
        if self._record_importance:
            self._prev_masks = [None] * (num_layers - 1)
            self._curr_masks = [None] * (num_layers - 1)
        
            # Initialize importance scores storage
            self._initialize_importance_scores()

    def get_input_feats(self, n_id: Optional[Tensor] = None):
        if n_id is not None:
            return self._input_feats[n_id]
        else:
            return self._input_feats
            
    def get_hist(self, n_id: Tensor, layer: int):
        if layer < 1 or layer >= self.num_layers:
            raise ValueError(f"Invalid layer number: {layer}")
            
        n_id = n_id.to(self.hist_device)
        hist = self._histories[layer - 1].pull(n_id)
        
        # Apply masking if enabled
        if self._record_importance and self._use_importance_masking and self._curr_masks[layer - 1] is not None:
            # Get mask for requested nodes
            node_mask = self._curr_masks[layer - 1][n_id]
            
            # Check which nodes changed from unimportant to important
            if self._prev_masks[layer - 1] is not None:
                prev_mask = self._prev_masks[layer - 1][n_id]
                newly_important = (prev_mask == 0) & (node_mask == 1)
                
                # Reset embeddings for newly important nodes to zero
                if newly_important.any():
                    hist[newly_important] = 0
            
            # Apply mask - zero out unimportant nodes
            hist = hist * node_mask.unsqueeze(-1)
            
        return hist

    def set_hist(self, layer: int, x: Tensor, n_id: Tensor):
        # Note that layer is in range [1, num_layers - 1]
        if layer == 0:
            raise RuntimeError("Cannot store history for input layer")
        elif layer > self.num_layers:
            raise RuntimeError("Invalid layer number")
        x = x.to(self.hist_device)
        n_id = n_id.to(self.hist_device)
        self._histories[layer - 1].push(x, n_id)

    def feat_dim(self, layer: int):
        if layer == 0:
            return self._in_channels
        elif 0 < layer < self.num_layers:
            return self._hidden_channels
        else:
            raise RuntimeError("Invalid layer number")

    def get_importance_scores(self, layer: int, nodes: Tensor) -> Tensor:
        """Get importance scores for specified nodes at given layer
        
        Args:
            layer: Layer number (1-based indexing)
            nodes: Node IDs to get scores for
            
        Returns:
            Tensor of importance scores
        """
        if not self._record_importance:
            return torch.zeros_like(nodes, dtype=torch.float32)
            
        if layer < 1 or layer >= self._num_layers:
            raise ValueError(f"Invalid layer number: {layer}")
            
        return self._importance_scores[layer - 1][nodes]
        
    def update_importance_scores(self, layer: int, nodes: Tensor, scores: Tensor):
        """Update importance scores for specified nodes at given layer
        
        Args:
            layer: Layer number (1-based indexing)
            nodes: Node IDs to update
            scores: New importance scores
        """
        if not self._record_importance:
            return
            
        if layer < 1 or layer >= self._num_layers:
            raise ValueError(f"Invalid layer number: {layer}")
            
        self._importance_scores[layer - 1][nodes] = scores
        
        # Update importance masks if masking is enabled
        if self._use_importance_masking:
            self._update_importance_masks(layer)
        
    def clear_importance_scores(self):
        """Reset all importance scores to zero for all layers"""
        if not self._record_importance or self._importance_scores is None:
            return
            
        for scores in self._importance_scores:
            scores.zero_()

    def get_memory_usage(self) -> dict:
        """Calculate memory usage of all histories in GB"""
        if not hasattr(self, '_histories'):
            return {"total_memory_gb": 0}
            
        # Calculate memory usage for each history
        memory_usage = {f"layer_{i+1}_memory_gb": hist.memory_usage() 
                         for i, hist in enumerate(self._histories)}
        
        # Calculate total memory usage
        total_hist_mem = sum(memory_usage.values())
        memory_usage["total_memory_gb"] = total_hist_mem
        memory_usage["total_hist_memory_gb"] = total_hist_mem
        
        # Add input features memory if available
        if self._input_feats is not None:
            input_bytes = self._input_feats.element_size() * self._input_feats.numel()
            input_memory_gb = input_bytes / (1024 ** 3)
            memory_usage["input_features_memory_gb"] = input_memory_gb
            memory_usage["total_memory_gb"] += input_memory_gb
            
        # Add information about quantization
        memory_usage["is_quantized"] = self._use_quantization
        
        return memory_usage

    def _update_importance_masks(self, layer: int):
        """Update importance masks based on threshold for given layer"""
        if not self._record_importance or self._importance_scores is None:
            return
        
        scores = self._importance_scores[layer - 1]
        if scores is None:
            return
        
        # Calculate threshold value for top k%
        k = int(scores.size(0) * self._importance_threshold)
        threshold = torch.topk(scores, k, largest=True)[0][-1]
        
        # Create new mask (1 for important nodes, 0 for unimportant)
        new_mask = (scores >= threshold).float()
        
        # Store previous mask before updating
        self._prev_masks[layer - 1] = self._curr_masks[layer - 1]
        self._curr_masks[layer - 1] = new_mask