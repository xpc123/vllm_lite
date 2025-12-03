"""KV Cache management for PagedAttention.

This module manages the Key-Value cache for transformer models,
organizing it into physical blocks that can be efficiently shared
and allocated.
"""

import torch
from typing import List, Tuple, Optional
import logging

from vllm_lite.config import ModelConfig, CacheConfig, DeviceConfig

logger = logging.getLogger(__name__)


class KVCache:
    """Manages the Key-Value cache for a transformer model.
    
    The cache is organized as a collection of physical blocks that can
    be shared across sequences (e.g., for shared prompt prefixes).
    
    Cache shape: [num_blocks, 2, num_kv_heads, block_size, head_dim]
    - num_blocks: Total number of physical blocks
    - 2: Key and Value
    - num_kv_heads: Number of key-value heads (for GQA/MQA)
    - block_size: Number of tokens per block
    - head_dim: Dimension of each attention head
    """
    
    def __init__(
        self,
        model_config: ModelConfig,
        cache_config: CacheConfig,
        device_config: DeviceConfig,
    ):
        """Initialize the KV cache.
        
        Args:
            model_config: Model configuration.
            cache_config: Cache configuration.
            device_config: Device configuration.
        """
        self.model_config = model_config
        self.cache_config = cache_config
        self.device_config = device_config
        
        self.num_layers = model_config.num_hidden_layers
        self.num_kv_heads = model_config.num_key_value_heads
        self.head_dim = model_config.hidden_size // model_config.num_attention_heads
        self.block_size = cache_config.block_size
        self.num_blocks = cache_config.num_gpu_blocks
        
        self.device = self._get_device()
        self.dtype = self._get_dtype()
        
        # Initialize cache tensors for each layer
        self.cache = self._allocate_cache()
        
        logger.info(
            f"KV Cache initialized: {self.num_layers} layers, "
            f"{self.num_blocks} blocks, block_size={self.block_size}, "
            f"shape per layer: [2, {self.num_kv_heads}, {self.block_size}, {self.head_dim}]"
        )
    
    def _get_device(self) -> torch.device:
        """Get the torch device."""
        if self.device_config.device == "cuda":
            if torch.cuda.is_available():
                return torch.device(f"cuda:{self.device_config.device_id}")
        return torch.device("cpu")
    
    def _get_dtype(self) -> torch.dtype:
        """Get the dtype for cache tensors."""
        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "auto": torch.float16 if self.device.type == "cuda" else torch.float32,
        }
        return dtype_map.get(self.model_config.dtype, torch.float16)
    
    def _allocate_cache(self) -> List[torch.Tensor]:
        """Allocate cache tensors for all layers.
        
        Returns:
            List of cache tensors, one per layer.
        """
        cache = []
        for _ in range(self.num_layers):
            # Shape: [num_blocks, 2, num_kv_heads, block_size, head_dim]
            layer_cache = torch.zeros(
                self.num_blocks,
                2,  # Key and Value
                self.num_kv_heads,
                self.block_size,
                self.head_dim,
                dtype=self.dtype,
                device=self.device,
            )
            cache.append(layer_cache)
        return cache
    
    def get_cache(self, layer_idx: int) -> torch.Tensor:
        """Get the cache tensor for a specific layer.
        
        Args:
            layer_idx: Index of the transformer layer.
            
        Returns:
            Cache tensor for the layer.
        """
        return self.cache[layer_idx]
    
    def get_kv_for_blocks(
        self,
        layer_idx: int,
        block_ids: List[int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get key and value tensors for specific blocks.
        
        Args:
            layer_idx: Index of the transformer layer.
            block_ids: List of physical block IDs to retrieve.
            
        Returns:
            Tuple of (keys, values) tensors.
        """
        layer_cache = self.cache[layer_idx]
        
        # Gather blocks
        blocks = layer_cache[block_ids]  # [num_blocks, 2, num_kv_heads, block_size, head_dim]
        
        # Split into keys and values
        keys = blocks[:, 0]  # [num_blocks, num_kv_heads, block_size, head_dim]
        values = blocks[:, 1]  # [num_blocks, num_kv_heads, block_size, head_dim]
        
        return keys, values
    
    def set_kv_for_block(
        self,
        layer_idx: int,
        block_id: int,
        keys: torch.Tensor,
        values: torch.Tensor,
        start_idx: int = 0,
    ):
        """Set key and value tensors for a specific block.
        
        Args:
            layer_idx: Index of the transformer layer.
            block_id: Physical block ID to update.
            keys: Key tensor to store.
            values: Value tensor to store.
            start_idx: Starting position within the block.
        """
        layer_cache = self.cache[layer_idx]
        
        # keys/values shape: [num_kv_heads, num_tokens, head_dim]
        num_tokens = keys.shape[1]
        end_idx = start_idx + num_tokens
        
        # Store keys and values
        layer_cache[block_id, 0, :, start_idx:end_idx, :] = keys
        layer_cache[block_id, 1, :, start_idx:end_idx, :] = values
    
    def clear(self):
        """Clear the entire cache."""
        for layer_cache in self.cache:
            layer_cache.zero_()
        logger.info("KV Cache cleared")
    
    def get_memory_usage(self) -> int:
        """Get the total memory usage of the cache in bytes.
        
        Returns:
            Memory usage in bytes.
        """
        total_bytes = 0
        for layer_cache in self.cache:
            total_bytes += layer_cache.element_size() * layer_cache.nelement()
        return total_bytes
    
    def get_memory_usage_mb(self) -> float:
        """Get the total memory usage in megabytes.
        
        Returns:
            Memory usage in MB.
        """
        return self.get_memory_usage() / (1024 * 1024)
