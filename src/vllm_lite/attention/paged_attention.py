"""
PagedAttention kernel implementation.

This module implements the core PagedAttention mechanism that enables
efficient KV cache management by storing keys and values in non-contiguous
memory blocks.
"""

import torch
import torch.nn.functional as F
from typing import Optional


def paged_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    block_size: int,
    num_kv_heads: Optional[int] = None,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """
    PagedAttention kernel (PyTorch implementation).
    
    This is a reference implementation of PagedAttention in pure PyTorch.
    For production use, this should be replaced with an optimized kernel
    (e.g., using Triton or CUDA).
    
    Args:
        query: Query tensor of shape (num_seqs, num_heads, head_size)
        key_cache: Key cache tensor of shape (num_blocks, num_kv_heads, block_size, head_size)
        value_cache: Value cache tensor of shape (num_blocks, num_kv_heads, block_size, head_size)
        block_tables: Block table mapping of shape (num_seqs, max_num_blocks_per_seq)
        context_lens: Context length for each sequence of shape (num_seqs,)
        block_size: Number of tokens per block
        num_kv_heads: Number of KV heads (for GQA/MQA). If None, uses num_heads
        scale: Attention scale factor. If None, uses 1/sqrt(head_size)
        
    Returns:
        Output tensor of shape (num_seqs, num_heads, head_size)
    """
    num_seqs, num_heads, head_size = query.shape
    
    if num_kv_heads is None:
        num_kv_heads = num_heads
    
    if scale is None:
        scale = 1.0 / (head_size ** 0.5)
    
    # Output tensor
    output = torch.zeros_like(query)
    
    # Process each sequence
    for seq_idx in range(num_seqs):
        seq_len = context_lens[seq_idx].item()
        
        if seq_len == 0:
            continue
        
        # Get blocks for this sequence
        num_blocks = (seq_len + block_size - 1) // block_size
        block_indices = block_tables[seq_idx, :num_blocks]
        
        # Gather keys and values from blocks
        # Shape: (num_blocks, num_kv_heads, block_size, head_size)
        seq_keys = key_cache[block_indices]
        seq_values = value_cache[block_indices]
        
        # Reshape to (num_kv_heads, num_blocks * block_size, head_size)
        seq_keys = seq_keys.permute(1, 0, 2, 3).reshape(
            num_kv_heads, num_blocks * block_size, head_size
        )
        seq_values = seq_values.permute(1, 0, 2, 3).reshape(
            num_kv_heads, num_blocks * block_size, head_size
        )
        
        # Truncate to actual sequence length
        seq_keys = seq_keys[:, :seq_len, :]
        seq_values = seq_values[:, :seq_len, :]
        
        # Handle Grouped Query Attention (GQA) or Multi-Query Attention (MQA)
        if num_kv_heads < num_heads:
            # Repeat KV heads to match query heads
            num_groups = num_heads // num_kv_heads
            # Shape: (num_heads, seq_len, head_size)
            seq_keys = seq_keys.repeat_interleave(num_groups, dim=0)
            seq_values = seq_values.repeat_interleave(num_groups, dim=0)
        
        # Compute attention for this sequence
        # query[seq_idx]: (num_heads, head_size)
        # seq_keys: (num_heads, seq_len, head_size)
        # seq_values: (num_heads, seq_len, head_size)
        
        # Compute attention scores
        # Shape: (num_heads, seq_len)
        attn_scores = torch.matmul(
            query[seq_idx].unsqueeze(1),  # (num_heads, 1, head_size)
            seq_keys.transpose(1, 2)      # (num_heads, head_size, seq_len)
        ).squeeze(1) * scale
        
        # Apply softmax
        attn_weights = F.softmax(attn_scores, dim=-1)
        
        # Apply attention to values
        # Shape: (num_heads, head_size)
        attn_output = torch.matmul(
            attn_weights.unsqueeze(1),  # (num_heads, 1, seq_len)
            seq_values                   # (num_heads, seq_len, head_size)
        ).squeeze(1)
        
        output[seq_idx] = attn_output
    
    return output


def reshape_and_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """
    Reshape keys and values and store them in the KV cache.
    
    This function takes keys and values from the model output and stores
    them in the paged KV cache according to the slot mapping.
    
    Args:
        key: Key tensor of shape (num_tokens, num_kv_heads, head_size)
        value: Value tensor of shape (num_tokens, num_kv_heads, head_size)
        key_cache: Key cache tensor of shape (num_blocks, num_kv_heads, block_size, head_size)
        value_cache: Value cache tensor of shape (num_blocks, num_kv_heads, block_size, head_size)
        slot_mapping: Slot mapping tensor of shape (num_tokens,) indicating where to store each token
    """
    num_tokens = key.shape[0]
    
    # Extract block size from cache shape
    block_size = key_cache.shape[2]
    
    # Store each token in the cache
    for token_idx in range(num_tokens):
        slot_idx = slot_mapping[token_idx].item()
        
        if slot_idx < 0:
            # Skip invalid slots
            continue
        
        # Compute block and offset
        block_idx = slot_idx // block_size
        block_offset = slot_idx % block_size
        
        # Store key and value
        key_cache[block_idx, :, block_offset, :] = key[token_idx]
        value_cache[block_idx, :, block_offset, :] = value[token_idx]


def paged_attention_with_kv_cache(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    block_size: int,
    num_kv_heads: Optional[int] = None,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """
    PagedAttention with KV cache update.
    
    This is a combined operation that:
    1. Stores the new keys and values in the cache
    2. Computes attention using the updated cache
    
    Args:
        query: Query tensor of shape (num_tokens, num_heads, head_size)
        key: Key tensor of shape (num_tokens, num_kv_heads, head_size)
        value: Value tensor of shape (num_tokens, num_kv_heads, head_size)
        key_cache: Key cache tensor
        value_cache: Value cache tensor
        slot_mapping: Slot mapping for storing KV
        block_tables: Block tables for reading KV
        context_lens: Context lengths
        block_size: Block size
        num_kv_heads: Number of KV heads
        scale: Attention scale
        
    Returns:
        Attention output tensor
    """
    # First, store the new keys and values in the cache
    reshape_and_cache(key, value, key_cache, value_cache, slot_mapping)
    
    # Then compute attention using the cache
    output = paged_attention(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        block_tables=block_tables,
        context_lens=context_lens,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        scale=scale,
    )
    
    return output


# Optional: Triton implementation placeholder
# For educational purposes, we provide a PyTorch implementation above.
# A production version would use Triton or CUDA for better performance.

try:
    import triton
    import triton.language as tl
    
    TRITON_AVAILABLE = True
    
    # Triton kernel would go here
    # For now, we'll just use the PyTorch implementation
    
except ImportError:
    TRITON_AVAILABLE = False


def get_paged_attention_kernel():
    """
    Get the best available PagedAttention kernel.
    
    Returns:
        The paged_attention function (PyTorch or Triton version)
    """
    # For now, always use PyTorch implementation
    # In the future, could dispatch to Triton or CUDA versions
    return paged_attention
