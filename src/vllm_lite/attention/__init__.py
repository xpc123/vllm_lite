"""
Attention 模块
==============

包含 PagedAttention 的核心实现:
- paged_attention: PagedAttention kernel (PyTorch/Triton)
- block_manager: 内存块管理器
- kv_cache: KV Cache 管理

核心概念:
---------
PagedAttention 将 KV Cache 分成固定大小的块 (blocks)，
类似操作系统的虚拟内存分页机制，实现:
1. 按需分配，避免预分配浪费
2. 非连续内存存储，消除碎片
3. 内存共享 (如共同前缀)

使用示例:
---------
    from vllm_lite.attention import paged_attention, BlockManager
    
    # 创建块管理器
    block_manager = BlockManager(
        block_size=16,
        num_gpu_blocks=1000,
    )
    
    # 使用 PagedAttention
    output = paged_attention(
        query, key_cache, value_cache,
        block_tables, context_lens, block_size,
    )
"""

from vllm_lite.attention.block_manager import (
    BlockManager,
    BlockAllocator,
    BlockTable,
    BlockSpaceManager,
)
from vllm_lite.attention.kv_cache import KVCache
from vllm_lite.attention.paged_attention import (
    paged_attention,
    paged_attention_batched,
    reshape_and_cache,
    paged_attention_with_kv_cache,
    compute_slot_mapping,
    get_paged_attention_impl,
    TRITON_AVAILABLE,
)

__all__ = [
    # Block 管理
    "BlockManager",
    "BlockAllocator",
    "BlockTable",
    "BlockSpaceManager",
    
    # KV Cache
    "KVCache",
    
    # PagedAttention
    "paged_attention",
    "paged_attention_batched",
    "reshape_and_cache",
    "paged_attention_with_kv_cache",
    "compute_slot_mapping",
    "get_paged_attention_impl",
    
    # 标志
    "TRITON_AVAILABLE",
]
