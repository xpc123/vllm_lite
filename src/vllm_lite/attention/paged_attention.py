"""
PagedAttention kernel implementation.

This module implements the core PagedAttention mechanism that enables
efficient KV cache management by storing keys and values in non-contiguous
memory blocks.

教学说明 (Educational Notes):
============================

PagedAttention 是 vLLM 的核心创新，解决了 LLM 推理中的内存管理问题。

核心思想:
1. 将 KV Cache 分成固定大小的块 (blocks)
2. 使用 Block Table 维护逻辑块到物理块的映射
3. 支持非连续内存存储，消除内存碎片

内存布局:
---------
传统方式 (连续内存):
    [Seq1: Token0..Token_max][Seq2: Token0..Token_max]...
    问题: 预分配最大长度，浪费严重

PagedAttention 方式 (分页内存):
    物理块池: [Block0][Block1][Block2][Block3]...
    Block Table:
        Seq1: [0, 2, 5]  # 使用物理块 0, 2, 5
        Seq2: [1, 3]     # 使用物理块 1, 3
    优势: 按需分配，无浪费

关键概念:
---------
1. block_size: 每个块存储的 token 数 (如 16)
2. block_table: 序列的逻辑块到物理块映射
3. slot_mapping: token 位置到物理存储位置的映射
4. context_lens: 每个序列的实际长度
"""

import torch
import torch.nn.functional as F
from typing import Optional, Tuple, List
import math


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
    
    这是 PagedAttention 的参考实现，用纯 PyTorch 编写。
    生产环境应使用 Triton 或 CUDA 优化版本。
    
    算法流程:
    1. 对每个序列，根据 block_table 收集历史 K, V
    2. 计算 attention scores: Q @ K^T / sqrt(d)
    3. 应用 softmax
    4. 计算加权和: softmax_scores @ V
    
    Args:
        query: Query tensor [num_seqs, num_heads, head_size]
        key_cache: Key cache [num_blocks, num_kv_heads, block_size, head_size]
        value_cache: Value cache [num_blocks, num_kv_heads, block_size, head_size]
        block_tables: Block table mapping [num_seqs, max_num_blocks_per_seq]
        context_lens: Context length for each sequence [num_seqs]
        block_size: Number of tokens per block
        num_kv_heads: Number of KV heads (for GQA/MQA). If None, uses num_heads
        scale: Attention scale factor. If None, uses 1/sqrt(head_size)
        
    Returns:
        Output tensor [num_seqs, num_heads, head_size]
    
    Example:
        >>> query = torch.randn(2, 8, 64)  # 2 seqs, 8 heads, 64 dim
        >>> key_cache = torch.randn(100, 8, 16, 64)  # 100 blocks
        >>> value_cache = torch.randn(100, 8, 16, 64)
        >>> block_tables = torch.tensor([[0, 1, 2], [3, 4, 5]])
        >>> context_lens = torch.tensor([40, 48])
        >>> output = paged_attention(query, key_cache, value_cache,
        ...                          block_tables, context_lens, 16)
    """
    num_seqs, num_heads, head_size = query.shape
    
    if num_kv_heads is None:
        num_kv_heads = num_heads
    
    if scale is None:
        scale = 1.0 / (head_size ** 0.5)
    
    # 处理 GQA: 计算每组共享的头数
    num_kv_groups = num_heads // num_kv_heads
    
    # Output tensor
    output = torch.zeros_like(query)
    
    # Process each sequence
    for seq_idx in range(num_seqs):
        seq_len = context_lens[seq_idx].item()
        
        if seq_len == 0:
            continue
        
        # 计算需要多少个块
        num_blocks = (seq_len + block_size - 1) // block_size
        block_indices = block_tables[seq_idx, :num_blocks]
        
        # 从 cache 中收集 K, V
        # key_cache shape: [num_blocks, num_kv_heads, block_size, head_size]
        seq_keys = key_cache[block_indices]  # [num_blocks, kv_heads, block_size, head_size]
        seq_values = value_cache[block_indices]
        
        # 重排形状: [num_kv_heads, num_blocks * block_size, head_size]
        seq_keys = seq_keys.permute(1, 0, 2, 3).reshape(
            num_kv_heads, num_blocks * block_size, head_size
        )
        seq_values = seq_values.permute(1, 0, 2, 3).reshape(
            num_kv_heads, num_blocks * block_size, head_size
        )
        
        # 截断到实际长度
        seq_keys = seq_keys[:, :seq_len, :]
        seq_values = seq_values[:, :seq_len, :]
        
        # 处理 GQA: 扩展 KV heads 以匹配 query heads
        if num_kv_groups > 1:
            seq_keys = seq_keys.repeat_interleave(num_kv_groups, dim=0)
            seq_values = seq_values.repeat_interleave(num_kv_groups, dim=0)
        
        # 计算 attention
        # query[seq_idx]: [num_heads, head_size]
        # seq_keys: [num_heads, seq_len, head_size]
        
        # Attention scores: [num_heads, seq_len]
        attn_scores = torch.matmul(
            query[seq_idx].unsqueeze(1),  # [num_heads, 1, head_size]
            seq_keys.transpose(1, 2)       # [num_heads, head_size, seq_len]
        ).squeeze(1) * scale
        
        # Softmax
        attn_weights = F.softmax(attn_scores, dim=-1)
        
        # Apply attention to values: [num_heads, head_size]
        attn_output = torch.matmul(
            attn_weights.unsqueeze(1),  # [num_heads, 1, seq_len]
            seq_values                   # [num_heads, seq_len, head_size]
        ).squeeze(1)
        
        output[seq_idx] = attn_output
    
    return output


def paged_attention_batched(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    block_size: int,
    num_kv_heads: Optional[int] = None,
    scale: Optional[float] = None,
    max_context_len: Optional[int] = None,
) -> torch.Tensor:
    """
    批量化的 PagedAttention 实现 (更高效但需要 padding)
    
    这个版本将多个序列一起处理，通过 padding 使批处理成为可能。
    适用于序列长度相近的情况。
    
    Args:
        query: [batch_size, num_heads, head_size]
        key_cache: [num_blocks, num_kv_heads, block_size, head_size]
        value_cache: [num_blocks, num_kv_heads, block_size, head_size]
        block_tables: [batch_size, max_blocks]
        context_lens: [batch_size]
        block_size: tokens per block
        num_kv_heads: for GQA
        scale: attention scale
        max_context_len: maximum context length (for optimization)
    
    Returns:
        output: [batch_size, num_heads, head_size]
    """
    batch_size, num_heads, head_size = query.shape
    num_kv_heads = num_kv_heads or num_heads
    scale = scale or (1.0 / math.sqrt(head_size))
    
    if max_context_len is None:
        max_context_len = context_lens.max().item()
    
    max_blocks = (max_context_len + block_size - 1) // block_size
    
    # 收集所有 keys 和 values
    # 使用 advanced indexing
    # 注意: 这里为简化使用 padding，实际 Triton 实现不需要
    
    # Pad block_tables
    block_tables_padded = block_tables[:, :max_blocks]
    
    # Gather keys and values
    # [batch, max_blocks, kv_heads, block_size, head_size]
    gathered_keys = key_cache[block_tables_padded.flatten()].view(
        batch_size, max_blocks, num_kv_heads, block_size, head_size
    )
    gathered_values = value_cache[block_tables_padded.flatten()].view(
        batch_size, max_blocks, num_kv_heads, block_size, head_size
    )
    
    # Reshape to [batch, kv_heads, max_blocks * block_size, head_size]
    gathered_keys = gathered_keys.permute(0, 2, 1, 3, 4).reshape(
        batch_size, num_kv_heads, max_blocks * block_size, head_size
    )
    gathered_values = gathered_values.permute(0, 2, 1, 3, 4).reshape(
        batch_size, num_kv_heads, max_blocks * block_size, head_size
    )
    
    # Handle GQA
    num_kv_groups = num_heads // num_kv_heads
    if num_kv_groups > 1:
        gathered_keys = gathered_keys.repeat_interleave(num_kv_groups, dim=1)
        gathered_values = gathered_values.repeat_interleave(num_kv_groups, dim=1)
    
    # Create attention mask
    positions = torch.arange(max_blocks * block_size, device=query.device)
    mask = positions.unsqueeze(0) >= context_lens.unsqueeze(1)  # [batch, max_len]
    mask = mask.unsqueeze(1)  # [batch, 1, max_len]
    
    # Compute attention scores
    # query: [batch, heads, head_size]
    # gathered_keys: [batch, heads, max_len, head_size]
    scores = torch.matmul(
        query.unsqueeze(2),           # [batch, heads, 1, head_size]
        gathered_keys.transpose(-2, -1)  # [batch, heads, head_size, max_len]
    ).squeeze(2) * scale  # [batch, heads, max_len]
    
    # Apply mask
    scores = scores.masked_fill(mask, float('-inf'))
    
    # Softmax
    attn_weights = F.softmax(scores, dim=-1)
    attn_weights = attn_weights.masked_fill(mask, 0.0)
    
    # Apply to values
    output = torch.matmul(
        attn_weights.unsqueeze(2),  # [batch, heads, 1, max_len]
        gathered_values              # [batch, heads, max_len, head_size]
    ).squeeze(2)  # [batch, heads, head_size]
    
    return output


def reshape_and_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """
    将新计算的 K, V 存入分页 cache。
    
    这个函数在每次前向传播后调用，将新的 K, V 存入正确位置。
    
    工作原理:
    1. slot_mapping 告诉每个 token 应该存在哪个 slot
    2. slot = block_id * block_size + block_offset
    3. 将 key/value 写入对应位置
    
    Args:
        key: [num_tokens, num_kv_heads, head_size]
        value: [num_tokens, num_kv_heads, head_size]
        key_cache: [num_blocks, num_kv_heads, block_size, head_size]
        value_cache: [num_blocks, num_kv_heads, block_size, head_size]
        slot_mapping: [num_tokens] - 每个 token 的目标 slot
    
    Example:
        slot_mapping = [8, 9, 10]  # 3 个 token 存入 slots 8, 9, 10
        假设 block_size = 4:
        - slot 8: block 2, offset 0
        - slot 9: block 2, offset 1
        - slot 10: block 2, offset 2
    """
    num_tokens = key.shape[0]
    block_size = key_cache.shape[2]
    
    for token_idx in range(num_tokens):
        slot_idx = slot_mapping[token_idx].item()
        
        if slot_idx < 0:
            continue  # 跳过无效 slot
        
        # 计算 block 和 offset
        block_idx = slot_idx // block_size
        block_offset = slot_idx % block_size
        
        # 写入 cache
        key_cache[block_idx, :, block_offset, :] = key[token_idx]
        value_cache[block_idx, :, block_offset, :] = value[token_idx]


def reshape_and_cache_vectorized(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """
    向量化版本的 reshape_and_cache (更高效)
    
    使用 scatter 操作代替循环。
    """
    num_tokens, num_kv_heads, head_size = key.shape
    block_size = key_cache.shape[2]
    
    # 过滤有效 slots
    valid_mask = slot_mapping >= 0
    valid_slots = slot_mapping[valid_mask]
    valid_keys = key[valid_mask]
    valid_values = value[valid_mask]
    
    if len(valid_slots) == 0:
        return
    
    # 计算 block 和 offset
    block_indices = valid_slots // block_size
    block_offsets = valid_slots % block_size
    
    # 使用 index_put_ 写入
    for i in range(len(valid_slots)):
        key_cache[block_indices[i], :, block_offsets[i], :] = valid_keys[i]
        value_cache[block_indices[i], :, block_offsets[i], :] = valid_values[i]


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
    PagedAttention with KV cache update (完整操作).
    
    这个函数组合了两个操作:
    1. 将新的 K, V 存入 cache (reshape_and_cache)
    2. 使用更新后的 cache 计算 attention (paged_attention)
    
    Args:
        query: [num_tokens, num_heads, head_size]
        key: [num_tokens, num_kv_heads, head_size]
        value: [num_tokens, num_kv_heads, head_size]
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
    # 1. 存储新的 K, V
    reshape_and_cache(key, value, key_cache, value_cache, slot_mapping)
    
    # 2. 计算 attention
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


# =============================================================================
# Triton Implementation (Educational Version)
# =============================================================================

try:
    import triton
    import triton.language as tl
    
    TRITON_AVAILABLE = True
    
    @triton.jit
    def _paged_attention_kernel_v1(
        # Outputs
        output_ptr,
        # Inputs
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        block_tables_ptr,
        context_lens_ptr,
        # Dimensions
        num_seqs,
        num_heads,
        num_kv_heads,
        head_size: tl.constexpr,
        block_size: tl.constexpr,
        max_num_blocks,
        # Strides
        stride_query_seq,
        stride_query_head,
        stride_kc_block,
        stride_kc_head,
        stride_kc_pos,
        stride_vc_block,
        stride_vc_head,
        stride_vc_pos,
        stride_bt_seq,
        stride_out_seq,
        stride_out_head,
        # Scale
        scale,
        # Block sizes for Triton
        BLOCK_HEAD_SIZE: tl.constexpr,
    ):
        """
        PagedAttention Triton Kernel (V1 - 基础版本)
        
        每个 program 处理一个 (sequence, head) 对。
        
        教学说明:
        ---------
        1. 使用 online softmax 避免存储所有 scores
        2. 逐块处理 KV cache
        3. 支持 GQA (grouped query attention)
        
        限制:
        - 简化版本，未完全优化
        - 不支持 FlashAttention 的分块 tiling
        """
        # 确定处理的 (seq, head)
        seq_idx = tl.program_id(axis=0)
        head_idx = tl.program_id(axis=1)
        
        # GQA: 计算对应的 KV head
        kv_head_idx = head_idx * num_kv_heads // num_heads
        
        # 加载 query
        # query: [num_seqs, num_heads, head_size]
        query_offset = seq_idx * stride_query_seq + head_idx * stride_query_head
        head_offsets = tl.arange(0, BLOCK_HEAD_SIZE)
        query_mask = head_offsets < head_size
        
        query = tl.load(
            query_ptr + query_offset + head_offsets,
            mask=query_mask,
            other=0.0,
        )
        
        # 获取序列长度
        context_len = tl.load(context_lens_ptr + seq_idx)
        
        # Online softmax 变量
        m_i = float('-inf')  # 当前最大值
        l_i = 0.0           # exp sum
        acc = tl.zeros([BLOCK_HEAD_SIZE], dtype=tl.float32)
        
        # 计算需要的块数
        num_blocks = (context_len + block_size - 1) // block_size
        
        # 遍历所有块
        for block_idx in range(max_num_blocks):
            if block_idx >= num_blocks:
                break
            
            # 获取物理块 ID
            physical_block = tl.load(
                block_tables_ptr + seq_idx * stride_bt_seq + block_idx
            )
            
            # 计算块内有效 token 数
            block_start = block_idx * block_size
            block_end = tl.minimum(block_start + block_size, context_len)
            
            # 遍历块内的每个 token
            for pos in range(block_size):
                if block_start + pos >= block_end:
                    break
                
                # 加载 key
                key_offset = (physical_block * stride_kc_block + 
                             kv_head_idx * stride_kc_head +
                             pos * stride_kc_pos)
                key = tl.load(
                    key_cache_ptr + key_offset + head_offsets,
                    mask=query_mask,
                    other=0.0,
                )
                
                # 计算 attention score
                score = tl.sum(query * key) * scale
                
                # Online softmax update
                m_new = tl.maximum(m_i, score)
                alpha = tl.exp(m_i - m_new)
                beta = tl.exp(score - m_new)
                l_i = l_i * alpha + beta
                
                # 加载 value
                value_offset = (physical_block * stride_vc_block +
                               kv_head_idx * stride_vc_head +
                               pos * stride_vc_pos)
                value = tl.load(
                    value_cache_ptr + value_offset + head_offsets,
                    mask=query_mask,
                    other=0.0,
                )
                
                # 更新累加器
                acc = acc * alpha + beta * value
                m_i = m_new
        
        # 归一化
        output = acc / l_i
        
        # 存储结果
        output_offset = seq_idx * stride_out_seq + head_idx * stride_out_head
        tl.store(
            output_ptr + output_offset + head_offsets,
            output.to(query_ptr.dtype.element_ty),
            mask=query_mask,
        )
    
    @triton.jit
    def _reshape_and_cache_kernel(
        # Inputs
        key_ptr,
        value_ptr,
        # Outputs (in-place update)
        key_cache_ptr,
        value_cache_ptr,
        # Mapping
        slot_mapping_ptr,
        # Dimensions
        num_tokens,
        num_kv_heads,
        head_size: tl.constexpr,
        block_size,
        # Strides
        stride_key_token,
        stride_key_head,
        stride_cache_block,
        stride_cache_head,
        stride_cache_pos,
        # Block size for Triton
        BLOCK_HEAD_SIZE: tl.constexpr,
    ):
        """
        Reshape and cache kernel - 将 K, V 写入分页 cache
        
        每个 program 处理一个 token 的一个 head。
        """
        token_idx = tl.program_id(axis=0)
        head_idx = tl.program_id(axis=1)
        
        # 获取目标 slot
        slot = tl.load(slot_mapping_ptr + token_idx)
        
        if slot < 0:
            return  # 无效 slot
        
        # 计算物理块和偏移
        block_id = slot // block_size
        block_offset = slot % block_size
        
        # 加载 key/value
        head_offsets = tl.arange(0, BLOCK_HEAD_SIZE)
        mask = head_offsets < head_size
        
        key_offset = token_idx * stride_key_token + head_idx * stride_key_head
        key = tl.load(key_ptr + key_offset + head_offsets, mask=mask)
        value = tl.load(value_ptr + key_offset + head_offsets, mask=mask)
        
        # 计算 cache 位置
        cache_offset = (block_id * stride_cache_block + 
                       head_idx * stride_cache_head +
                       block_offset * stride_cache_pos)
        
        # 写入
        tl.store(key_cache_ptr + cache_offset + head_offsets, key, mask=mask)
        tl.store(value_cache_ptr + cache_offset + head_offsets, value, mask=mask)
    
    def paged_attention_triton(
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
        PagedAttention using Triton kernel
        """
        num_seqs, num_heads, head_size = query.shape
        num_kv_heads = num_kv_heads or num_heads
        scale = scale or (1.0 / math.sqrt(head_size))
        
        output = torch.empty_like(query)
        
        # 选择合适的 BLOCK_HEAD_SIZE
        BLOCK_HEAD_SIZE = triton.next_power_of_2(head_size)
        
        grid = (num_seqs, num_heads)
        
        _paged_attention_kernel_v1[grid](
            # Outputs
            output,
            # Inputs
            query,
            key_cache,
            value_cache,
            block_tables,
            context_lens,
            # Dimensions
            num_seqs,
            num_heads,
            num_kv_heads,
            head_size,
            block_size,
            block_tables.shape[1],  # max_num_blocks
            # Strides
            query.stride(0),
            query.stride(1),
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
            value_cache.stride(0),
            value_cache.stride(1),
            value_cache.stride(2),
            block_tables.stride(0),
            output.stride(0),
            output.stride(1),
            # Scale
            scale,
            # Block sizes
            BLOCK_HEAD_SIZE=BLOCK_HEAD_SIZE,
        )
        
        return output
    
    def reshape_and_cache_triton(
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """
        Reshape and cache using Triton kernel
        """
        num_tokens, num_kv_heads, head_size = key.shape
        block_size = key_cache.shape[2]
        
        BLOCK_HEAD_SIZE = triton.next_power_of_2(head_size)
        
        grid = (num_tokens, num_kv_heads)
        
        _reshape_and_cache_kernel[grid](
            # Inputs
            key,
            value,
            # Outputs
            key_cache,
            value_cache,
            # Mapping
            slot_mapping,
            # Dimensions
            num_tokens,
            num_kv_heads,
            head_size,
            block_size,
            # Strides
            key.stride(0),
            key.stride(1),
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
            # Block size
            BLOCK_HEAD_SIZE=BLOCK_HEAD_SIZE,
        )

except ImportError:
    TRITON_AVAILABLE = False
    paged_attention_triton = None
    reshape_and_cache_triton = None


# =============================================================================
# Utility Functions
# =============================================================================

def compute_slot_mapping(
    block_table: torch.Tensor,
    context_len: int,
    block_size: int,
) -> torch.Tensor:
    """
    计算 slot mapping
    
    Args:
        block_table: [num_blocks] 物理块列表
        context_len: 序列长度
        block_size: 块大小
    
    Returns:
        slot_mapping: [context_len] 每个位置的 slot
    """
    slot_mapping = torch.empty(context_len, dtype=torch.long, device=block_table.device)
    
    for pos in range(context_len):
        block_idx = pos // block_size
        block_offset = pos % block_size
        physical_block = block_table[block_idx]
        slot_mapping[pos] = physical_block * block_size + block_offset
    
    return slot_mapping


def get_paged_attention_impl(use_triton: bool = True):
    """
    获取最佳的 PagedAttention 实现
    
    Args:
        use_triton: 是否使用 Triton (如果可用)
    
    Returns:
        (paged_attention_fn, reshape_and_cache_fn)
    """
    if use_triton and TRITON_AVAILABLE:
        return paged_attention_triton, reshape_and_cache_triton
    else:
        return paged_attention, reshape_and_cache


def get_paged_attention_kernel():
    """
    获取默认的 PagedAttention 实现 (保持向后兼容)
    """
    return paged_attention


# =============================================================================
# Testing and Verification
# =============================================================================

def verify_paged_attention():
    """
    验证 PagedAttention 实现的正确性
    """
    print("验证 PagedAttention 实现...")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 配置
    num_seqs = 2
    num_heads = 8
    num_kv_heads = 4  # GQA
    head_size = 64
    block_size = 4
    num_blocks = 20
    
    # 创建数据
    query = torch.randn(num_seqs, num_heads, head_size, device=device)
    key_cache = torch.randn(num_blocks, num_kv_heads, block_size, head_size, device=device)
    value_cache = torch.randn(num_blocks, num_kv_heads, block_size, head_size, device=device)
    
    block_tables = torch.tensor([
        [0, 1, 2, -1, -1],
        [3, 4, 5, 6, -1],
    ], device=device)
    
    context_lens = torch.tensor([10, 14], device=device)
    
    # PyTorch 实现
    output_pytorch = paged_attention(
        query, key_cache, value_cache,
        block_tables, context_lens, block_size,
        num_kv_heads=num_kv_heads,
    )
    
    print(f"  PyTorch output shape: {output_pytorch.shape}")
    print(f"  PyTorch output norm: {output_pytorch.norm().item():.4f}")
    
    # Triton 实现 (如果可用)
    if TRITON_AVAILABLE and device == 'cuda':
        output_triton = paged_attention_triton(
            query, key_cache, value_cache,
            block_tables, context_lens, block_size,
            num_kv_heads=num_kv_heads,
        )
        
        diff = (output_pytorch - output_triton).abs().max().item()
        print(f"  Triton output shape: {output_triton.shape}")
        print(f"  Max difference: {diff:.6f}")
        
        if diff < 1e-3:
            print("  ✓ Triton 实现与 PyTorch 一致!")
        else:
            print("  ⚠ 存在数值差异 (可能是精度问题)")
    else:
        print("  (Triton 不可用或非 CUDA 设备)")
    
    print("验证完成!")


if __name__ == "__main__":
    verify_paged_attention()
