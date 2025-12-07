"""
教程 6: Triton 实现 PagedAttention
=================================

本教程涵盖:
1. PagedAttention 的核心思想回顾
2. Triton 实现 PagedAttention
3. KV Cache 读写操作
4. 完整的 Attention Kernel
5. 性能优化技巧

这是 vLLM 的核心算法!
"""

import torch
import math

# 尝试导入 Triton
try:
    import triton
    import triton.language as tl
    TRITON_AVAILABLE = True
except ImportError:
    TRITON_AVAILABLE = False
    print("⚠️ Triton 未安装，将展示概念和伪代码")


def section_1_paged_attention_review():
    """第一节: PagedAttention 核心思想回顾"""
    print("=" * 60)
    print("第一节: PagedAttention 核心思想回顾")
    print("=" * 60)
    
    print("""
    问题: 传统 KV Cache 的内存浪费
    ────────────────────────────
    
    传统方法: 为每个序列预分配最大长度的内存
    
    Seq 1 (实际100): [████████________________________________________]
    Seq 2 (实际50):  [████____________________________________________]
    Seq 3 (实际300): [████████████████████████________________________]
                     ↑ 已使用            ↑ 浪费的空间
    
    问题:
    1. 内存浪费严重 (可能超过 90%)
    2. 无法动态调整
    3. 不同序列间无法共享
    
    
    PagedAttention 解决方案
    ─────────────────────
    
    借鉴操作系统虚拟内存的分页机制:
    
    ┌─────────────────────────────────────────────────────────┐
    │           逻辑视图 (每个序列看到的)                      │
    │  Seq 1: [Block0][Block1][Block2]                        │
    │  Seq 2: [Block0][Block1]                                │
    │  Seq 3: [Block0][Block1][Block2][Block3]                │
    └─────────────────────────────────────────────────────────┘
                          ↓ Block Table (映射表)
    ┌─────────────────────────────────────────────────────────┐
    │           物理视图 (GPU 显存中的实际布局)                │
    │  [Phy0][Phy1][Phy2][Phy3][Phy4][Phy5][Phy6][Phy7]...    │
    │    ↑     ↑     ↑     ↑     ↑     ↑     ↑     ↑         │
    │   S1B0  S3B1  S1B1  S2B0  S3B0  S1B2  S2B1  S3B2        │
    └─────────────────────────────────────────────────────────┘
    
    Block Table 示例:
    Seq 1: [0, 2, 5]      # 逻辑块 0,1,2 -> 物理块 0,2,5
    Seq 2: [3, 6]         # 逻辑块 0,1 -> 物理块 3,6
    Seq 3: [4, 1, 7, ...]  # 逻辑块 0,1,2,... -> 物理块 4,1,7,...
    
    优势:
    1. 按需分配，无浪费
    2. 块可以不连续存储
    3. 支持共享 (如共同前缀)
    """)


def section_2_paged_attention_triton():
    """第二节: Triton 实现 PagedAttention"""
    print("\n" + "=" * 60)
    print("第二节: Triton 实现 PagedAttention Kernel")
    print("=" * 60)
    
    if not TRITON_AVAILABLE:
        print("\n⚠️ Triton 未安装，显示代码结构")
    
    print("""
    PagedAttention Kernel 的核心任务:
    
    输入:
    - query: [num_seqs, num_heads, head_dim] - 当前位置的查询
    - key_cache: [num_blocks, num_kv_heads, block_size, head_dim] - 分页的 key cache
    - value_cache: [num_blocks, num_kv_heads, block_size, head_dim] - 分页的 value cache
    - block_tables: [num_seqs, max_blocks] - 每个序列的物理块映射
    - context_lens: [num_seqs] - 每个序列的上下文长度
    
    输出:
    - output: [num_seqs, num_heads, head_dim] - 注意力输出
    
    算法:
    1. 对于每个 sequence 和每个 head:
       a. 根据 block_table 读取所有历史的 K
       b. 计算 attention scores: Q @ K^T / sqrt(d)
       c. 应用 softmax
       d. 根据 block_table 读取所有历史的 V
       e. 计算加权和: softmax_scores @ V
    """)


# 如果 Triton 可用，定义实际的 kernel
if TRITON_AVAILABLE:
    @triton.jit
    def _paged_attention_kernel(
        # 输出
        output_ptr,
        # 输入
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        block_tables_ptr,
        context_lens_ptr,
        # 维度信息
        num_seqs,
        num_heads,
        num_kv_heads,
        head_dim,
        block_size,
        max_context_len,
        max_num_blocks,
        # Strides
        stride_query_seq, stride_query_head, stride_query_dim,
        stride_kc_block, stride_kc_head, stride_kc_token, stride_kc_dim,
        stride_vc_block, stride_vc_head, stride_vc_token, stride_vc_dim,
        stride_bt_seq, stride_bt_block,
        stride_out_seq, stride_out_head, stride_out_dim,
        # Scale
        scale,
        # Block sizes
        BLOCK_HEAD_DIM: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """
        PagedAttention Triton Kernel
        
        每个 program 处理一个 (sequence, head) 对
        """
        # ========== Step 1: 确定当前 program 处理的 (seq, head) ==========
        seq_idx = tl.program_id(axis=0)
        head_idx = tl.program_id(axis=1)
        
        # 计算对应的 KV head (用于 GQA)
        num_kv_groups = num_heads // num_kv_heads
        kv_head_idx = head_idx // num_kv_groups
        
        # ========== Step 2: 加载 query ==========
        # query: [num_seqs, num_heads, head_dim]
        query_offset = seq_idx * stride_query_seq + head_idx * stride_query_head
        dim_offsets = tl.arange(0, BLOCK_HEAD_DIM)
        
        # 加载整个 query 向量
        query = tl.load(
            query_ptr + query_offset + dim_offsets * stride_query_dim,
            mask=dim_offsets < head_dim,
            other=0.0
        )
        
        # ========== Step 3: 获取上下文长度和块表 ==========
        context_len = tl.load(context_lens_ptr + seq_idx)
        
        # ========== Step 4: 遍历所有块，计算 attention ==========
        # 初始化累加器
        acc = tl.zeros([BLOCK_HEAD_DIM], dtype=tl.float32)
        max_score = float('-inf')
        sum_exp = 0.0
        
        num_blocks = (context_len + block_size - 1) // block_size
        
        # 遍历每个块
        for block_idx in range(max_num_blocks):
            # 检查是否超出有效块数
            if block_idx >= num_blocks:
                break
            
            # 加载物理块 ID
            physical_block_id = tl.load(
                block_tables_ptr + seq_idx * stride_bt_seq + block_idx * stride_bt_block
            )
            
            # 计算块内的有效 token 数
            block_start = block_idx * block_size
            block_end = tl.minimum(block_start + block_size, context_len)
            num_valid_tokens = block_end - block_start
            
            # 遍历块内的 token (简化版，实际会并行处理)
            for token_offset in range(BLOCK_SIZE):
                if token_offset >= num_valid_tokens:
                    break
                
                # ===== 加载 key =====
                key_offset = (
                    physical_block_id * stride_kc_block +
                    kv_head_idx * stride_kc_head +
                    token_offset * stride_kc_token
                )
                key = tl.load(
                    key_cache_ptr + key_offset + dim_offsets * stride_kc_dim,
                    mask=dim_offsets < head_dim,
                    other=0.0
                )
                
                # ===== 计算 attention score =====
                # score = query @ key * scale
                score = tl.sum(query * key) * scale
                
                # ===== Online Softmax (Flash Attention 技巧) =====
                new_max = tl.maximum(max_score, score)
                
                # 更新之前的累加器
                exp_old = tl.exp(max_score - new_max)
                exp_new = tl.exp(score - new_max)
                
                acc = acc * (sum_exp * exp_old)
                sum_exp = sum_exp * exp_old + exp_new
                
                # ===== 加载 value 并累加 =====
                value_offset = (
                    physical_block_id * stride_vc_block +
                    kv_head_idx * stride_vc_head +
                    token_offset * stride_vc_token
                )
                value = tl.load(
                    value_cache_ptr + value_offset + dim_offsets * stride_vc_dim,
                    mask=dim_offsets < head_dim,
                    other=0.0
                )
                
                acc = acc + exp_new * value
                max_score = new_max
        
        # ========== Step 5: 归一化并存储结果 ==========
        output = acc / sum_exp
        
        output_offset = seq_idx * stride_out_seq + head_idx * stride_out_head
        tl.store(
            output_ptr + output_offset + dim_offsets * stride_out_dim,
            output,
            mask=dim_offsets < head_dim
        )


def section_3_kv_cache_operations():
    """第三节: KV Cache 读写操作"""
    print("\n" + "=" * 60)
    print("第三节: KV Cache 读写操作")
    print("=" * 60)
    
    print("""
    在 PagedAttention 中，我们需要两种 KV Cache 操作:
    
    1. 写入 (Prefill 和 Decode 阶段):
       - 计算新的 K, V
       - 根据 slot_mapping 写入对应位置
    
    2. 读取 (Attention 计算):
       - 根据 block_table 读取历史 K, V
       - 用于计算 attention
    """)
    
    if TRITON_AVAILABLE:
        @triton.jit
        def _reshape_and_cache_kernel(
            # 新计算的 key, value
            key_ptr,
            value_ptr,
            # KV cache
            key_cache_ptr,
            value_cache_ptr,
            # Slot mapping: 告诉每个 token 写入哪个 slot
            slot_mapping_ptr,
            # 维度
            num_tokens,
            num_kv_heads,
            head_dim,
            block_size,
            # Strides
            stride_key_token, stride_key_head, stride_key_dim,
            stride_cache_block, stride_cache_head, stride_cache_token, stride_cache_dim,
            # Block size
            BLOCK_DIM: tl.constexpr,
        ):
            """
            将新计算的 K, V 写入分页的 cache
            
            每个 program 处理一个 token 的一个 head
            """
            token_idx = tl.program_id(axis=0)
            head_idx = tl.program_id(axis=1)
            
            # 获取目标 slot
            slot = tl.load(slot_mapping_ptr + token_idx)
            
            # 如果 slot 无效 (< 0)，跳过
            if slot < 0:
                return
            
            # 计算物理块 ID 和块内偏移
            block_id = slot // block_size
            block_offset = slot % block_size
            
            # 加载 key 和 value
            dim_offsets = tl.arange(0, BLOCK_DIM)
            
            key_offset = token_idx * stride_key_token + head_idx * stride_key_head
            key = tl.load(
                key_ptr + key_offset + dim_offsets * stride_key_dim,
                mask=dim_offsets < head_dim
            )
            
            value_offset = token_idx * stride_key_token + head_idx * stride_key_head
            value = tl.load(
                value_ptr + value_offset + dim_offsets * stride_key_dim,
                mask=dim_offsets < head_dim
            )
            
            # 计算 cache 中的目标位置
            cache_offset = (
                block_id * stride_cache_block +
                head_idx * stride_cache_head +
                block_offset * stride_cache_token
            )
            
            # 写入 cache
            tl.store(
                key_cache_ptr + cache_offset + dim_offsets * stride_cache_dim,
                key,
                mask=dim_offsets < head_dim
            )
            tl.store(
                value_cache_ptr + cache_offset + dim_offsets * stride_cache_dim,
                value,
                mask=dim_offsets < head_dim
            )
        
        print("\n✓ 已定义 reshape_and_cache kernel")
    
    print("""
    Slot Mapping 示例:
    ─────────────────
    
    假设 block_size = 4，我们有一个序列已经生成了 10 个 token:
    
    Block Table: [2, 5, 0]  (使用物理块 2, 5, 0)
    
    Token 位置  ->  Slot (物理位置)
    ──────────────────────────────
    Token 0   ->  2 * 4 + 0 = 8   (物理块 2, 偏移 0)
    Token 1   ->  2 * 4 + 1 = 9   (物理块 2, 偏移 1)
    Token 2   ->  2 * 4 + 2 = 10  (物理块 2, 偏移 2)
    Token 3   ->  2 * 4 + 3 = 11  (物理块 2, 偏移 3)
    Token 4   ->  5 * 4 + 0 = 20  (物理块 5, 偏移 0)
    Token 5   ->  5 * 4 + 1 = 21  (物理块 5, 偏移 1)
    Token 6   ->  5 * 4 + 2 = 22  (物理块 5, 偏移 2)
    Token 7   ->  5 * 4 + 3 = 23  (物理块 5, 偏移 3)
    Token 8   ->  0 * 4 + 0 = 0   (物理块 0, 偏移 0)
    Token 9   ->  0 * 4 + 1 = 1   (物理块 0, 偏移 1)
    """)


def section_4_complete_example():
    """第四节: 完整示例"""
    print("\n" + "=" * 60)
    print("第四节: 完整的 PagedAttention 使用示例")
    print("=" * 60)
    
    # 使用 PyTorch 实现一个完整的示例
    def paged_attention_pytorch(
        query: torch.Tensor,      # [num_seqs, num_heads, head_dim]
        key_cache: torch.Tensor,  # [num_blocks, num_kv_heads, block_size, head_dim]
        value_cache: torch.Tensor,
        block_tables: torch.Tensor,  # [num_seqs, max_blocks]
        context_lens: torch.Tensor,  # [num_seqs]
        block_size: int,
        scale: float = None,
    ) -> torch.Tensor:
        """
        PagedAttention 的 PyTorch 参考实现
        """
        num_seqs, num_heads, head_dim = query.shape
        num_kv_heads = key_cache.shape[1]
        num_kv_groups = num_heads // num_kv_heads
        
        if scale is None:
            scale = 1.0 / math.sqrt(head_dim)
        
        output = torch.zeros_like(query)
        
        for seq_idx in range(num_seqs):
            ctx_len = context_lens[seq_idx].item()
            
            if ctx_len == 0:
                continue
            
            # 获取该序列的 block table
            num_blocks = (ctx_len + block_size - 1) // block_size
            seq_block_table = block_tables[seq_idx, :num_blocks]
            
            # 收集所有的 keys 和 values
            # 从分页的 cache 中 gather
            keys_list = []
            values_list = []
            
            for block_idx, physical_block in enumerate(seq_block_table):
                block_start = block_idx * block_size
                block_end = min(block_start + block_size, ctx_len)
                num_tokens = block_end - block_start
                
                # 从 cache 中读取
                k = key_cache[physical_block, :, :num_tokens, :]  # [kv_heads, tokens, dim]
                v = value_cache[physical_block, :, :num_tokens, :]
                
                keys_list.append(k)
                values_list.append(v)
            
            # 拼接成完整的 K, V
            keys = torch.cat(keys_list, dim=1)    # [kv_heads, ctx_len, dim]
            values = torch.cat(values_list, dim=1)
            
            # 处理 GQA: 扩展 KV heads
            if num_kv_groups > 1:
                keys = keys.repeat_interleave(num_kv_groups, dim=0)
                values = values.repeat_interleave(num_kv_groups, dim=0)
            
            # 计算 attention
            # query: [num_heads, head_dim] for this seq
            q = query[seq_idx]  # [num_heads, head_dim]
            
            # scores: [num_heads, ctx_len]
            scores = torch.matmul(q, keys.transpose(-2, -1)) * scale
            
            # softmax
            attn_weights = torch.softmax(scores, dim=-1)
            
            # output: [num_heads, head_dim]
            out = torch.matmul(attn_weights, values)
            
            output[seq_idx] = out
        
        return output
    
    # 测试
    print("\n运行 PagedAttention PyTorch 参考实现测试:")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 配置
    num_seqs = 2
    num_heads = 8
    num_kv_heads = 2  # GQA: 4 个 query heads 共享 1 个 kv head
    head_dim = 64
    block_size = 4
    num_blocks = 10
    
    # 创建测试数据
    query = torch.randn(num_seqs, num_heads, head_dim, device=device)
    key_cache = torch.randn(num_blocks, num_kv_heads, block_size, head_dim, device=device)
    value_cache = torch.randn(num_blocks, num_kv_heads, block_size, head_dim, device=device)
    
    # Block tables: 每个序列使用的物理块
    block_tables = torch.tensor([
        [0, 3, 5, -1, -1],  # 序列 0 使用块 0, 3, 5
        [1, 2, 4, 6, 7],    # 序列 1 使用块 1, 2, 4, 6, 7
    ], device=device)
    
    # 上下文长度
    context_lens = torch.tensor([10, 18], device=device)  # 序列 0: 10 tokens, 序列 1: 18 tokens
    
    # 运行
    output = paged_attention_pytorch(
        query, key_cache, value_cache,
        block_tables, context_lens, block_size
    )
    
    print(f"配置:")
    print(f"  - num_seqs: {num_seqs}")
    print(f"  - num_heads: {num_heads}")
    print(f"  - num_kv_heads: {num_kv_heads} (GQA ratio: {num_heads // num_kv_heads})")
    print(f"  - head_dim: {head_dim}")
    print(f"  - block_size: {block_size}")
    print(f"\n输入:")
    print(f"  - query shape: {query.shape}")
    print(f"  - key_cache shape: {key_cache.shape}")
    print(f"  - block_tables: {block_tables.tolist()}")
    print(f"  - context_lens: {context_lens.tolist()}")
    print(f"\n输出:")
    print(f"  - output shape: {output.shape}")
    print("✓ PagedAttention 计算完成!")


def section_5_optimizations():
    """第五节: 性能优化技巧"""
    print("\n" + "=" * 60)
    print("第五节: PagedAttention 性能优化技巧")
    print("=" * 60)
    
    print("""
    1. Online Softmax (Flash Attention 技巧)
    ─────────────────────────────────────────
    
    传统: 先计算所有 scores，再做全局 softmax
    - 需要存储所有 scores，内存占用 O(seq_len)
    
    Online: 边计算边更新 softmax
    - 只需要维护 max_score 和 sum_exp
    - 内存占用 O(1)
    
    ```python
    # Online softmax 核心
    for score in scores:
        new_max = max(max_score, score)
        sum_exp = sum_exp * exp(max_score - new_max) + exp(score - new_max)
        acc = acc * exp(max_score - new_max) + exp(score - new_max) * value
        max_score = new_max
    
    output = acc / sum_exp
    ```
    
    2. 内存访问优化
    ─────────────────
    
    - 合并读取: 一次读取整个块的 K/V
    - 使用共享内存: 缓存频繁访问的数据
    - 对齐访问: 确保内存访问对齐到 128 字节
    
    3. 并行策略
    ─────────────
    
    - 序列并行: 不同序列完全并行
    - 头并行: 不同 head 完全并行
    - 块并行: 对于长序列，可以并行处理不同块
    
    4. 数值精度
    ──────────
    
    - 使用 FP16 计算和存储
    - 累加器使用 FP32 避免精度丢失
    - 关键操作 (如 softmax) 使用 FP32
    
    5. Block Size 选择
    ─────────────────
    
    - 太小: 元数据开销大，更多的间接寻址
    - 太大: 内存碎片增加，共享困难
    - 推荐: 16 或 32
    """)
    
    # 性能对比表
    print("""
    ┌──────────────────────────────────────────────────────────┐
    │           PagedAttention vs 传统 Attention 对比          │
    ├────────────────────┬──────────────┬───────────────────────┤
    │        指标        │   传统方案   │    PagedAttention     │
    ├────────────────────┼──────────────┼───────────────────────┤
    │ 内存利用率         │  < 10%      │   > 95%               │
    │ 最大 batch size    │    小       │    大 (3-5x)          │
    │ 吞吐量             │    低       │    高 (2-4x)          │
    │ 首 token 延迟      │    类似     │    类似               │
    │ 实现复杂度         │    低       │    中等               │
    └────────────────────┴──────────────┴───────────────────────┘
    """)


def main():
    """运行所有教程章节"""
    print("🚀 Triton 实现 PagedAttention 教程")
    print("=" * 60)
    print(f"Triton 可用: {TRITON_AVAILABLE}")
    print("=" * 60)
    
    section_1_paged_attention_review()
    section_2_paged_attention_triton()
    section_3_kv_cache_operations()
    section_4_complete_example()
    section_5_optimizations()
    
    print("\n" + "=" * 60)
    print("✅ 教程完成!")
    print("=" * 60)
    print("""
    📚 关键收获:
    
    1. PagedAttention 将 KV Cache 分页管理
    2. Block Table 映射逻辑块到物理块
    3. Slot Mapping 指定每个 token 的存储位置
    4. Online Softmax 减少内存占用
    5. 内存利用率从 <10% 提升到 >95%
    
    📚 下一步学习:
    - 07_kv_cache.py: KV Cache 原理与实现
    - 08_paged_attention.py: PagedAttention 详解
    """)


if __name__ == "__main__":
    main()
