"""
教程 7: KV Cache 原理与实现
===========================

本教程涵盖:
1. 为什么需要 KV Cache
2. KV Cache 的工作原理
3. 内存占用分析
4. KV Cache 的实现
5. 优化技术 (GQA/MQA)

这是理解大模型推理加速的基础!
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple
import time


def section_1_why_kv_cache():
    """第一节: 为什么需要 KV Cache"""
    print("=" * 60)
    print("第一节: 为什么需要 KV Cache")
    print("=" * 60)
    
    print("""
    Transformer 自回归生成的问题
    ──────────────────────────
    
    自回归生成: 每次生成一个 token，新 token 依赖所有之前的 token
    
    生成 "The cat sat on the mat" 的过程:
    
    Step 1: [The]           -> 计算 attention，预测下一个 token
    Step 2: [The cat]       -> 重新计算所有 attention
    Step 3: [The cat sat]   -> 再次重新计算...
    Step 4: [The cat sat on] -> ...
    
    问题: 
    - 每一步都重新计算之前所有 token 的 K 和 V
    - 计算量随序列长度二次增长: O(n²)
    - 大量重复计算!
    
    
    KV Cache 的解决方案
    ─────────────────
    
    核心思想: 缓存已计算的 Key 和 Value，避免重复计算
    
    Step 1: [The]           -> 计算 K1, V1，存入 cache
    Step 2: [cat]           -> 计算 K2, V2，从 cache 读 K1,V1
    Step 3: [sat]           -> 计算 K3, V3，从 cache 读 K1,V1,K2,V2
    ...
    
    只需要:
    1. 新 token 的 Q, K, V 计算: O(1)
    2. Attention 计算: O(n)（与历史交互）
    
    ┌──────────────────────────────────────────────────────────┐
    │                     推理过程图解                          │
    ├──────────────────────────────────────────────────────────┤
    │                                                          │
    │   Prefill (处理 prompt):                                 │
    │   "The cat" -> [Q1,Q2], [K1,K2], [V1,V2]                │
    │                         ↓                                │
    │                    存入 KV Cache                         │
    │                                                          │
    │   Decode (生成新 token):                                 │
    │   Step 1: 新 token "sat"                                 │
    │           Q3 = Linear(sat)                              │
    │           K3, V3 = Linear(sat) -> 追加到 cache          │
    │           Attention(Q3, [K1,K2,K3], [V1,V2,V3])         │
    │                                                          │
    │   Step 2: 新 token "on"                                  │
    │           Q4 = Linear(on)                               │
    │           K4, V4 = Linear(on) -> 追加到 cache           │
    │           Attention(Q4, [K1..K4], [V1..V4])             │
    │                                                          │
    └──────────────────────────────────────────────────────────┘
    """)


def section_2_kv_cache_mechanics():
    """第二节: KV Cache 的工作原理"""
    print("\n" + "=" * 60)
    print("第二节: KV Cache 的工作原理")
    print("=" * 60)
    
    print("""
    Attention 计算回顾
    ─────────────────
    
    标准的 Multi-Head Attention:
    
    Attention(Q, K, V) = softmax(Q @ K^T / √d) @ V
    
    其中:
    - Q: Query [batch, seq_len, num_heads, head_dim]
    - K: Key   [batch, seq_len, num_heads, head_dim]
    - V: Value [batch, seq_len, num_heads, head_dim]
    
    
    KV Cache 结构
    ────────────
    
    每一层维护两个 cache tensor:
    - key_cache:   [batch, num_kv_heads, max_seq_len, head_dim]
    - value_cache: [batch, num_kv_heads, max_seq_len, head_dim]
    
    或者 (vLLM 风格):
    - key_cache:   [num_blocks, num_kv_heads, block_size, head_dim]
    - value_cache: [num_blocks, num_kv_heads, block_size, head_dim]
    """)
    
    # 演示 KV Cache 的工作过程
    print("\n演示 KV Cache 工作过程:")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 配置
    batch_size = 1
    num_heads = 4
    head_dim = 32
    max_seq_len = 128
    
    # 简化的 Attention 层
    class CachedAttention(nn.Module):
        def __init__(self, num_heads, head_dim):
            super().__init__()
            self.num_heads = num_heads
            self.head_dim = head_dim
            self.hidden_size = num_heads * head_dim
            
            # 投影层
            self.q_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
            self.k_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
            self.v_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
            self.o_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
            
            self.scale = 1.0 / math.sqrt(head_dim)
        
        def forward(
            self,
            hidden_states: torch.Tensor,  # [batch, seq_len, hidden]
            position: int = 0,            # 当前位置 (用于 cache)
            key_cache: Optional[torch.Tensor] = None,
            value_cache: Optional[torch.Tensor] = None,
            use_cache: bool = True,
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
            """
            带 KV Cache 的 Attention
            
            Args:
                hidden_states: 输入 [batch, seq_len, hidden]
                position: 序列中的起始位置
                key_cache: Key cache [batch, num_heads, cache_len, head_dim]
                value_cache: Value cache
                use_cache: 是否使用/更新 cache
            
            Returns:
                output: Attention 输出
                new_key_cache: 更新后的 key cache
                new_value_cache: 更新后的 value cache
            """
            batch_size, seq_len, _ = hidden_states.shape
            
            # 计算 Q, K, V
            q = self.q_proj(hidden_states)
            k = self.k_proj(hidden_states)
            v = self.v_proj(hidden_states)
            
            # Reshape: [batch, seq, num_heads, head_dim] -> [batch, num_heads, seq, head_dim]
            q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            
            # 处理 KV Cache
            if use_cache:
                if key_cache is not None and value_cache is not None:
                    # 拼接历史 K, V
                    k = torch.cat([key_cache, k], dim=2)
                    v = torch.cat([value_cache, v], dim=2)
                
                # 更新 cache
                new_key_cache = k
                new_value_cache = v
            else:
                new_key_cache = None
                new_value_cache = None
            
            # 计算 Attention
            # scores: [batch, heads, q_len, kv_len]
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            
            # Causal mask (只看之前的 token)
            kv_len = k.shape[2]
            q_len = q.shape[2]
            
            # 创建 causal mask
            mask = torch.ones(q_len, kv_len, dtype=torch.bool, device=hidden_states.device)
            mask = torch.triu(mask, diagonal=kv_len - q_len + 1)
            scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float('-inf'))
            
            attn_weights = F.softmax(scores, dim=-1)
            
            # 应用 attention
            output = torch.matmul(attn_weights, v)
            
            # Reshape 回去
            output = output.transpose(1, 2).reshape(batch_size, seq_len, self.num_heads * self.head_dim)
            output = self.o_proj(output)
            
            return output, new_key_cache, new_value_cache
    
    # 创建模型
    attn = CachedAttention(num_heads, head_dim).to(device)
    attn.eval()
    
    print(f"\n配置: {num_heads} heads, {head_dim} head_dim")
    
    # 模拟推理过程
    with torch.no_grad():
        # === Prefill 阶段 ===
        print("\n--- Prefill 阶段 ---")
        prompt_len = 5
        prompt = torch.randn(batch_size, prompt_len, num_heads * head_dim, device=device)
        
        output1, key_cache, value_cache = attn(prompt, position=0, use_cache=True)
        print(f"Prompt length: {prompt_len}")
        print(f"Output shape: {output1.shape}")
        print(f"Key cache shape: {key_cache.shape}")
        print(f"Value cache shape: {value_cache.shape}")
        
        # === Decode 阶段 ===
        print("\n--- Decode 阶段 ---")
        for step in range(3):
            # 新生成的 token
            new_token = torch.randn(batch_size, 1, num_heads * head_dim, device=device)
            
            # 使用 cache 计算
            output, key_cache, value_cache = attn(
                new_token,
                position=prompt_len + step,
                key_cache=key_cache,
                value_cache=value_cache,
                use_cache=True,
            )
            
            print(f"Step {step + 1}: new token -> cache size = {key_cache.shape[2]}")
    
    print("\n✓ KV Cache 演示完成!")


def section_3_memory_analysis():
    """第三节: KV Cache 内存占用分析"""
    print("\n" + "=" * 60)
    print("第三节: KV Cache 内存占用分析")
    print("=" * 60)
    
    print("""
    KV Cache 内存占用公式
    ───────────────────
    
    对于一个序列，KV Cache 占用:
    
    Memory = 2 × num_layers × num_kv_heads × seq_len × head_dim × bytes_per_element
             ↑               ↑                ↑         ↑         ↑
             K和V           层数             KV头数    序列长度   每个元素字节
    
    举例 (Llama-2 7B, FP16):
    - num_layers = 32
    - num_kv_heads = 32
    - head_dim = 128
    - seq_len = 2048
    - bytes = 2 (FP16)
    
    Memory = 2 × 32 × 32 × 2048 × 128 × 2 = 1,073,741,824 bytes ≈ 1 GB
    
    每个序列 1GB! 这就是为什么需要 PagedAttention!
    """)
    
    def calculate_kv_cache_memory(
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        seq_len: int,
        batch_size: int = 1,
        dtype: str = "float16",
    ) -> dict:
        """计算 KV Cache 内存占用"""
        bytes_per_element = {"float16": 2, "bfloat16": 2, "float32": 4}[dtype]
        
        # 每层每序列
        per_layer_per_seq = 2 * num_kv_heads * seq_len * head_dim * bytes_per_element
        
        # 总内存
        total_bytes = per_layer_per_seq * num_layers * batch_size
        
        return {
            "per_layer_per_seq_MB": per_layer_per_seq / 1024 / 1024,
            "total_per_seq_MB": per_layer_per_seq * num_layers / 1024 / 1024,
            "total_MB": total_bytes / 1024 / 1024,
            "total_GB": total_bytes / 1024 / 1024 / 1024,
        }
    
    # 计算不同模型的 KV Cache 大小
    models = [
        ("GPT-2 (124M)", 12, 12, 64, 1024),
        ("Llama-2 7B", 32, 32, 128, 4096),
        ("Llama-2 13B", 40, 40, 128, 4096),
        ("Llama-2 70B", 80, 8, 128, 4096),   # 使用 GQA
        ("Llama-3 8B", 32, 8, 128, 8192),    # 使用 GQA
    ]
    
    print("\n不同模型的 KV Cache 内存占用 (单序列, FP16):")
    print("-" * 70)
    print(f"{'模型':<20} {'层数':<8} {'KV头':<8} {'SeqLen':<10} {'内存 (GB)':<12}")
    print("-" * 70)
    
    for name, layers, kv_heads, head_dim, seq_len in models:
        mem = calculate_kv_cache_memory(layers, kv_heads, head_dim, seq_len)
        print(f"{name:<20} {layers:<8} {kv_heads:<8} {seq_len:<10} {mem['total_GB']:.2f}")
    
    print("-" * 70)
    
    print("""
    
    关键观察:
    ────────
    1. KV Cache 内存与序列长度线性增长
    2. 大模型 + 长序列 = 巨大内存占用
    3. GQA/MQA 大幅减少 KV Cache 大小
    4. 这就是为什么需要 PagedAttention 来高效管理!
    """)


def section_4_kv_cache_implementation():
    """第四节: KV Cache 的实现"""
    print("\n" + "=" * 60)
    print("第四节: KV Cache 的实现")
    print("=" * 60)
    
    print("""
    两种 KV Cache 实现方式
    ────────────────────
    
    1. 连续内存 (传统方式)
       - 预分配 [batch, heads, max_seq_len, head_dim]
       - 简单直接
       - 内存浪费严重
    
    2. 分页内存 (PagedAttention)
       - 分块存储 [num_blocks, heads, block_size, head_dim]
       - 按需分配
       - 内存利用率高
    """)
    
    # 实现简单的 KV Cache Manager
    class SimpleKVCache:
        """简单的连续 KV Cache 管理器"""
        
        def __init__(
            self,
            num_layers: int,
            num_heads: int,
            head_dim: int,
            max_batch_size: int,
            max_seq_len: int,
            device: str = 'cpu',
            dtype: torch.dtype = torch.float16,
        ):
            self.num_layers = num_layers
            self.num_heads = num_heads
            self.head_dim = head_dim
            self.max_batch_size = max_batch_size
            self.max_seq_len = max_seq_len
            self.device = device
            self.dtype = dtype
            
            # 预分配缓存
            # 每层两个缓存: key 和 value
            self.key_caches = []
            self.value_caches = []
            
            for _ in range(num_layers):
                self.key_caches.append(torch.zeros(
                    max_batch_size, num_heads, max_seq_len, head_dim,
                    device=device, dtype=dtype
                ))
                self.value_caches.append(torch.zeros(
                    max_batch_size, num_heads, max_seq_len, head_dim,
                    device=device, dtype=dtype
                ))
            
            # 跟踪每个序列的长度
            self.seq_lengths = torch.zeros(max_batch_size, dtype=torch.long)
        
        def update(
            self,
            layer_idx: int,
            batch_idx: int,
            keys: torch.Tensor,
            values: torch.Tensor,
        ):
            """更新指定层和批次的 KV Cache"""
            seq_len = keys.shape[1]
            start_pos = self.seq_lengths[batch_idx].item()
            end_pos = start_pos + seq_len
            
            self.key_caches[layer_idx][batch_idx, :, start_pos:end_pos, :] = keys
            self.value_caches[layer_idx][batch_idx, :, start_pos:end_pos, :] = values
        
        def get(
            self,
            layer_idx: int,
            batch_idx: int,
            length: Optional[int] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """获取指定层和批次的 KV Cache"""
            if length is None:
                length = self.seq_lengths[batch_idx].item()
            
            keys = self.key_caches[layer_idx][batch_idx, :, :length, :]
            values = self.value_caches[layer_idx][batch_idx, :, :length, :]
            
            return keys, values
        
        def advance(self, batch_idx: int, num_tokens: int = 1):
            """增加序列长度"""
            self.seq_lengths[batch_idx] += num_tokens
        
        def reset(self, batch_idx: Optional[int] = None):
            """重置缓存"""
            if batch_idx is None:
                self.seq_lengths.zero_()
            else:
                self.seq_lengths[batch_idx] = 0
        
        def get_memory_usage(self) -> dict:
            """获取内存使用情况"""
            total_elements = 0
            for k, v in zip(self.key_caches, self.value_caches):
                total_elements += k.numel() + v.numel()
            
            bytes_per_element = 2 if self.dtype == torch.float16 else 4
            total_bytes = total_elements * bytes_per_element
            
            return {
                "total_elements": total_elements,
                "total_MB": total_bytes / 1024 / 1024,
                "allocated_MB": total_bytes / 1024 / 1024,  # 全部预分配
            }
    
    # 演示
    print("\n创建 KV Cache Manager:")
    
    cache = SimpleKVCache(
        num_layers=4,
        num_heads=8,
        head_dim=32,
        max_batch_size=4,
        max_seq_len=128,
    )
    
    mem = cache.get_memory_usage()
    print(f"  - 预分配内存: {mem['total_MB']:.2f} MB")
    print(f"  - 支持序列数: 4")
    print(f"  - 最大序列长度: 128")
    
    # 模拟更新
    print("\n模拟推理过程:")
    
    device = 'cpu'
    
    # Prefill
    prompt_keys = torch.randn(8, 10, 32, device=device, dtype=torch.float16)
    prompt_values = torch.randn(8, 10, 32, device=device, dtype=torch.float16)
    
    cache.update(layer_idx=0, batch_idx=0, keys=prompt_keys, values=prompt_values)
    cache.advance(batch_idx=0, num_tokens=10)
    print(f"  - Prefill 10 tokens: seq_len = {cache.seq_lengths[0].item()}")
    
    # Decode
    for step in range(5):
        new_keys = torch.randn(8, 1, 32, device=device, dtype=torch.float16)
        new_values = torch.randn(8, 1, 32, device=device, dtype=torch.float16)
        
        cache.update(layer_idx=0, batch_idx=0, keys=new_keys, values=new_values)
        cache.advance(batch_idx=0, num_tokens=1)
        print(f"  - Decode step {step + 1}: seq_len = {cache.seq_lengths[0].item()}")
    
    print("\n✓ KV Cache 实现演示完成!")


def section_5_gqa_mqa():
    """第五节: GQA/MQA 优化技术"""
    print("\n" + "=" * 60)
    print("第五节: GQA/MQA 优化技术")
    print("=" * 60)
    
    print("""
    减少 KV Cache 的技术
    ──────────────────
    
    1. Multi-Query Attention (MQA)
    
       传统 MHA: 每个 head 有自己的 K, V
       Query heads: [Q1] [Q2] [Q3] [Q4] [Q5] [Q6] [Q7] [Q8]
       Key heads:   [K1] [K2] [K3] [K4] [K5] [K6] [K7] [K8]
       Value heads: [V1] [V2] [V3] [V4] [V5] [V6] [V7] [V8]
       
       MQA: 所有 Query heads 共享一组 K, V
       Query heads: [Q1] [Q2] [Q3] [Q4] [Q5] [Q6] [Q7] [Q8]
       Key heads:   [          K1 (shared)                ]
       Value heads: [          V1 (shared)                ]
       
       KV Cache 减少: 8x
       质量下降: 可能明显
    
    
    2. Grouped Query Attention (GQA)
    
       折中方案: 分组共享 K, V
       Query heads: [Q1 Q2] [Q3 Q4] [Q5 Q6] [Q7 Q8]
       Key heads:   [ K1  ] [ K2  ] [ K3  ] [ K4  ]
       Value heads: [ V1  ] [ V2  ] [ V3  ] [ V4  ]
       
       每 2 个 Query heads 共享一组 K, V
       KV Cache 减少: 2x
       质量损失: 很小
    
    
    内存节省对比 (8 query heads):
    ──────────────────────────
    ┌─────────┬──────────┬──────────────┐
    │ 方法    │ KV heads │ 内存节省    │
    ├─────────┼──────────┼──────────────┤
    │ MHA     │    8     │     0%       │
    │ GQA-4   │    4     │    50%       │
    │ GQA-2   │    2     │    75%       │
    │ MQA     │    1     │   87.5%      │
    └─────────┴──────────┴──────────────┘
    
    实际应用:
    - Llama-2 70B: 使用 GQA (8 KV heads, 64 Q heads)
    - Llama-3: 使用 GQA
    - Falcon: 使用 MQA
    """)
    
    # 演示 GQA 的实现
    print("\n演示 GQA 实现:")
    
    def gqa_attention(
        query: torch.Tensor,   # [batch, seq, num_q_heads, head_dim]
        key: torch.Tensor,     # [batch, seq, num_kv_heads, head_dim]
        value: torch.Tensor,   # [batch, seq, num_kv_heads, head_dim]
    ) -> torch.Tensor:
        """
        Grouped Query Attention
        
        num_q_heads 必须是 num_kv_heads 的整数倍
        """
        batch, seq_len, num_q_heads, head_dim = query.shape
        num_kv_heads = key.shape[2]
        
        assert num_q_heads % num_kv_heads == 0
        num_groups = num_q_heads // num_kv_heads
        
        # 扩展 K, V 以匹配 Q 的 head 数
        # [batch, seq, num_kv_heads, head_dim] -> [batch, seq, num_q_heads, head_dim]
        key = key.repeat_interleave(num_groups, dim=2)
        value = value.repeat_interleave(num_groups, dim=2)
        
        # 计算 attention (简化版)
        scale = 1.0 / math.sqrt(head_dim)
        
        # [batch, heads, seq, seq]
        q = query.transpose(1, 2)  # [batch, heads, seq, dim]
        k = key.transpose(1, 2)
        v = value.transpose(1, 2)
        
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn_weights = F.softmax(scores, dim=-1)
        output = torch.matmul(attn_weights, v)
        
        return output.transpose(1, 2)  # [batch, seq, heads, dim]
    
    # 测试
    batch_size = 2
    seq_len = 10
    num_q_heads = 8
    num_kv_heads = 2  # GQA ratio = 4
    head_dim = 32
    
    query = torch.randn(batch_size, seq_len, num_q_heads, head_dim)
    key = torch.randn(batch_size, seq_len, num_kv_heads, head_dim)
    value = torch.randn(batch_size, seq_len, num_kv_heads, head_dim)
    
    output = gqa_attention(query, key, value)
    
    print(f"  - Query heads: {num_q_heads}")
    print(f"  - KV heads: {num_kv_heads}")
    print(f"  - GQA ratio: {num_q_heads // num_kv_heads}")
    print(f"  - Input query shape: {query.shape}")
    print(f"  - Input key shape: {key.shape}")
    print(f"  - Output shape: {output.shape}")
    print(f"  - KV Cache 节省: {(1 - num_kv_heads/num_q_heads) * 100:.1f}%")
    
    print("\n✓ GQA 演示完成!")


def main():
    """运行所有教程章节"""
    print("🚀 KV Cache 原理与实现教程")
    print("=" * 60)
    
    section_1_why_kv_cache()
    section_2_kv_cache_mechanics()
    section_3_memory_analysis()
    section_4_kv_cache_implementation()
    section_5_gqa_mqa()
    
    print("\n" + "=" * 60)
    print("✅ 教程完成!")
    print("=" * 60)
    print("""
    📚 关键收获:
    
    1. KV Cache 避免了自回归生成中的重复计算
    2. 内存占用与序列长度线性相关
    3. 大模型的 KV Cache 可以占用数 GB 内存
    4. GQA/MQA 通过共享 KV heads 减少内存
    5. PagedAttention 通过分页管理进一步优化内存利用
    
    📚 下一步学习:
    - 06_triton_paged_attention.py: PagedAttention 的实现
    - 09_continuous_batching.py: Continuous Batching 调度
    """)


if __name__ == "__main__":
    main()
