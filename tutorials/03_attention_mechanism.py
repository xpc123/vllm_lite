"""
教程 3: 注意力机制实现
=====================

本教程涵盖:
1. Scaled Dot-Product Attention
2. Multi-Head Attention
3. Causal (Masked) Attention
4. KV Cache 机制
5. Grouped Query Attention (GQA)

这是理解 PagedAttention 的关键前置知识!
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def section_1_scaled_dot_product():
    """第一节: Scaled Dot-Product Attention"""
    print("=" * 60)
    print("第一节: Scaled Dot-Product Attention")
    print("=" * 60)
    
    print("""
    公式: Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V
    
    其中:
    - Q: Query 矩阵 [seq_len, d_k]
    - K: Key 矩阵 [seq_len, d_k]
    - V: Value 矩阵 [seq_len, d_v]
    - d_k: Key 的维度 (用于缩放)
    """)
    
    # 1.1 基础实现
    def scaled_dot_product_attention(query, key, value, mask=None):
        """
        计算 Scaled Dot-Product Attention
        
        Args:
            query: [batch, seq_q, d_k]
            key: [batch, seq_k, d_k]
            value: [batch, seq_k, d_v]
            mask: [batch, seq_q, seq_k] 可选的注意力掩码
            
        Returns:
            output: [batch, seq_q, d_v]
            attention_weights: [batch, seq_q, seq_k]
        """
        d_k = query.size(-1)
        
        # 计算注意力分数: Q @ K^T
        # [batch, seq_q, d_k] @ [batch, d_k, seq_k] -> [batch, seq_q, seq_k]
        scores = torch.matmul(query, key.transpose(-2, -1))
        
        # 缩放
        scores = scores / math.sqrt(d_k)
        
        # 应用掩码 (可选)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # Softmax
        attention_weights = F.softmax(scores, dim=-1)
        
        # 加权求和: Attention @ V
        # [batch, seq_q, seq_k] @ [batch, seq_k, d_v] -> [batch, seq_q, d_v]
        output = torch.matmul(attention_weights, value)
        
        return output, attention_weights
    
    # 测试
    print("\n1.1 基础实现测试:")
    batch, seq_len, d_model = 2, 5, 64
    
    query = torch.randn(batch, seq_len, d_model)
    key = torch.randn(batch, seq_len, d_model)
    value = torch.randn(batch, seq_len, d_model)
    
    output, attn_weights = scaled_dot_product_attention(query, key, value)
    
    print(f"Query 形状: {query.shape}")
    print(f"Key 形状: {key.shape}")
    print(f"Value 形状: {value.shape}")
    print(f"输出形状: {output.shape}")
    print(f"注意力权重形状: {attn_weights.shape}")
    print(f"注意力权重每行和: {attn_weights[0, 0].sum():.4f} (应该≈1)")
    
    # 1.2 PyTorch 内置实现
    print("\n1.2 PyTorch 内置实现 (推荐):")
    print("F.scaled_dot_product_attention() - 更快，支持 Flash Attention")
    
    output_builtin = F.scaled_dot_product_attention(query, key, value)
    print(f"内置函数输出形状: {output_builtin.shape}")


def section_2_multi_head_attention():
    """第二节: Multi-Head Attention"""
    print("\n" + "=" * 60)
    print("第二节: Multi-Head Attention")
    print("=" * 60)
    
    print("""
    多头注意力将 Q, K, V 分成多个"头"并行计算:
    
    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) @ W_O
    
    其中: head_i = Attention(Q @ W_Q^i, K @ W_K^i, V @ W_V^i)
    
    优势:
    1. 可以关注不同位置的不同表示子空间
    2. 并行计算，更高效
    """)
    
    class MultiHeadAttention(nn.Module):
        """多头注意力实现"""
        
        def __init__(self, d_model, num_heads):
            super().__init__()
            assert d_model % num_heads == 0
            
            self.d_model = d_model
            self.num_heads = num_heads
            self.head_dim = d_model // num_heads
            
            # 投影矩阵
            self.q_proj = nn.Linear(d_model, d_model)
            self.k_proj = nn.Linear(d_model, d_model)
            self.v_proj = nn.Linear(d_model, d_model)
            self.out_proj = nn.Linear(d_model, d_model)
        
        def forward(self, query, key, value, mask=None):
            batch_size = query.size(0)
            
            # 1. 线性投影
            Q = self.q_proj(query)  # [batch, seq, d_model]
            K = self.k_proj(key)
            V = self.v_proj(value)
            
            # 2. 分割成多头
            # [batch, seq, d_model] -> [batch, seq, num_heads, head_dim]
            # -> [batch, num_heads, seq, head_dim]
            Q = Q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
            K = K.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
            V = V.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
            
            # 3. 计算注意力
            # [batch, num_heads, seq_q, head_dim] @ [batch, num_heads, head_dim, seq_k]
            scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
            
            if mask is not None:
                scores = scores.masked_fill(mask == 0, float('-inf'))
            
            attn_weights = F.softmax(scores, dim=-1)
            
            # [batch, num_heads, seq_q, head_dim]
            output = torch.matmul(attn_weights, V)
            
            # 4. 合并多头
            # [batch, num_heads, seq, head_dim] -> [batch, seq, num_heads, head_dim]
            # -> [batch, seq, d_model]
            output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
            
            # 5. 输出投影
            output = self.out_proj(output)
            
            return output
    
    # 测试
    print("\n2.1 多头注意力测试:")
    d_model, num_heads = 256, 8
    mha = MultiHeadAttention(d_model, num_heads)
    
    batch, seq_len = 2, 10
    x = torch.randn(batch, seq_len, d_model)
    
    output = mha(x, x, x)  # Self-attention
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    print(f"每头维度: {d_model // num_heads}")


def section_3_causal_attention():
    """第三节: Causal (Masked) Attention"""
    print("\n" + "=" * 60)
    print("第三节: Causal Attention (自回归生成关键!)")
    print("=" * 60)
    
    print("""
    在自回归生成中，每个位置只能看到之前的位置:
    
    位置 0: 只能看 [0]
    位置 1: 只能看 [0, 1]
    位置 2: 只能看 [0, 1, 2]
    ...
    
    使用下三角掩码实现:
    
    [[1, 0, 0, 0],
     [1, 1, 0, 0],
     [1, 1, 1, 0],
     [1, 1, 1, 1]]
    """)
    
    def create_causal_mask(seq_len, device='cpu'):
        """创建因果掩码 (下三角矩阵)"""
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
        return mask
    
    # 可视化
    print("\n3.1 因果掩码可视化:")
    mask = create_causal_mask(5)
    print(f"5x5 因果掩码:\n{mask}")
    
    # 实现带因果掩码的注意力
    def causal_attention(query, key, value):
        """带因果掩码的注意力"""
        batch, seq_len, d_k = query.shape
        
        # 创建因果掩码
        mask = create_causal_mask(seq_len, query.device)
        
        # 计算注意力分数
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
        
        # 应用掩码
        scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # Softmax 和加权求和
        attn_weights = F.softmax(scores, dim=-1)
        output = torch.matmul(attn_weights, value)
        
        return output, attn_weights
    
    # 测试
    print("\n3.2 因果注意力测试:")
    batch, seq_len, d_model = 1, 4, 32
    x = torch.randn(batch, seq_len, d_model)
    
    output, attn_weights = causal_attention(x, x, x)
    
    print(f"注意力权重 (位置只能看之前):\n{attn_weights[0].round(decimals=2)}")
    print("注意: 每行的非零元素只到对角线!")


def section_4_kv_cache():
    """第四节: KV Cache 机制"""
    print("\n" + "=" * 60)
    print("第四节: KV Cache 机制 (推理加速核心!)")
    print("=" * 60)
    
    print("""
    问题: 自回归生成时，每生成一个 token 都要重新计算所有位置的 K, V
    
    Token 1: 计算 K1, V1
    Token 2: 计算 K1, K2, V1, V2  <- K1, V1 重复计算!
    Token 3: 计算 K1, K2, K3, V1, V2, V3  <- 更多重复!
    
    解决: 缓存已计算的 K, V
    
    Token 1: 计算并缓存 K1, V1
    Token 2: 只计算 K2, V2，从缓存读取 K1, V1
    Token 3: 只计算 K3, V3，从缓存读取 K1, V1, K2, V2
    """)
    
    class AttentionWithKVCache(nn.Module):
        """带 KV Cache 的注意力层"""
        
        def __init__(self, d_model, num_heads):
            super().__init__()
            self.d_model = d_model
            self.num_heads = num_heads
            self.head_dim = d_model // num_heads
            
            self.q_proj = nn.Linear(d_model, d_model)
            self.k_proj = nn.Linear(d_model, d_model)
            self.v_proj = nn.Linear(d_model, d_model)
            self.out_proj = nn.Linear(d_model, d_model)
        
        def forward(self, x, kv_cache=None, use_cache=True):
            """
            Args:
                x: 输入 [batch, seq_len, d_model]
                   - Prefill 阶段: seq_len = prompt 长度
                   - Decode 阶段: seq_len = 1 (只有新 token)
                kv_cache: (cached_k, cached_v) 或 None
                use_cache: 是否返回更新后的 cache
                
            Returns:
                output: [batch, seq_len, d_model]
                new_kv_cache: 更新后的 (k, v) 或 None
            """
            batch_size, seq_len, _ = x.shape
            
            # 计算当前输入的 Q, K, V
            Q = self.q_proj(x)
            K = self.k_proj(x)
            V = self.v_proj(x)
            
            # Reshape for multi-head attention
            Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            
            # 如果有缓存，拼接历史 K, V
            if kv_cache is not None:
                cached_k, cached_v = kv_cache
                K = torch.cat([cached_k, K], dim=2)  # 在 seq 维度拼接
                V = torch.cat([cached_v, V], dim=2)
            
            # 计算注意力 (Q 只有当前 token，K/V 有所有历史)
            full_seq_len = K.size(2)
            
            scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
            
            # 因果掩码 (对于 decode，Q 长度为 1，不需要掩码)
            if seq_len > 1:
                mask = torch.tril(torch.ones(seq_len, full_seq_len, device=x.device))
                mask = mask[-seq_len:, :]  # 只取最后 seq_len 行
                scores = scores.masked_fill(mask == 0, float('-inf'))
            
            attn_weights = F.softmax(scores, dim=-1)
            output = torch.matmul(attn_weights, V)
            
            # Reshape back
            output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
            output = self.out_proj(output)
            
            # 返回更新后的 cache
            new_kv_cache = (K, V) if use_cache else None
            
            return output, new_kv_cache
    
    # 演示 KV Cache 使用
    print("\n4.1 KV Cache 使用演示:")
    
    d_model, num_heads = 64, 4
    attn = AttentionWithKVCache(d_model, num_heads)
    
    # Prefill 阶段: 处理完整 prompt
    print("\n[Prefill 阶段]")
    prompt = torch.randn(1, 5, d_model)  # 5 个 token 的 prompt
    output, kv_cache = attn(prompt, kv_cache=None)
    print(f"Prompt 长度: 5")
    print(f"输出形状: {output.shape}")
    print(f"Cache K 形状: {kv_cache[0].shape}")  # [1, heads, 5, head_dim]
    
    # Decode 阶段: 逐 token 生成
    print("\n[Decode 阶段]")
    for step in range(3):
        new_token = torch.randn(1, 1, d_model)  # 1 个新 token
        output, kv_cache = attn(new_token, kv_cache=kv_cache)
        print(f"Step {step + 1}: Cache K 形状: {kv_cache[0].shape}")
    
    print("\n📌 关键点:")
    print("- Prefill: 处理所有 prompt tokens，初始化 cache")
    print("- Decode: 每次只处理 1 个 token，复用历史 cache")
    print("- 内存占用: O(seq_len) 而不是 O(seq_len²)")


def section_5_grouped_query_attention():
    """第五节: Grouped Query Attention (GQA)"""
    print("\n" + "=" * 60)
    print("第五节: Grouped Query Attention (GQA)")
    print("=" * 60)
    
    print("""
    GQA 是一种优化技术，减少 KV Cache 的内存占用:
    
    标准 MHA: num_kv_heads = num_heads
    MQA:      num_kv_heads = 1 (所有 query 共享同一组 kv)
    GQA:      num_kv_heads = num_heads / n (分组共享)
    
    例如 LLaMA-2 70B:
    - num_heads = 64
    - num_kv_heads = 8
    - 每 8 个 query head 共享 1 组 kv head
    
    内存节省: KV Cache 减少 8 倍!
    """)
    
    class GroupedQueryAttention(nn.Module):
        """Grouped Query Attention 实现"""
        
        def __init__(self, d_model, num_heads, num_kv_heads):
            super().__init__()
            assert num_heads % num_kv_heads == 0
            
            self.d_model = d_model
            self.num_heads = num_heads
            self.num_kv_heads = num_kv_heads
            self.num_groups = num_heads // num_kv_heads
            self.head_dim = d_model // num_heads
            
            # Q 投影: d_model -> num_heads * head_dim
            self.q_proj = nn.Linear(d_model, num_heads * self.head_dim)
            # K, V 投影: d_model -> num_kv_heads * head_dim (更小!)
            self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim)
            self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim)
            self.out_proj = nn.Linear(d_model, d_model)
        
        def forward(self, x):
            batch_size, seq_len, _ = x.shape
            
            # 投影
            Q = self.q_proj(x)  # [batch, seq, num_heads * head_dim]
            K = self.k_proj(x)  # [batch, seq, num_kv_heads * head_dim]
            V = self.v_proj(x)  # [batch, seq, num_kv_heads * head_dim]
            
            # Reshape
            Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            K = K.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            V = V.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            
            # 扩展 K, V 以匹配 Q 的头数
            # [batch, num_kv_heads, seq, head_dim] -> [batch, num_heads, seq, head_dim]
            K = K.repeat_interleave(self.num_groups, dim=1)
            V = V.repeat_interleave(self.num_groups, dim=1)
            
            # 标准注意力计算
            scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
            attn_weights = F.softmax(scores, dim=-1)
            output = torch.matmul(attn_weights, V)
            
            # Reshape back
            output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
            output = self.out_proj(output)
            
            return output
    
    # 比较内存占用
    print("\n5.1 GQA vs MHA 内存对比:")
    
    d_model = 4096
    num_heads = 32
    num_kv_heads_gqa = 8  # GQA
    head_dim = d_model // num_heads
    seq_len = 1024
    batch = 1
    
    # MHA KV Cache 大小
    mha_cache_size = 2 * batch * num_heads * seq_len * head_dim * 2  # FP16
    
    # GQA KV Cache 大小
    gqa_cache_size = 2 * batch * num_kv_heads_gqa * seq_len * head_dim * 2  # FP16
    
    print(f"模型: d_model={d_model}, num_heads={num_heads}")
    print(f"序列长度: {seq_len}")
    print(f"\nMHA (num_kv_heads={num_heads}):")
    print(f"  KV Cache: {mha_cache_size / 1024 / 1024:.2f} MB")
    
    print(f"\nGQA (num_kv_heads={num_kv_heads_gqa}):")
    print(f"  KV Cache: {gqa_cache_size / 1024 / 1024:.2f} MB")
    print(f"  节省: {(1 - gqa_cache_size / mha_cache_size) * 100:.1f}%")


def main():
    """运行所有教程章节"""
    print("🚀 注意力机制实现教程")
    print("=" * 60)
    
    section_1_scaled_dot_product()
    section_2_multi_head_attention()
    section_3_causal_attention()
    section_4_kv_cache()
    section_5_grouped_query_attention()
    
    print("\n" + "=" * 60)
    print("✅ 教程完成!")
    print("=" * 60)
    print("""
    📚 关键收获:
    
    1. Attention = softmax(Q @ K^T / sqrt(d_k)) @ V
    2. 多头注意力并行处理多个子空间
    3. 因果掩码确保自回归生成正确性
    4. KV Cache 缓存历史 K/V，避免重复计算
    5. GQA 通过共享 KV 头减少内存占用
    
    📚 下一步学习:
    - 04_cuda_basics.py: GPU 并行计算基础
    - 05_triton_intro.py: Triton 入门
    """)


if __name__ == "__main__":
    main()
