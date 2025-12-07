"""
教程 8: 完整推理流程详解
========================

本教程涵盖:
1. LLM 推理的完整流程
2. Prefill vs Decode 阶段
3. 调度器工作原理
4. 内存管理流程
5. 端到端推理示例

这是将所有组件串联起来的综合教程!
"""

import torch
import time
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import math


class SequenceStatus(Enum):
    """序列状态"""
    WAITING = "waiting"      # 等待调度
    RUNNING = "running"      # 正在执行
    FINISHED = "finished"    # 已完成
    

def section_1_inference_overview():
    """第一节: LLM 推理完整流程概览"""
    print("=" * 60)
    print("第一节: LLM 推理完整流程概览")
    print("=" * 60)
    
    print("""
    LLM 服务推理的两个阶段
    ────────────────────
    
    ┌─────────────────────────────────────────────────────────────────┐
    │                        推理流程                                  │
    ├─────────────────────────────────────────────────────────────────┤
    │                                                                 │
    │  用户请求: "Write a poem about AI"                              │
    │      ↓                                                          │
    │  ┌─────────────────────────────────────────────────────────┐    │
    │  │  1. Tokenization                                        │    │
    │  │     "Write a poem about AI" -> [15496, 257, 21592, ...]│    │
    │  └─────────────────────────────────────────────────────────┘    │
    │      ↓                                                          │
    │  ┌─────────────────────────────────────────────────────────┐    │
    │  │  2. Prefill 阶段 (Prompt Processing)                    │    │
    │  │     - 输入: 所有 prompt tokens [N 个]                   │    │
    │  │     - 计算: 并行处理，计算所有 K, V                     │    │
    │  │     - 输出: 第一个生成 token + KV Cache                 │    │
    │  │     - 特点: 计算密集 (compute-bound)                    │    │
    │  └─────────────────────────────────────────────────────────┘    │
    │      ↓                                                          │
    │  ┌─────────────────────────────────────────────────────────┐    │
    │  │  3. Decode 阶段 (Token Generation)                      │    │
    │  │     - 输入: 单个 token                                  │    │
    │  │     - 计算: 与 KV Cache 交互                            │    │
    │  │     - 输出: 下一个 token                                │    │
    │  │     - 特点: 内存密集 (memory-bound)                     │    │
    │  │     - 重复: 直到 EOS 或达到长度限制                     │    │
    │  └─────────────────────────────────────────────────────────┘    │
    │      ↓                                                          │
    │  ┌─────────────────────────────────────────────────────────┐    │
    │  │  4. Detokenization                                      │    │
    │  │     [15496, 257, 21592, ...] -> "In silicon dreams..."  │    │
    │  └─────────────────────────────────────────────────────────┘    │
    │                                                                 │
    └─────────────────────────────────────────────────────────────────┘
    
    
    Prefill vs Decode 对比
    ─────────────────────
    
    ┌──────────────────┬──────────────────┬──────────────────────┐
    │      特性        │     Prefill      │       Decode         │
    ├──────────────────┼──────────────────┼──────────────────────┤
    │ 输入 tokens      │ N (prompt 长度)  │ 1 (单个 token)       │
    │ 计算模式         │ 并行计算         │ 串行迭代             │
    │ KV Cache         │ 写入             │ 读取 + 写入          │
    │ 瓶颈             │ 计算密集         │ 内存带宽密集         │
    │ GPU 利用率       │ 高               │ 低 (除非 batching)   │
    │ 延迟敏感性       │ TTFT*           │ TPOT*                │
    └──────────────────┴──────────────────┴──────────────────────┘
    
    * TTFT: Time To First Token (首 token 延迟)
    * TPOT: Time Per Output Token (每 token 延迟)
    """)


def section_2_prefill_decode_detail():
    """第二节: Prefill 和 Decode 阶段详解"""
    print("\n" + "=" * 60)
    print("第二节: Prefill 和 Decode 阶段详解")
    print("=" * 60)
    
    print("""
    Prefill 阶段详解
    ───────────────
    
    输入: prompt = "What is machine learning?"
    
    Step 1: Tokenization
    ┌─────────────────────────────────────────────────────┐
    │ "What" -> 1734                                      │
    │ " is"  -> 318                                       │
    │ " machine" -> 4572                                  │
    │ " learning" -> 4673                                 │
    │ "?"    -> 30                                        │
    │                                                     │
    │ tokens = [1734, 318, 4572, 4673, 30]  (5 tokens)   │
    └─────────────────────────────────────────────────────┘
    
    Step 2: 并行计算所有 token
    ┌─────────────────────────────────────────────────────┐
    │ 输入: [1734, 318, 4572, 4673, 30]                   │
    │                ↓                                    │
    │ Embedding:  [5, hidden_size]                        │
    │                ↓                                    │
    │ 每一层 Attention:                                   │
    │   Q = Embed @ W_q  [5, heads, head_dim]            │
    │   K = Embed @ W_k  [5, heads, head_dim]  → Cache   │
    │   V = Embed @ W_v  [5, heads, head_dim]  → Cache   │
    │   Attn = softmax(QK^T/√d) @ V                      │
    │                ↓                                    │
    │ FFN + LayerNorm                                     │
    │                ↓                                    │
    │ Output logits: [5, vocab_size]                      │
    │ 只取最后一个: [vocab_size]                          │
    │                ↓                                    │
    │ Sampling: next_token = 6385 ("Machine")            │
    └─────────────────────────────────────────────────────┘
    
    
    Decode 阶段详解
    ──────────────
    
    每次只处理一个新 token:
    
    Iteration 1:
    ┌─────────────────────────────────────────────────────┐
    │ 输入: [6385] (Machine)                              │
    │                ↓                                    │
    │ Embedding: [1, hidden_size]                         │
    │                ↓                                    │
    │ 每一层 Attention:                                   │
    │   Q = Embed @ W_q  [1, heads, head_dim]            │
    │   K = Embed @ W_k  [1, heads, head_dim]  → Append  │
    │   V = Embed @ W_v  [1, heads, head_dim]  → Append  │
    │   Attn = softmax(QK^T/√d) @ V  ← 用 cached K,V    │
    │                                                     │
    │   KV Cache: [6, heads, head_dim] (5+1 tokens)      │
    │                ↓                                    │
    │ FFN + LayerNorm → logits → "learning" (4673)       │
    └─────────────────────────────────────────────────────┘
    
    Iteration 2, 3, 4, ... 重复直到生成 EOS
    """)
    
    # 演示
    print("\n演示 Prefill/Decode 计算过程:")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 模拟配置
    hidden_size = 128
    num_heads = 4
    head_dim = hidden_size // num_heads
    vocab_size = 1000
    num_layers = 2
    
    # 模拟层
    class SimpleTransformerLayer(torch.nn.Module):
        def __init__(self, hidden_size, num_heads):
            super().__init__()
            self.hidden_size = hidden_size
            self.num_heads = num_heads
            self.head_dim = hidden_size // num_heads
            
            self.q_proj = torch.nn.Linear(hidden_size, hidden_size)
            self.k_proj = torch.nn.Linear(hidden_size, hidden_size)
            self.v_proj = torch.nn.Linear(hidden_size, hidden_size)
            self.o_proj = torch.nn.Linear(hidden_size, hidden_size)
            self.ffn = torch.nn.Sequential(
                torch.nn.Linear(hidden_size, hidden_size * 4),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden_size * 4, hidden_size),
            )
            self.norm1 = torch.nn.LayerNorm(hidden_size)
            self.norm2 = torch.nn.LayerNorm(hidden_size)
        
        def forward(self, x, kv_cache=None):
            """
            x: [batch, seq_len, hidden]
            kv_cache: (k, v) 各 [batch, heads, cache_len, head_dim]
            """
            batch, seq_len, _ = x.shape
            
            # Attention
            h = self.norm1(x)
            q = self.q_proj(h).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(h).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(h).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            
            # 拼接 cache
            if kv_cache is not None:
                k = torch.cat([kv_cache[0], k], dim=2)
                v = torch.cat([kv_cache[1], v], dim=2)
            
            new_kv_cache = (k, v)
            
            # Attention 计算
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            
            # Causal mask
            kv_len = k.shape[2]
            mask = torch.triu(torch.ones(seq_len, kv_len, device=x.device), diagonal=kv_len - seq_len + 1)
            scores = scores.masked_fill(mask.bool().unsqueeze(0).unsqueeze(0), float('-inf'))
            
            attn = torch.softmax(scores, dim=-1)
            out = torch.matmul(attn, v)
            out = out.transpose(1, 2).reshape(batch, seq_len, self.hidden_size)
            out = self.o_proj(out)
            
            x = x + out
            
            # FFN
            h = self.norm2(x)
            x = x + self.ffn(h)
            
            return x, new_kv_cache
    
    # 创建简化模型
    embedding = torch.nn.Embedding(vocab_size, hidden_size).to(device)
    layers = torch.nn.ModuleList([SimpleTransformerLayer(hidden_size, num_heads).to(device) for _ in range(num_layers)])
    lm_head = torch.nn.Linear(hidden_size, vocab_size).to(device)
    
    # 模拟推理
    with torch.no_grad():
        # === Prefill ===
        print("\n--- Prefill 阶段 ---")
        prompt_tokens = torch.tensor([[1, 23, 45, 67, 89]], device=device)  # 5 tokens
        
        t0 = time.time()
        
        h = embedding(prompt_tokens)
        caches = []
        for layer in layers:
            h, cache = layer(h, kv_cache=None)
            caches.append(cache)
        
        logits = lm_head(h[:, -1, :])  # 最后一个位置
        next_token = torch.argmax(logits, dim=-1)
        
        prefill_time = (time.time() - t0) * 1000
        
        print(f"  Prompt tokens: {prompt_tokens.shape[1]}")
        print(f"  KV Cache (layer 0): K={caches[0][0].shape}, V={caches[0][1].shape}")
        print(f"  Next token: {next_token.item()}")
        print(f"  Time: {prefill_time:.2f} ms")
        
        # === Decode ===
        print("\n--- Decode 阶段 ---")
        generated_tokens = [next_token.item()]
        
        for step in range(5):
            t0 = time.time()
            
            # 只输入最新的 token
            input_token = torch.tensor([[generated_tokens[-1]]], device=device)
            h = embedding(input_token)
            
            new_caches = []
            for i, layer in enumerate(layers):
                h, cache = layer(h, kv_cache=caches[i])
                new_caches.append(cache)
            caches = new_caches
            
            logits = lm_head(h[:, -1, :])
            next_token = torch.argmax(logits, dim=-1)
            generated_tokens.append(next_token.item())
            
            decode_time = (time.time() - t0) * 1000
            print(f"  Step {step + 1}: token={next_token.item()}, cache_len={caches[0][0].shape[2]}, time={decode_time:.2f} ms")
    
    print(f"\n生成的 tokens: {generated_tokens}")
    print("✓ Prefill/Decode 演示完成!")


def section_3_scheduler():
    """第三节: 调度器工作原理"""
    print("\n" + "=" * 60)
    print("第三节: 调度器工作原理")
    print("=" * 60)
    
    print("""
    调度器的核心职责
    ──────────────
    
    1. 管理请求队列
       - waiting: 等待 prefill 的新请求
       - running: 正在 decode 的请求
       - finished: 已完成的请求
    
    2. 决定每次迭代执行哪些请求
       - 考虑内存限制
       - 考虑最大 batch size
       - 平衡 prefill 和 decode
    
    3. 协调内存分配
       - 与 Block Manager 交互
       - 决定 preemption (抢占)
       - 决定 swap (换入换出)
    
    
    调度流程
    ───────
    
    ┌─────────────────────────────────────────────────────────┐
    │                     调度循环                             │
    ├─────────────────────────────────────────────────────────┤
    │                                                         │
    │  ┌─────────┐                                            │
    │  │ 新请求  │ ───→ [waiting queue]                       │
    │  └─────────┘                                            │
    │                        ↓                                │
    │              ┌─────────────────────┐                    │
    │              │    schedule()       │                    │
    │              │  1. 检查 running    │                    │
    │              │  2. 分配内存        │                    │
    │              │  3. 添加新请求      │                    │
    │              └─────────────────────┘                    │
    │                        ↓                                │
    │              [selected sequences]                       │
    │                        ↓                                │
    │              ┌─────────────────────┐                    │
    │              │   model.forward()   │                    │
    │              └─────────────────────┘                    │
    │                        ↓                                │
    │              ┌─────────────────────┐                    │
    │              │   sampler.sample()  │                    │
    │              └─────────────────────┘                    │
    │                        ↓                                │
    │              更新序列状态                                │
    │              检查停止条件                                │
    │                        ↓                                │
    │              完成? ──→ [finished queue]                 │
    │                ↓                                        │
    │              继续下一轮                                  │
    │                                                         │
    └─────────────────────────────────────────────────────────┘
    """)
    
    # 简化调度器演示
    @dataclass
    class Request:
        id: str
        prompt_tokens: List[int]
        output_tokens: List[int]
        status: SequenceStatus
        max_tokens: int = 20
        
        def is_finished(self) -> bool:
            return (self.status == SequenceStatus.FINISHED or 
                    len(self.output_tokens) >= self.max_tokens)
    
    class SimpleScheduler:
        def __init__(self, max_batch_size: int = 4, max_blocks: int = 100, block_size: int = 16):
            self.max_batch_size = max_batch_size
            self.max_blocks = max_blocks
            self.block_size = block_size
            
            self.waiting: List[Request] = []
            self.running: List[Request] = []
            self.finished: List[Request] = []
            
            self.used_blocks = 0
        
        def add_request(self, request: Request):
            print(f"  📥 添加请求: {request.id}")
            self.waiting.append(request)
        
        def _get_required_blocks(self, request: Request) -> int:
            total_len = len(request.prompt_tokens) + len(request.output_tokens)
            return (total_len + self.block_size - 1) // self.block_size
        
        def schedule(self) -> List[Request]:
            """调度下一批请求"""
            scheduled = []
            
            # 1. 处理正在运行的请求
            still_running = []
            for req in self.running:
                if req.is_finished():
                    self.finished.append(req)
                    req.status = SequenceStatus.FINISHED
                    # 释放块
                    blocks = self._get_required_blocks(req)
                    self.used_blocks -= blocks
                    print(f"  ✅ 完成请求: {req.id}, 释放 {blocks} 块")
                else:
                    # 检查是否需要额外的块
                    current_blocks = self._get_required_blocks(req)
                    old_len = len(req.prompt_tokens) + len(req.output_tokens) - 1
                    old_blocks = (old_len + self.block_size - 1) // self.block_size
                    
                    if current_blocks > old_blocks:
                        if self.used_blocks < self.max_blocks:
                            self.used_blocks += 1
                    
                    still_running.append(req)
                    scheduled.append(req)
            
            self.running = still_running
            
            # 2. 尝试添加新请求
            new_waiting = []
            for req in self.waiting:
                if len(self.running) >= self.max_batch_size:
                    new_waiting.append(req)
                    continue
                
                required_blocks = self._get_required_blocks(req)
                if self.used_blocks + required_blocks <= self.max_blocks:
                    # 可以添加
                    self.used_blocks += required_blocks
                    self.running.append(req)
                    req.status = SequenceStatus.RUNNING
                    scheduled.append(req)
                    print(f"  🚀 调度请求: {req.id}, 分配 {required_blocks} 块")
                else:
                    new_waiting.append(req)
            
            self.waiting = new_waiting
            
            return scheduled
        
        def has_unfinished(self) -> bool:
            return len(self.waiting) > 0 or len(self.running) > 0
        
        def get_status(self) -> dict:
            return {
                "waiting": len(self.waiting),
                "running": len(self.running),
                "finished": len(self.finished),
                "used_blocks": self.used_blocks,
                "free_blocks": self.max_blocks - self.used_blocks,
            }
    
    # 演示
    print("\n调度器演示:")
    
    scheduler = SimpleScheduler(max_batch_size=2, max_blocks=10, block_size=4)
    
    # 添加请求
    requests = [
        Request("req_1", [1, 2, 3, 4, 5], [], SequenceStatus.WAITING, max_tokens=3),
        Request("req_2", [6, 7, 8], [], SequenceStatus.WAITING, max_tokens=4),
        Request("req_3", [9, 10, 11, 12], [], SequenceStatus.WAITING, max_tokens=2),
    ]
    
    print("\n添加请求:")
    for req in requests:
        scheduler.add_request(req)
    
    # 模拟调度循环
    print("\n调度循环:")
    iteration = 0
    while scheduler.has_unfinished() and iteration < 10:
        iteration += 1
        print(f"\n--- 迭代 {iteration} ---")
        
        scheduled = scheduler.schedule()
        status = scheduler.get_status()
        print(f"  状态: waiting={status['waiting']}, running={status['running']}, blocks={status['used_blocks']}/{scheduler.max_blocks}")
        
        if not scheduled:
            print("  (无可调度请求)")
            continue
        
        # 模拟生成一个 token
        for req in scheduled:
            if not req.is_finished():
                new_token = 100 + len(req.output_tokens)
                req.output_tokens.append(new_token)
                print(f"  生成: {req.id} -> token {new_token} (总输出: {len(req.output_tokens)}/{req.max_tokens})")
    
    print(f"\n最终状态: {scheduler.get_status()}")
    print("✓ 调度器演示完成!")


def section_4_memory_management():
    """第四节: 内存管理流程"""
    print("\n" + "=" * 60)
    print("第四节: 内存管理流程")
    print("=" * 60)
    
    print("""
    Block Manager 与调度器的协作
    ──────────────────────────
    
    ┌──────────────────────────────────────────────────────────┐
    │                    内存管理流程                           │
    ├──────────────────────────────────────────────────────────┤
    │                                                          │
    │  1. Prefill 请求到达                                     │
    │     ↓                                                    │
    │     计算需要的块数 = ceil(prompt_len / block_size)       │
    │     ↓                                                    │
    │     can_allocate() 检查空闲块                            │
    │     ↓                                                    │
    │     allocate() 分配块，建立 block table                  │
    │                                                          │
    │  2. Decode 阶段每步                                      │
    │     ↓                                                    │
    │     新 token 是否需要新块?                               │
    │     (current_len % block_size == 0)                      │
    │     ↓                                                    │
    │     can_append_slot() 检查                               │
    │     ↓                                                    │
    │     append_slot() 分配新块                               │
    │                                                          │
    │  3. 序列完成                                             │
    │     ↓                                                    │
    │     free() 释放所有块                                    │
    │     块返回空闲池                                          │
    │                                                          │
    └──────────────────────────────────────────────────────────┘
    
    
    内存不足时的策略
    ───────────────
    
    1. Waiting (等待)
       - 将新请求保留在等待队列
       - 等待运行中的请求完成释放内存
    
    2. Preemption (抢占)
       - 暂停低优先级请求
       - 释放其内存给高优先级请求
       - 后续可以恢复
    
    3. Swap (换入换出)
       - 将 KV Cache 换出到 CPU 内存
       - 需要时再换入 GPU
       - 增加延迟但支持更多请求
    """)
    
    # 简化的 Block Manager 演示
    class SimpleBlockManager:
        def __init__(self, num_blocks: int, block_size: int):
            self.num_blocks = num_blocks
            self.block_size = block_size
            self.free_blocks = set(range(num_blocks))
            self.block_tables: Dict[str, List[int]] = {}  # seq_id -> block_ids
        
        def get_required_blocks(self, seq_len: int) -> int:
            return (seq_len + self.block_size - 1) // self.block_size
        
        def can_allocate(self, seq_id: str, seq_len: int) -> bool:
            required = self.get_required_blocks(seq_len)
            existing = len(self.block_tables.get(seq_id, []))
            need = required - existing
            return len(self.free_blocks) >= need
        
        def allocate(self, seq_id: str, seq_len: int):
            required = self.get_required_blocks(seq_len)
            
            if seq_id not in self.block_tables:
                self.block_tables[seq_id] = []
            
            while len(self.block_tables[seq_id]) < required:
                if not self.free_blocks:
                    raise RuntimeError("Out of memory!")
                block_id = self.free_blocks.pop()
                self.block_tables[seq_id].append(block_id)
        
        def free(self, seq_id: str):
            if seq_id in self.block_tables:
                for block_id in self.block_tables[seq_id]:
                    self.free_blocks.add(block_id)
                del self.block_tables[seq_id]
        
        def get_block_table(self, seq_id: str) -> List[int]:
            return self.block_tables.get(seq_id, [])
        
        def status(self) -> str:
            return f"Free: {len(self.free_blocks)}/{self.num_blocks}"
    
    # 演示
    print("\nBlock Manager 演示:")
    
    bm = SimpleBlockManager(num_blocks=8, block_size=4)
    print(f"初始状态: {bm.status()}")
    
    # 分配
    print("\n--- 分配阶段 ---")
    
    # 序列 1: 10 tokens -> 3 blocks
    seq_len_1 = 10
    print(f"\n序列 1 (长度={seq_len_1}):")
    print(f"  需要块数: {bm.get_required_blocks(seq_len_1)}")
    print(f"  可分配: {bm.can_allocate('seq1', seq_len_1)}")
    bm.allocate('seq1', seq_len_1)
    print(f"  Block table: {bm.get_block_table('seq1')}")
    print(f"  状态: {bm.status()}")
    
    # 序列 2: 7 tokens -> 2 blocks
    seq_len_2 = 7
    print(f"\n序列 2 (长度={seq_len_2}):")
    bm.allocate('seq2', seq_len_2)
    print(f"  Block table: {bm.get_block_table('seq2')}")
    print(f"  状态: {bm.status()}")
    
    # 序列 1 增长
    print("\n--- 增长阶段 ---")
    new_len_1 = 14  # 需要 4 blocks
    print(f"\n序列 1 增长到 {new_len_1} tokens:")
    print(f"  需要块数: {bm.get_required_blocks(new_len_1)}")
    bm.allocate('seq1', new_len_1)
    print(f"  Block table: {bm.get_block_table('seq1')}")
    print(f"  状态: {bm.status()}")
    
    # 序列 3: 无法分配
    seq_len_3 = 20  # 需要 5 blocks
    print(f"\n序列 3 (长度={seq_len_3}):")
    print(f"  需要块数: {bm.get_required_blocks(seq_len_3)}")
    print(f"  可分配: {bm.can_allocate('seq3', seq_len_3)}")
    print("  (内存不足!)")
    
    # 释放
    print("\n--- 释放阶段 ---")
    print("\n释放序列 1:")
    bm.free('seq1')
    print(f"  状态: {bm.status()}")
    
    print("\n现在可以分配序列 3:")
    print(f"  可分配: {bm.can_allocate('seq3', seq_len_3)}")
    bm.allocate('seq3', seq_len_3)
    print(f"  Block table: {bm.get_block_table('seq3')}")
    print(f"  状态: {bm.status()}")
    
    print("\n✓ Block Manager 演示完成!")


def section_5_end_to_end():
    """第五节: 端到端推理示例"""
    print("\n" + "=" * 60)
    print("第五节: 端到端推理示例")
    print("=" * 60)
    
    print("""
    完整推理系统的组件交互
    ────────────────────
    
    ┌─────────────────────────────────────────────────────────────┐
    │                       LLM Engine                             │
    ├─────────────────────────────────────────────────────────────┤
    │                                                             │
    │  add_request(prompt)                                        │
    │       ↓                                                     │
    │  ┌─────────────┐     ┌───────────────┐                     │
    │  │  Tokenizer  │ ──→ │   Scheduler   │                     │
    │  └─────────────┘     └───────────────┘                     │
    │                            ↓                                │
    │                      ┌───────────────┐                     │
    │                      │ Block Manager │                     │
    │                      └───────────────┘                     │
    │                            ↓                                │
    │  step() ──→ ┌───────────────────────────┐                  │
    │             │    Model + KV Cache       │                  │
    │             └───────────────────────────┘                  │
    │                            ↓                                │
    │             ┌───────────────────────────┐                  │
    │             │         Sampler           │                  │
    │             └───────────────────────────┘                  │
    │                            ↓                                │
    │             更新序列，返回 RequestOutput                    │
    │                                                             │
    └─────────────────────────────────────────────────────────────┘
    
    使用 vLLM Lite:
    ─────────────
    
    ```python
    from vllm_lite import LLM, SamplingParams
    
    # 创建引擎
    llm = LLM(model="gpt2")
    
    # 设置采样参数
    params = SamplingParams(
        temperature=0.8,
        top_p=0.95,
        max_tokens=100,
    )
    
    # 生成
    outputs = llm.generate(["Hello, world!"], params)
    print(outputs[0].outputs[0].text)
    ```
    """)
    
    # 模拟完整流程
    print("\n模拟完整推理流程:")
    
    @dataclass
    class Token:
        id: int
        text: str
    
    # 模拟 tokenizer
    vocab = {
        "hello": 1, "world": 2, "i": 3, "am": 4, "a": 5, 
        "model": 6, "!": 7, ".": 8, "language": 9
    }
    id_to_token = {v: k for k, v in vocab.items()}
    id_to_token[0] = "<eos>"
    
    def tokenize(text: str) -> List[int]:
        return [vocab.get(w.lower(), 0) for w in text.split()]
    
    def detokenize(ids: List[int]) -> str:
        return " ".join([id_to_token.get(i, "<unk>") for i in ids])
    
    print("\n1. Tokenization")
    prompt = "Hello world"
    prompt_tokens = tokenize(prompt)
    print(f"   '{prompt}' -> {prompt_tokens}")
    
    print("\n2. 创建请求并加入调度器")
    print(f"   Request created: prompt_len={len(prompt_tokens)}")
    
    print("\n3. 调度器调度")
    print("   - 检查内存: OK")
    print("   - 分配 blocks: 1 block")
    print("   - 加入 running queue")
    
    print("\n4. Prefill 阶段")
    print(f"   - 输入: {prompt_tokens}")
    print("   - 执行 model.forward()")
    print("   - 填充 KV Cache")
    
    # 模拟生成
    generated = []
    for i in range(5):
        # 模拟采样
        new_token = (i + 3) % 10
        generated.append(new_token)
        
        print(f"\n5.{i+1}. Decode step {i+1}")
        print(f"     - Input: {[generated[-1]]}")
        print(f"     - 更新 KV Cache: 长度 = {len(prompt_tokens) + len(generated)}")
        print(f"     - Sampled: {new_token} ('{id_to_token.get(new_token, '<unk>')}')")
        
        if new_token == 0:  # EOS
            print("     - 遇到 EOS, 停止生成")
            break
    
    print("\n6. 完成")
    output_text = detokenize(generated)
    print(f"   - 输出 tokens: {generated}")
    print(f"   - 输出文本: '{output_text}'")
    print("   - 释放内存")
    
    print("\n✓ 端到端推理演示完成!")


def main():
    """运行所有教程章节"""
    print("🚀 完整推理流程教程")
    print("=" * 60)
    
    section_1_inference_overview()
    section_2_prefill_decode_detail()
    section_3_scheduler()
    section_4_memory_management()
    section_5_end_to_end()
    
    print("\n" + "=" * 60)
    print("✅ 教程完成!")
    print("=" * 60)
    print("""
    📚 关键收获:
    
    1. LLM 推理分为 Prefill 和 Decode 两阶段
    2. 调度器管理请求队列和资源分配
    3. Block Manager 高效管理 KV Cache 内存
    4. Continuous Batching 提高 GPU 利用率
    5. 所有组件协同工作完成高效推理
    
    📚 相关教程:
    - 07_kv_cache.py: KV Cache 原理与实现
    - 09_continuous_batching.py: Continuous Batching 详解
    - 06_triton_paged_attention.py: PagedAttention 实现
    """)


if __name__ == "__main__":
    main()
