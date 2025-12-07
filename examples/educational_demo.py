#!/usr/bin/env python3
"""
vLLM Lite 教学演示脚本
=====================

这个脚本演示 vLLM Lite 的核心功能，适合快速了解项目。

使用方法:
---------
    python examples/educational_demo.py

演示内容:
---------
1. PagedAttention 内存管理
2. Block 分配机制
3. 调度器工作原理
4. 完整推理流程（模拟）

注意: 此脚本不需要 GPU，使用模拟数据演示概念。
"""

import torch
import time
from typing import List, Dict, Optional
from dataclasses import dataclass
from enum import Enum
import random


# =============================================================================
# 第一部分: PagedAttention 演示
# =============================================================================

def demo_paged_attention():
    """演示 PagedAttention 的核心概念"""
    print("\n" + "=" * 60)
    print("🔷 第一部分: PagedAttention 内存管理演示")
    print("=" * 60)
    
    print("""
    PagedAttention 的核心思想:
    - 将 KV Cache 分成固定大小的块
    - 按需分配，避免预分配浪费
    - 支持非连续内存存储
    """)
    
    # 配置
    block_size = 4  # 每块 4 个 token
    num_blocks = 16  # 总共 16 个块
    
    print(f"\n配置: block_size={block_size}, num_blocks={num_blocks}")
    
    # 简化的块管理器
    class SimpleBlockManager:
        def __init__(self, num_blocks: int, block_size: int):
            self.num_blocks = num_blocks
            self.block_size = block_size
            self.free_blocks = set(range(num_blocks))
            self.block_tables: Dict[int, List[int]] = {}
        
        def allocate(self, seq_id: int, num_tokens: int) -> List[int]:
            """为序列分配块"""
            required_blocks = (num_tokens + self.block_size - 1) // self.block_size
            
            if seq_id not in self.block_tables:
                self.block_tables[seq_id] = []
            
            allocated = []
            while len(self.block_tables[seq_id]) < required_blocks:
                if not self.free_blocks:
                    raise RuntimeError("内存不足!")
                block_id = min(self.free_blocks)
                self.free_blocks.remove(block_id)
                self.block_tables[seq_id].append(block_id)
                allocated.append(block_id)
            
            return allocated
        
        def free(self, seq_id: int) -> List[int]:
            """释放序列的块"""
            if seq_id not in self.block_tables:
                return []
            
            freed = self.block_tables[seq_id].copy()
            for block_id in freed:
                self.free_blocks.add(block_id)
            del self.block_tables[seq_id]
            return freed
        
        def visualize(self):
            """可视化块状态"""
            layout = ['·'] * self.num_blocks
            symbols = ['●', '○', '◆', '◇', '■']
            
            for i, (seq_id, blocks) in enumerate(self.block_tables.items()):
                symbol = symbols[i % len(symbols)]
                for block_id in blocks:
                    layout[block_id] = symbol
            
            print("\n块布局: " + " ".join(layout))
            print(f"空闲块: {len(self.free_blocks)}/{self.num_blocks}")
            
            for seq_id, blocks in self.block_tables.items():
                print(f"  序列 {seq_id}: 块 {blocks}")
    
    manager = SimpleBlockManager(num_blocks, block_size)
    
    # 模拟分配
    print("\n--- 分配过程 ---")
    
    print("\n1. 序列 1 请求 10 tokens:")
    allocated = manager.allocate(seq_id=1, num_tokens=10)
    print(f"   分配了块: {allocated} (需要 3 块容纳 10 tokens)")
    manager.visualize()
    
    print("\n2. 序列 2 请求 6 tokens:")
    allocated = manager.allocate(seq_id=2, num_tokens=6)
    print(f"   分配了块: {allocated}")
    manager.visualize()
    
    print("\n3. 序列 1 增长到 15 tokens:")
    allocated = manager.allocate(seq_id=1, num_tokens=15)
    print(f"   新分配块: {allocated}")
    manager.visualize()
    
    print("\n4. 序列 1 完成，释放块:")
    freed = manager.free(seq_id=1)
    print(f"   释放了块: {freed}")
    manager.visualize()
    
    print("\n5. 序列 3 请求 8 tokens:")
    allocated = manager.allocate(seq_id=3, num_tokens=8)
    print(f"   分配了块: {allocated} (复用了之前释放的块!)")
    manager.visualize()
    
    print("\n✓ PagedAttention 演示完成!")


# =============================================================================
# 第二部分: 调度器演示
# =============================================================================

class RequestStatus(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass
class Request:
    id: str
    prompt_tokens: int
    max_output_tokens: int
    generated_tokens: int = 0
    status: RequestStatus = RequestStatus.WAITING


def demo_scheduler():
    """演示调度器的工作原理"""
    print("\n" + "=" * 60)
    print("🔷 第二部分: Continuous Batching 调度器演示")
    print("=" * 60)
    
    print("""
    Continuous Batching 的核心思想:
    - 动态调整批次大小
    - 完成的请求立即退出，新请求随时加入
    - 提高 GPU 利用率
    """)
    
    class SimpleScheduler:
        def __init__(self, max_batch_size: int = 3):
            self.max_batch_size = max_batch_size
            self.waiting: List[Request] = []
            self.running: List[Request] = []
            self.finished: List[Request] = []
        
        def add_request(self, req: Request):
            self.waiting.append(req)
            print(f"  📥 添加请求 {req.id} (prompt={req.prompt_tokens}, max_output={req.max_output_tokens})")
        
        def step(self) -> List[Request]:
            """执行一步调度"""
            scheduled = []
            
            # 处理运行中的请求
            still_running = []
            for req in self.running:
                req.generated_tokens += 1
                
                if req.generated_tokens >= req.max_output_tokens:
                    req.status = RequestStatus.FINISHED
                    self.finished.append(req)
                else:
                    still_running.append(req)
                    scheduled.append(req)
            
            self.running = still_running
            
            # 添加新请求
            new_waiting = []
            for req in self.waiting:
                if len(self.running) < self.max_batch_size:
                    req.status = RequestStatus.RUNNING
                    self.running.append(req)
                    scheduled.append(req)
                else:
                    new_waiting.append(req)
            
            self.waiting = new_waiting
            
            return scheduled
        
        def has_unfinished(self) -> bool:
            return len(self.waiting) > 0 or len(self.running) > 0
        
        def visualize(self):
            waiting_ids = [r.id for r in self.waiting]
            running_ids = [f"{r.id}({r.generated_tokens}/{r.max_output_tokens})" for r in self.running]
            finished_ids = [r.id for r in self.finished]
            
            print(f"  等待: {waiting_ids}")
            print(f"  运行: {running_ids}")
            print(f"  完成: {finished_ids}")
    
    scheduler = SimpleScheduler(max_batch_size=2)
    
    # 添加请求
    print("\n--- 添加请求 ---")
    scheduler.add_request(Request("R1", 10, 3))
    scheduler.add_request(Request("R2", 5, 4))
    scheduler.add_request(Request("R3", 8, 2))
    scheduler.add_request(Request("R4", 12, 3))
    
    # 调度循环
    print("\n--- 调度循环 ---")
    step = 0
    while scheduler.has_unfinished() and step < 15:
        step += 1
        print(f"\n步骤 {step}:")
        
        scheduled = scheduler.step()
        
        if scheduled:
            print(f"  调度: {[r.id for r in scheduled]}")
        
        scheduler.visualize()
        
        # 模拟新请求到达
        if step == 3:
            print("\n  ⚡ 新请求到达!")
            scheduler.add_request(Request("R5", 6, 2))
    
    print(f"\n完成! 共处理 {len(scheduler.finished)} 个请求")
    print("\n✓ 调度器演示完成!")


# =============================================================================
# 第三部分: 完整推理流程演示
# =============================================================================

def demo_inference_flow():
    """演示完整的推理流程"""
    print("\n" + "=" * 60)
    print("🔷 第三部分: 完整推理流程演示")
    print("=" * 60)
    
    print("""
    LLM 推理的两个阶段:
    - Prefill: 处理整个 prompt，填充 KV Cache
    - Decode: 逐个生成 token
    """)
    
    # 模拟推理
    class SimulatedLLM:
        def __init__(self, vocab_size: int = 100):
            self.vocab_size = vocab_size
            self.vocab = ["hello", "world", "I", "am", "a", "language", "model", 
                         "AI", "is", "amazing", ".", "!", "?", "the", "and"]
        
        def tokenize(self, text: str) -> List[int]:
            """简化的 tokenization"""
            return [hash(w) % self.vocab_size for w in text.split()]
        
        def detokenize(self, ids: List[int]) -> str:
            """简化的 detokenization"""
            return " ".join([self.vocab[i % len(self.vocab)] for i in ids])
        
        def forward(self, input_ids: List[int], is_prefill: bool) -> int:
            """模拟模型前向传播"""
            time.sleep(0.01 if is_prefill else 0.005)  # 模拟计算
            return random.choice(range(self.vocab_size))
    
    llm = SimulatedLLM()
    
    prompt = "Tell me about artificial intelligence"
    max_tokens = 10
    
    print(f"\n输入 prompt: \"{prompt}\"")
    print(f"最大生成 tokens: {max_tokens}")
    
    # Tokenize
    prompt_tokens = llm.tokenize(prompt)
    print(f"\nTokenization: {len(prompt_tokens)} tokens")
    
    # Prefill
    print("\n--- Prefill 阶段 ---")
    t0 = time.time()
    first_token = llm.forward(prompt_tokens, is_prefill=True)
    prefill_time = (time.time() - t0) * 1000
    
    print(f"  处理 {len(prompt_tokens)} prompt tokens")
    print(f"  KV Cache 填充完成")
    print(f"  生成第一个 token: {first_token}")
    print(f"  耗时: {prefill_time:.2f} ms (TTFT)")
    
    # Decode
    print("\n--- Decode 阶段 ---")
    generated = [first_token]
    
    for step in range(1, max_tokens):
        t0 = time.time()
        next_token = llm.forward([generated[-1]], is_prefill=False)
        decode_time = (time.time() - t0) * 1000
        
        generated.append(next_token)
        print(f"  Step {step}: token={next_token}, 耗时={decode_time:.2f} ms")
    
    # 结果
    output = llm.detokenize(generated)
    print(f"\n生成的文本: \"{output}\"")
    
    # 性能统计
    print("\n--- 性能统计 ---")
    print(f"  TTFT (首 token 延迟): {prefill_time:.2f} ms")
    print(f"  生成 tokens: {len(generated)}")
    
    print("\n✓ 推理流程演示完成!")


# =============================================================================
# 第四部分: 内存效率对比
# =============================================================================

def demo_memory_efficiency():
    """演示 PagedAttention 的内存效率优势"""
    print("\n" + "=" * 60)
    print("🔷 第四部分: 内存效率对比")
    print("=" * 60)
    
    # 配置
    max_seq_len = 2048
    block_size = 16
    num_seqs = 10
    
    # 模拟不同长度的序列
    actual_lengths = [random.randint(100, 1500) for _ in range(num_seqs)]
    
    print(f"\n场景: {num_seqs} 个序列，最大长度 {max_seq_len}")
    print(f"实际长度: {actual_lengths}")
    
    # 传统方法: 预分配
    traditional_memory = num_seqs * max_seq_len
    traditional_used = sum(actual_lengths)
    traditional_efficiency = traditional_used / traditional_memory * 100
    
    print(f"\n传统方法 (预分配):")
    print(f"  分配内存: {traditional_memory} 单位")
    print(f"  实际使用: {traditional_used} 单位")
    print(f"  利用率: {traditional_efficiency:.1f}%")
    
    # PagedAttention: 按需分配
    paged_memory = 0
    for length in actual_lengths:
        blocks_needed = (length + block_size - 1) // block_size
        paged_memory += blocks_needed * block_size
    
    paged_efficiency = sum(actual_lengths) / paged_memory * 100
    
    print(f"\nPagedAttention (按需分配):")
    print(f"  分配内存: {paged_memory} 单位")
    print(f"  实际使用: {sum(actual_lengths)} 单位")
    print(f"  利用率: {paged_efficiency:.1f}%")
    
    # 对比
    improvement = (1 - paged_memory / traditional_memory) * 100
    print(f"\n📊 对比:")
    print(f"  内存节省: {improvement:.1f}%")
    print(f"  利用率提升: {paged_efficiency - traditional_efficiency:.1f}%")
    
    # 可视化
    print("\n内存使用可视化:")
    print("\n传统方法:")
    for i, length in enumerate(actual_lengths[:5]):
        used = "█" * (length * 30 // max_seq_len)
        waste = "░" * (30 - len(used))
        print(f"  Seq {i}: [{used}{waste}] {length}/{max_seq_len}")
    
    print("\nPagedAttention:")
    for i, length in enumerate(actual_lengths[:5]):
        blocks = (length + block_size - 1) // block_size
        allocated = blocks * block_size
        used_ratio = length / allocated
        used = "█" * int(used_ratio * 30)
        partial = "▓" * (30 - len(used))
        print(f"  Seq {i}: [{used}{partial}] {length}/{allocated}")
    
    print("\n图例: █=已用 ░=浪费 ▓=块内碎片")
    
    print("\n✓ 内存效率对比演示完成!")


# =============================================================================
# 主程序
# =============================================================================

def main():
    """运行所有演示"""
    print("=" * 60)
    print("  vLLM Lite 教学演示")
    print("  " + "─" * 40)
    print("  学习 LLM 推理引擎的核心概念")
    print("=" * 60)
    
    print("""
    本演示包括:
    1. PagedAttention 内存管理
    2. Continuous Batching 调度
    3. 完整推理流程
    4. 内存效率对比
    
    让我们开始吧!
    """)
    
    input("按 Enter 继续...")
    
    demo_paged_attention()
    input("\n按 Enter 继续下一部分...")
    
    demo_scheduler()
    input("\n按 Enter 继续下一部分...")
    
    demo_inference_flow()
    input("\n按 Enter 继续下一部分...")
    
    demo_memory_efficiency()
    
    print("\n" + "=" * 60)
    print("🎉 所有演示完成!")
    print("=" * 60)
    print("""
    📚 下一步学习:
    
    1. 查看 tutorials/ 目录中的详细教程
    2. 阅读 docs/ 中的架构文档
    3. 尝试运行 examples/ 中的示例
    4. 阅读 src/vllm_lite/ 中的源代码
    
    Happy Learning! 🚀
    """)


if __name__ == "__main__":
    main()
