"""
教程 9: Continuous Batching (连续批处理)
======================================

本教程涵盖:
1. 传统静态批处理的问题
2. Continuous Batching 原理
3. 调度器实现
4. 请求队列管理
5. 与 PagedAttention 的配合

这是 vLLM 高吞吐量的另一个关键技术!
"""

import time
import random
from dataclasses import dataclass
from typing import List, Optional
from collections import deque
import threading


def section_1_static_batching_problem():
    """第一节: 传统静态批处理的问题"""
    print("=" * 60)
    print("第一节: 传统静态批处理的问题")
    print("=" * 60)
    
    print("""
    传统方法: 静态批处理 (Static Batching)
    ────────────────────────────────────
    
    收集 N 个请求，一起处理，等所有都完成才返回:
    
    时间 →
    ┌────────────────────────────────────────────────────────┐
    │ Req 1: [Prompt][████████████████████]                  │
    │ Req 2: [Prompt][████████]              <- 完成了，等待  │
    │ Req 3: [Prompt][████]                  <- 完成了，等待  │
    │ Req 4: [Prompt][████████████████████████████████████]  │
    └────────────────────────────────────────────────────────┘
                                             ↑ 所有请求完成时返回
    
    问题:
    1. 短请求等待长请求 (队头阻塞)
    2. 完成的请求占用资源
    3. 无法添加新请求
    4. 批次大小固定
    
    具体例子:
    - Req 2, 3 早就完成了，但必须等 Req 4
    - 这期间无法处理新请求
    - GPU 算力浪费
    """)
    
    # 模拟静态批处理
    print("\n模拟静态批处理:")
    
    requests = [
        {"id": 1, "prompt_len": 10, "output_len": 50},
        {"id": 2, "prompt_len": 15, "output_len": 20},
        {"id": 3, "prompt_len": 8, "output_len": 10},
        {"id": 4, "prompt_len": 12, "output_len": 100},
    ]
    
    # 静态批处理: 等待最长的请求
    max_output_len = max(r["output_len"] for r in requests)
    
    total_compute = 0
    wasted_compute = 0
    
    for step in range(max_output_len):
        active_requests = sum(1 for r in requests if step < r["output_len"])
        total_compute += len(requests)  # 分配给所有请求
        wasted_compute += len(requests) - active_requests  # 已完成的浪费了
    
    print(f"请求输出长度: {[r['output_len'] for r in requests]}")
    print(f"总步数: {max_output_len}")
    print(f"总计算量: {total_compute}")
    print(f"浪费计算量: {wasted_compute} ({wasted_compute/total_compute*100:.1f}%)")


def section_2_continuous_batching():
    """第二节: Continuous Batching 原理"""
    print("\n" + "=" * 60)
    print("第二节: Continuous Batching 原理")
    print("=" * 60)
    
    print("""
    Continuous Batching (连续批处理)
    ───────────────────────────────
    
    核心思想: 请求完成后立即移除，新请求立即加入
    
    时间 →
    ┌────────────────────────────────────────────────────────┐
    │ Req 1: [Prompt][████████████████████]                  │
    │ Req 2: [Prompt][████████] ← 完成，移除                  │
    │ Req 3: [Prompt][████] ← 完成，移除                      │
    │ Req 4: [Prompt][████████████████████████████████████]  │
    │ Req 5:         ↑ Req 3 完成后加入 [Prompt][███████]    │
    │ Req 6:               ↑ Req 2 完成后加入 [Prompt][████] │
    └────────────────────────────────────────────────────────┘
    
    优势:
    1. 无队头阻塞 - 完成就返回
    2. 高资源利用率 - 始终保持满载
    3. 低延迟 - 请求不用等待
    4. 高吞吐量 - 处理更多请求
    
    实现关键:
    1. 动态 batch - 大小随时变化
    2. 请求级别调度 - 而非 batch 级别
    3. 与 PagedAttention 配合 - 动态内存分配
    """)
    
    # 可视化对比
    print("\n静态 vs 连续批处理对比:")
    print("""
    静态批处理:
    ┌──────────────────────────────────────────┐
    │ Batch 1: [R1, R2, R3, R4] ───────────────│→ 返回
    │          等待最长的请求...                │
    │ Batch 2: [R5, R6, R7, R8] ───────────────│→ 返回
    └──────────────────────────────────────────┘
    
    连续批处理:
    ┌──────────────────────────────────────────┐
    │ Batch: [R1, R2, R3, R4]                  │
    │        [R1,     R3, R4, R5] R2完成,加R5  │
    │        [R1,         R4, R5, R6] R3完成   │
    │        [R1,         R4, R5, R6, R7]      │
    │        ...持续运行...                    │
    └──────────────────────────────────────────┘
    """)


def section_3_scheduler_implementation():
    """第三节: 调度器实现"""
    print("\n" + "=" * 60)
    print("第三节: 调度器实现")
    print("=" * 60)
    
    @dataclass
    class Request:
        """请求数据结构"""
        request_id: str
        prompt_len: int
        max_output_len: int
        current_output_len: int = 0
        status: str = "waiting"  # waiting, running, finished
        arrival_time: float = 0.0
        first_token_time: Optional[float] = None
        finish_time: Optional[float] = None
    
    class SimpleScheduler:
        """简化版调度器，演示 Continuous Batching"""
        
        def __init__(self, max_batch_size: int = 4, max_tokens_per_batch: int = 1000):
            self.max_batch_size = max_batch_size
            self.max_tokens_per_batch = max_tokens_per_batch
            
            # 三个队列
            self.waiting: deque = deque()  # 等待调度
            self.running: List[Request] = []  # 正在运行
            self.finished: List[Request] = []  # 已完成
        
        def add_request(self, request: Request):
            """添加新请求到等待队列"""
            request.arrival_time = time.time()
            self.waiting.append(request)
            print(f"  [+] 添加请求 {request.request_id} (prompt={request.prompt_len})")
        
        def schedule(self) -> List[Request]:
            """
            调度下一批要执行的请求
            
            返回: 要执行的请求列表
            """
            # 1. 检查运行中的请求是否完成
            still_running = []
            for req in self.running:
                if req.current_output_len >= req.max_output_len:
                    req.status = "finished"
                    req.finish_time = time.time()
                    self.finished.append(req)
                    print(f"  [✓] 请求 {req.request_id} 完成!")
                else:
                    still_running.append(req)
            self.running = still_running
            
            # 2. 从等待队列添加新请求
            while self.waiting and len(self.running) < self.max_batch_size:
                # 检查资源是否足够 (简化: 只检查 batch size)
                req = self.waiting.popleft()
                req.status = "running"
                req.first_token_time = time.time()
                self.running.append(req)
                print(f"  [→] 请求 {req.request_id} 开始执行")
            
            return self.running
        
        def step(self):
            """执行一步 (生成一个 token)"""
            for req in self.running:
                req.current_output_len += 1
        
        def has_unfinished(self) -> bool:
            """是否有未完成的请求"""
            return len(self.waiting) > 0 or len(self.running) > 0
        
        def get_stats(self):
            """获取统计信息"""
            if not self.finished:
                return None
            
            total_latency = 0
            total_ttft = 0  # Time to First Token
            
            for req in self.finished:
                total_latency += req.finish_time - req.arrival_time
                total_ttft += req.first_token_time - req.arrival_time
            
            n = len(self.finished)
            return {
                "completed": n,
                "avg_latency": total_latency / n,
                "avg_ttft": total_ttft / n,
            }
    
    # 演示调度过程
    print("\n演示 Continuous Batching 调度过程:")
    print("-" * 40)
    
    scheduler = SimpleScheduler(max_batch_size=3)
    
    # 初始请求
    requests = [
        Request("R1", prompt_len=10, max_output_len=5),
        Request("R2", prompt_len=15, max_output_len=3),
        Request("R3", prompt_len=8, max_output_len=8),
        Request("R4", prompt_len=12, max_output_len=2),
        Request("R5", prompt_len=20, max_output_len=6),
    ]
    
    # 添加初始请求
    print("\n添加请求:")
    for req in requests:
        scheduler.add_request(req)
    
    # 模拟执行
    print("\n执行过程:")
    step = 0
    while scheduler.has_unfinished():
        step += 1
        print(f"\n--- Step {step} ---")
        
        # 调度
        running = scheduler.schedule()
        running_ids = [r.request_id for r in running]
        print(f"  运行中: {running_ids}")
        
        # 执行一步
        scheduler.step()
        
        if step > 20:  # 安全退出
            break
    
    # 统计
    print("\n" + "-" * 40)
    stats = scheduler.get_stats()
    if stats:
        print(f"完成请求数: {stats['completed']}")
        print(f"平均延迟: {stats['avg_latency']*1000:.1f} ms")
        print(f"平均首 token 时间: {stats['avg_ttft']*1000:.1f} ms")


def section_4_queue_management():
    """第四节: 请求队列管理"""
    print("\n" + "=" * 60)
    print("第四节: 请求队列管理")
    print("=" * 60)
    
    print("""
    vLLM 的三个队列:
    
    ┌─────────────────────────────────────────────────────────┐
    │                      Scheduler                          │
    │  ┌──────────┐   ┌──────────┐   ┌──────────┐            │
    │  │ Waiting  │ → │ Running  │ → │ Finished │            │
    │  │  Queue   │   │  Queue   │   │  Queue   │            │
    │  └──────────┘   └──────────┘   └──────────┘            │
    │       ↑              ↓↑             ↓                   │
    │    新请求        ┌──────────┐    返回结果               │
    │                  │ Swapped  │                           │
    │                  │  Queue   │ ← 内存不足时暂存          │
    │                  └──────────┘                           │
    └─────────────────────────────────────────────────────────┘
    
    队列状态转换:
    
    1. Waiting → Running
       条件: 有空闲的 GPU 资源
       操作: 分配 KV Cache 块
    
    2. Running → Finished
       条件: 生成完成 (EOS 或达到长度限制)
       操作: 释放 KV Cache 块
    
    3. Running → Swapped (可选)
       条件: GPU 内存压力过大
       操作: 将 KV Cache 移动到 CPU
    
    4. Swapped → Running
       条件: GPU 内存释放
       操作: 将 KV Cache 从 CPU 移回 GPU
    """)
    
    print("""
    调度策略:
    
    1. FCFS (First Come First Served)
       - 简单公平
       - 可能导致短请求等待长请求
    
    2. Priority Scheduling
       - 根据请求优先级调度
       - 适合有 SLA 要求的场景
    
    3. Shortest Job First (近似)
       - 优先处理预计较短的请求
       - 需要预估输出长度
    
    vLLM 默认使用 FCFS，保证公平性
    """)


def section_5_integration_with_paged_attention():
    """第五节: 与 PagedAttention 的配合"""
    print("\n" + "=" * 60)
    print("第五节: 与 PagedAttention 的完美配合")
    print("=" * 60)
    
    print("""
    为什么 Continuous Batching 需要 PagedAttention?
    ─────────────────────────────────────────────
    
    问题: 动态 batch 需要动态内存管理
    
    传统内存管理:
    - 预分配固定大小
    - 无法处理动态进出的请求
    - 内存碎片严重
    
    PagedAttention 解决:
    - 按需分配内存块
    - 请求完成立即释放
    - 新请求立即可用释放的块
    
    配合流程:
    
    ```
    新请求到达
        ↓
    [Scheduler] 检查空闲块是否足够
        ↓
    [BlockManager] 分配初始块
        ↓
    [Running] 开始生成
        ↓
    每生成一个 token
        ↓
    [BlockManager] 需要时分配新块
        ↓
    请求完成
        ↓
    [BlockManager] 释放所有块
        ↓
    [Scheduler] 从等待队列添加新请求
    ```
    """)
    
    # 模拟配合过程
    print("\n模拟 Scheduler + BlockManager 配合:")
    print("-" * 40)
    
    class SimpleBlockManager:
        """简化版块管理器"""
        
        def __init__(self, num_blocks: int = 20, block_size: int = 4):
            self.num_blocks = num_blocks
            self.block_size = block_size
            self.free_blocks = set(range(num_blocks))
            self.allocations = {}  # request_id -> [block_ids]
        
        def can_allocate(self, num_tokens: int) -> bool:
            """检查是否有足够的块"""
            needed = (num_tokens + self.block_size - 1) // self.block_size
            return len(self.free_blocks) >= needed
        
        def allocate(self, request_id: str, num_tokens: int) -> List[int]:
            """分配块"""
            needed = (num_tokens + self.block_size - 1) // self.block_size
            
            if not self.can_allocate(num_tokens):
                raise RuntimeError("Not enough blocks")
            
            blocks = []
            for _ in range(needed):
                block_id = self.free_blocks.pop()
                blocks.append(block_id)
            
            self.allocations[request_id] = blocks
            return blocks
        
        def append_slot(self, request_id: str, new_token_count: int) -> Optional[int]:
            """检查是否需要新块"""
            current_blocks = self.allocations.get(request_id, [])
            current_capacity = len(current_blocks) * self.block_size
            
            if new_token_count > current_capacity:
                # 需要新块
                if not self.free_blocks:
                    return None
                new_block = self.free_blocks.pop()
                self.allocations[request_id].append(new_block)
                return new_block
            return -1  # 不需要新块
        
        def free(self, request_id: str):
            """释放请求的所有块"""
            if request_id in self.allocations:
                blocks = self.allocations.pop(request_id)
                self.free_blocks.update(blocks)
                return blocks
            return []
        
        def get_stats(self):
            return {
                "total_blocks": self.num_blocks,
                "free_blocks": len(self.free_blocks),
                "used_blocks": self.num_blocks - len(self.free_blocks),
            }
    
    # 模拟
    block_manager = SimpleBlockManager(num_blocks=10, block_size=4)
    
    print("\n初始状态:")
    print(f"  总块数: {block_manager.num_blocks}, 空闲: {len(block_manager.free_blocks)}")
    
    # 模拟请求生命周期
    requests = [
        ("R1", 5, 10),   # prompt=5, max_output=10
        ("R2", 8, 6),
        ("R3", 3, 15),
    ]
    
    print("\n分配过程:")
    for req_id, prompt_len, max_output in requests:
        if block_manager.can_allocate(prompt_len):
            blocks = block_manager.allocate(req_id, prompt_len)
            print(f"  {req_id}: 分配块 {blocks} (用于 {prompt_len} tokens)")
        else:
            print(f"  {req_id}: 内存不足，加入等待队列")
    
    print(f"\n当前状态: {block_manager.get_stats()}")
    
    # R2 完成
    print("\nR2 完成:")
    freed = block_manager.free("R2")
    print(f"  释放块: {freed}")
    print(f"  当前状态: {block_manager.get_stats()}")
    
    # 可以添加新请求了
    print("\n新请求 R4 可以使用释放的块:")
    if block_manager.can_allocate(6):
        blocks = block_manager.allocate("R4", 6)
        print(f"  R4: 分配块 {blocks}")
    
    print(f"\n最终状态: {block_manager.get_stats()}")


def main():
    """运行所有教程章节"""
    print("🚀 Continuous Batching 教程")
    print("=" * 60)
    
    section_1_static_batching_problem()
    section_2_continuous_batching()
    section_3_scheduler_implementation()
    section_4_queue_management()
    section_5_integration_with_paged_attention()
    
    print("\n" + "=" * 60)
    print("✅ 教程完成!")
    print("=" * 60)
    print("""
    📚 关键收获:
    
    1. 静态批处理有严重的资源浪费问题
    2. Continuous Batching 动态管理请求
    3. 请求完成立即返回，新请求立即加入
    4. 三个队列: Waiting, Running, Swapped
    5. 与 PagedAttention 配合实现动态内存管理
    
    📚 下一步学习:
    - 10_complete_inference.py: 完整推理流程
    """)


if __name__ == "__main__":
    main()
