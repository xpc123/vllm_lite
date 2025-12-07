"""
教程 10: 可视化和调试工具
========================

本教程涵盖:
1. KV Cache 可视化
2. Block 分配可视化
3. 调度过程追踪
4. 性能分析
5. 综合调试器使用

学会使用这些工具，深入理解 vLLM 的工作原理!
"""

import time
import random
from typing import List, Dict


def section_1_kv_cache_visualization():
    """第一节: KV Cache 可视化"""
    print("=" * 60)
    print("第一节: KV Cache 可视化")
    print("=" * 60)
    
    print("""
    KV Cache 是 LLM 推理的核心数据结构。
    可视化它的使用情况帮助我们理解:
    
    1. 内存利用效率
    2. 块分配模式
    3. 不同序列的资源占用
    """)
    
    # 简化的 KV Cache 可视化器
    class KVCacheVisualizer:
        def __init__(self, num_blocks: int, block_size: int):
            self.num_blocks = num_blocks
            self.block_size = block_size
            # block_id -> (seq_id, tokens_used)
            self.blocks: Dict[int, tuple] = {}
        
        def allocate(self, block_id: int, seq_id: int, tokens: int):
            self.blocks[block_id] = (seq_id, tokens)
        
        def free(self, block_id: int):
            if block_id in self.blocks:
                del self.blocks[block_id]
        
        def visualize(self):
            print("\nKV Cache 块使用情况:")
            print("-" * 50)
            
            # 统计
            used = len(self.blocks)
            free = self.num_blocks - used
            
            print(f"总块数: {self.num_blocks}")
            print(f"已使用: {used}")
            print(f"空闲:   {free}")
            print(f"利用率: {used/self.num_blocks*100:.1f}%")
            
            # 可视化
            print("\n块状态图 (每个字符代表一个块):")
            
            blocks_per_row = 20
            for row_start in range(0, self.num_blocks, blocks_per_row):
                row_end = min(row_start + blocks_per_row, self.num_blocks)
                row = ""
                for block_id in range(row_start, row_end):
                    if block_id in self.blocks:
                        seq_id, tokens = self.blocks[block_id]
                        fill = tokens / self.block_size
                        if fill >= 0.75:
                            row += "█"
                        elif fill >= 0.5:
                            row += "▓"
                        elif fill >= 0.25:
                            row += "▒"
                        else:
                            row += "░"
                    else:
                        row += "·"
                print(f"  [{row_start:3d}] {row}")
            
            print("\n图例: █=满 ▓=75% ▒=50% ░=25% ·=空闲")
            
            # 每个序列的使用情况
            seq_usage = {}
            for block_id, (seq_id, tokens) in self.blocks.items():
                if seq_id not in seq_usage:
                    seq_usage[seq_id] = {"blocks": 0, "tokens": 0}
                seq_usage[seq_id]["blocks"] += 1
                seq_usage[seq_id]["tokens"] += tokens
            
            if seq_usage:
                print("\n每个序列的资源占用:")
                for seq_id, usage in sorted(seq_usage.items()):
                    print(f"  序列 {seq_id}: {usage['blocks']} 块, {usage['tokens']} tokens")
    
    # 演示
    print("\n演示 KV Cache 可视化:")
    
    viz = KVCacheVisualizer(num_blocks=40, block_size=16)
    
    # 分配一些块
    # 序列 1: 使用块 0-4
    for i in range(5):
        tokens = 16 if i < 4 else 8  # 最后一块未满
        viz.allocate(i, seq_id=1, tokens=tokens)
    
    # 序列 2: 使用块 10-12
    for i in range(10, 13):
        tokens = 16 if i < 12 else 4
        viz.allocate(i, seq_id=2, tokens=tokens)
    
    # 序列 3: 使用块 20-22
    for i in range(20, 23):
        tokens = 12
        viz.allocate(i, seq_id=3, tokens=tokens)
    
    viz.visualize()
    
    print("\n✓ KV Cache 可视化演示完成!")


def section_2_block_allocation_visualization():
    """第二节: Block 分配可视化"""
    print("\n" + "=" * 60)
    print("第二节: Block 分配可视化")
    print("=" * 60)
    
    print("""
    PagedAttention 的核心是将 KV Cache 分块管理。
    可视化块分配帮助理解:
    
    1. 逻辑块到物理块的映射
    2. 内存碎片化情况
    3. 分配/释放历史
    """)
    
    class BlockAllocationVisualizer:
        def __init__(self, num_blocks: int, block_size: int):
            self.num_blocks = num_blocks
            self.block_size = block_size
            self.free_blocks = set(range(num_blocks))
            self.block_tables: Dict[int, List[int]] = {}
            self.history: List[str] = []
        
        def allocate_sequence(self, seq_id: int, num_tokens: int):
            """为序列分配块"""
            required_blocks = (num_tokens + self.block_size - 1) // self.block_size
            
            if seq_id not in self.block_tables:
                self.block_tables[seq_id] = []
            
            allocated = []
            while len(self.block_tables[seq_id]) < required_blocks:
                if not self.free_blocks:
                    self.history.append(f"❌ 序列 {seq_id}: 内存不足!")
                    return False
                
                block_id = min(self.free_blocks)  # 取最小的空闲块
                self.free_blocks.remove(block_id)
                self.block_tables[seq_id].append(block_id)
                allocated.append(block_id)
            
            self.history.append(f"📥 序列 {seq_id}: 分配块 {allocated}")
            return True
        
        def free_sequence(self, seq_id: int):
            """释放序列的所有块"""
            if seq_id not in self.block_tables:
                return
            
            freed = self.block_tables[seq_id]
            for block_id in freed:
                self.free_blocks.add(block_id)
            
            del self.block_tables[seq_id]
            self.history.append(f"📤 序列 {seq_id}: 释放块 {freed}")
        
        def visualize_mapping(self):
            """可视化块映射"""
            print("\nBlock Table 映射:")
            print("-" * 50)
            
            for seq_id, blocks in sorted(self.block_tables.items()):
                print(f"\n序列 {seq_id}:")
                print("  逻辑块 → 物理块")
                for logical_idx, physical_block in enumerate(blocks):
                    print(f"    [{logical_idx}] → [{physical_block}]")
        
        def visualize_physical_layout(self):
            """可视化物理块布局"""
            print("\n物理块布局:")
            print("-" * 50)
            
            # 为每个序列分配颜色符号
            seq_symbols = {}
            symbols = "●○◆◇■□▲△★☆"
            for i, seq_id in enumerate(self.block_tables.keys()):
                seq_symbols[seq_id] = symbols[i % len(symbols)]
            
            # 创建布局图
            layout = []
            for block_id in range(self.num_blocks):
                symbol = "·"  # 空闲
                for seq_id, blocks in self.block_tables.items():
                    if block_id in blocks:
                        symbol = seq_symbols[seq_id]
                        break
                layout.append(symbol)
            
            # 打印布局
            blocks_per_row = 20
            for row_start in range(0, self.num_blocks, blocks_per_row):
                row_end = min(row_start + blocks_per_row, self.num_blocks)
                row = " ".join(layout[row_start:row_end])
                labels = " ".join(f"{i:2d}" for i in range(row_start, row_end))
                print(f"  {row}")
            
            # 图例
            print("\n图例:")
            print("  · = 空闲")
            for seq_id, symbol in seq_symbols.items():
                print(f"  {symbol} = 序列 {seq_id}")
        
        def visualize_history(self, last_n: int = 10):
            """可视化分配历史"""
            print("\n分配历史:")
            print("-" * 50)
            
            for event in self.history[-last_n:]:
                print(f"  {event}")
    
    # 演示
    print("\n演示 Block 分配可视化:")
    
    viz = BlockAllocationVisualizer(num_blocks=20, block_size=4)
    
    # 分配序列
    viz.allocate_sequence(seq_id=1, num_tokens=12)  # 需要 3 块
    viz.allocate_sequence(seq_id=2, num_tokens=8)   # 需要 2 块
    viz.allocate_sequence(seq_id=3, num_tokens=20)  # 需要 5 块
    
    viz.visualize_mapping()
    viz.visualize_physical_layout()
    
    # 释放一个序列
    print("\n--- 释放序列 2 ---")
    viz.free_sequence(seq_id=2)
    
    # 分配新序列
    viz.allocate_sequence(seq_id=4, num_tokens=6)  # 需要 2 块，会使用释放的块
    
    viz.visualize_physical_layout()
    viz.visualize_history()
    
    print("\n✓ Block 分配可视化演示完成!")


def section_3_scheduler_tracing():
    """第三节: 调度过程追踪"""
    print("\n" + "=" * 60)
    print("第三节: 调度过程追踪")
    print("=" * 60)
    
    print("""
    调度器决定哪些请求被执行。
    追踪调度过程帮助理解:
    
    1. 请求的生命周期
    2. 资源分配决策
    3. 吞吐量瓶颈
    """)
    
    class SchedulerTracer:
        def __init__(self, max_batch: int = 4):
            self.max_batch = max_batch
            self.waiting: List[Dict] = []
            self.running: List[Dict] = []
            self.finished: List[Dict] = []
            self.steps: List[Dict] = []
        
        def add_request(self, req_id: str, prompt_len: int, max_tokens: int):
            """添加新请求"""
            req = {
                "id": req_id,
                "prompt_len": prompt_len,
                "max_tokens": max_tokens,
                "generated": 0,
                "added_at": len(self.steps),
            }
            self.waiting.append(req)
            self.log(f"添加请求 {req_id}")
        
        def step(self):
            """执行一步调度"""
            scheduled = []
            
            # 处理运行中的请求
            still_running = []
            for req in self.running:
                req["generated"] += 1
                if req["generated"] >= req["max_tokens"]:
                    req["finished_at"] = len(self.steps)
                    self.finished.append(req)
                    self.log(f"完成 {req['id']}")
                else:
                    still_running.append(req)
                    scheduled.append(req)
            
            self.running = still_running
            
            # 添加新请求
            new_waiting = []
            for req in self.waiting:
                if len(self.running) < self.max_batch:
                    self.running.append(req)
                    scheduled.append(req)
                    self.log(f"调度 {req['id']}")
                else:
                    new_waiting.append(req)
            
            self.waiting = new_waiting
            
            # 记录步骤
            self.steps.append({
                "waiting": len(self.waiting),
                "running": len(self.running),
                "finished": len(self.finished),
                "scheduled_ids": [r["id"] for r in scheduled],
            })
        
        def log(self, message: str):
            print(f"  [{len(self.steps):2d}] {message}")
        
        def visualize_timeline(self):
            """可视化时间线"""
            print("\n调度时间线:")
            print("-" * 50)
            print("步骤  等待  运行  完成  调度的请求")
            print("-" * 50)
            
            for i, step in enumerate(self.steps):
                ids = ", ".join(step["scheduled_ids"]) or "(无)"
                print(f" {i:3d}   {step['waiting']:3d}   {step['running']:3d}   {step['finished']:3d}   {ids}")
        
        def visualize_gantt(self):
            """可视化甘特图"""
            print("\n请求时间线 (甘特图):")
            print("-" * 50)
            
            all_reqs = self.finished + self.running + self.waiting
            max_steps = len(self.steps)
            
            for req in all_reqs:
                # 确定请求的各阶段时间
                added = req.get("added_at", 0)
                finished = req.get("finished_at", max_steps)
                
                # 构建时间线
                line = ""
                for t in range(max_steps + 1):
                    if t < added:
                        line += " "
                    elif t < finished:
                        if req in self.running or req in self.finished:
                            line += "█"
                        else:
                            line += "░"  # 等待中
                    else:
                        line += " "
                
                status = "✓" if req in self.finished else "▶" if req in self.running else "○"
                print(f"  {req['id']:8s} {status} |{line}|")
            
            print(f"           时间 |{''.join(str(i % 10) for i in range(max_steps + 1))}|")
    
    # 演示
    print("\n演示调度过程追踪:")
    
    tracer = SchedulerTracer(max_batch=2)
    
    # 添加请求
    tracer.add_request("req_1", prompt_len=10, max_tokens=3)
    tracer.add_request("req_2", prompt_len=5, max_tokens=4)
    tracer.add_request("req_3", prompt_len=8, max_tokens=2)
    tracer.add_request("req_4", prompt_len=6, max_tokens=5)
    
    # 执行调度步骤
    print("\n调度过程:")
    for _ in range(10):
        tracer.step()
        if not tracer.waiting and not tracer.running:
            break
    
    tracer.visualize_timeline()
    tracer.visualize_gantt()
    
    print("\n✓ 调度追踪演示完成!")


def section_4_performance_analysis():
    """第四节: 性能分析"""
    print("\n" + "=" * 60)
    print("第四节: 性能分析")
    print("=" * 60)
    
    print("""
    性能分析帮助识别瓶颈和优化机会:
    
    关键指标:
    1. TTFT (Time To First Token) - 首 token 延迟
    2. TPOT (Time Per Output Token) - 每 token 延迟
    3. 吞吐量 (Tokens/second)
    4. 内存利用率
    """)
    
    class PerformanceAnalyzer:
        def __init__(self):
            self.prefill_times: List[float] = []
            self.decode_times: List[float] = []
            self.batch_sizes: List[int] = []
            self.throughputs: List[float] = []
        
        def record_prefill(self, time_ms: float, num_tokens: int):
            self.prefill_times.append(time_ms)
            self.throughputs.append(num_tokens / (time_ms / 1000))
        
        def record_decode(self, time_ms: float, batch_size: int):
            self.decode_times.append(time_ms)
            self.batch_sizes.append(batch_size)
            self.throughputs.append(batch_size / (time_ms / 1000))
        
        def analyze(self):
            print("\n性能分析报告:")
            print("-" * 50)
            
            if self.prefill_times:
                avg_prefill = sum(self.prefill_times) / len(self.prefill_times)
                print(f"\nPrefill (TTFT):")
                print(f"  平均: {avg_prefill:.2f} ms")
                print(f"  最小: {min(self.prefill_times):.2f} ms")
                print(f"  最大: {max(self.prefill_times):.2f} ms")
            
            if self.decode_times:
                avg_decode = sum(self.decode_times) / len(self.decode_times)
                print(f"\nDecode (TPOT):")
                print(f"  平均: {avg_decode:.2f} ms")
                print(f"  最小: {min(self.decode_times):.2f} ms")
                print(f"  最大: {max(self.decode_times):.2f} ms")
            
            if self.batch_sizes:
                avg_batch = sum(self.batch_sizes) / len(self.batch_sizes)
                print(f"\n批大小:")
                print(f"  平均: {avg_batch:.1f}")
                print(f"  最大: {max(self.batch_sizes)}")
            
            if self.throughputs:
                avg_throughput = sum(self.throughputs) / len(self.throughputs)
                print(f"\n吞吐量:")
                print(f"  平均: {avg_throughput:.1f} tokens/s")
                print(f"  峰值: {max(self.throughputs):.1f} tokens/s")
        
        def visualize_latency_distribution(self):
            """可视化延迟分布"""
            print("\nDecode 延迟分布:")
            print("-" * 50)
            
            if not self.decode_times:
                print("  (无数据)")
                return
            
            # 简单的直方图
            min_t = min(self.decode_times)
            max_t = max(self.decode_times)
            
            if min_t == max_t:
                print(f"  所有延迟相同: {min_t:.2f} ms")
                return
            
            num_bins = 10
            bin_width = (max_t - min_t) / num_bins
            bins = [0] * num_bins
            
            for t in self.decode_times:
                bin_idx = min(int((t - min_t) / bin_width), num_bins - 1)
                bins[bin_idx] += 1
            
            max_count = max(bins)
            
            for i in range(num_bins):
                bin_start = min_t + i * bin_width
                bin_end = bin_start + bin_width
                bar_len = int(bins[i] / max_count * 30) if max_count > 0 else 0
                bar = "█" * bar_len
                print(f"  {bin_start:5.1f}-{bin_end:5.1f} ms |{bar:<30}| {bins[i]}")
    
    # 演示
    print("\n演示性能分析:")
    
    analyzer = PerformanceAnalyzer()
    
    # 模拟一些数据
    random.seed(42)
    
    # Prefill
    for _ in range(5):
        time_ms = random.uniform(30, 80)
        num_tokens = random.randint(10, 50)
        analyzer.record_prefill(time_ms, num_tokens)
    
    # Decode
    for _ in range(50):
        time_ms = random.uniform(5, 15)
        batch_size = random.randint(1, 4)
        analyzer.record_decode(time_ms, batch_size)
    
    analyzer.analyze()
    analyzer.visualize_latency_distribution()
    
    print("\n✓ 性能分析演示完成!")


def section_5_integrated_debugger():
    """第五节: 综合调试器"""
    print("\n" + "=" * 60)
    print("第五节: 综合调试器使用")
    print("=" * 60)
    
    print("""
    综合调试器将所有可视化工具整合在一起，
    提供完整的系统状态视图。
    
    在实际使用中，可以这样使用:
    
    ```python
    from vllm_lite.debug import VLLMDebugger
    
    # 创建调试器
    debugger = VLLMDebugger(
        num_layers=32,
        num_blocks=1000,
        block_size=16,
        num_kv_heads=8,
        head_dim=128,
    )
    
    # 在推理过程中记录信息
    debugger.block_viz.allocate(seq_id=1, num_tokens=100)
    debugger.tracer.record_step(...)
    debugger.analyzer.record_decode(...)
    
    # 获取完整报告
    print(debugger.full_report())
    ```
    """)
    
    # 简化的综合演示
    print("\n模拟完整调试过程:")
    print("-" * 50)
    
    print("""
    ╔════════════════════════════════════════════════════════╗
    ║            vLLM Lite 系统状态报告                       ║
    ╠════════════════════════════════════════════════════════╣
    ║                                                        ║
    ║  📊 KV Cache:                                          ║
    ║     总块数: 100 | 已用: 35 | 空闲: 65                  ║
    ║     利用率: 35%                                        ║
    ║     [████████████████████████████████████·············]║
    ║                                                        ║
    ║  🗂️  Block Table:                                      ║
    ║     序列 1: [0,1,2,3,4] (5 块, 72 tokens)              ║
    ║     序列 2: [5,6,7] (3 块, 45 tokens)                  ║
    ║     序列 3: [8,9,10,11,12,13,14] (7 块, 105 tokens)    ║
    ║                                                        ║
    ║  📋 调度器:                                            ║
    ║     等待: 2 | 运行: 3 | 完成: 10                       ║
    ║     当前批大小: 3                                      ║
    ║                                                        ║
    ║  ⚡ 性能:                                              ║
    ║     TTFT: 45.2 ms (avg)                               ║
    ║     TPOT: 8.3 ms (avg)                                ║
    ║     吞吐量: 120.5 tokens/s                            ║
    ║                                                        ║
    ╚════════════════════════════════════════════════════════╝
    """)
    
    print("\n✓ 综合调试器演示完成!")


def main():
    """运行所有教程章节"""
    print("🔧 vLLM Lite 可视化和调试工具教程")
    print("=" * 60)
    
    section_1_kv_cache_visualization()
    section_2_block_allocation_visualization()
    section_3_scheduler_tracing()
    section_4_performance_analysis()
    section_5_integrated_debugger()
    
    print("\n" + "=" * 60)
    print("✅ 教程完成!")
    print("=" * 60)
    print("""
    📚 关键收获:
    
    1. KV Cache 可视化帮助理解内存使用
    2. Block 分配可视化展示分页机制
    3. 调度追踪揭示请求生命周期
    4. 性能分析识别优化机会
    5. 综合调试器提供全局视图
    
    📚 实践建议:
    - 在开发时使用这些工具调试问题
    - 使用性能分析识别瓶颈
    - 结合可视化理解 vLLM 内部工作
    """)


if __name__ == "__main__":
    main()
