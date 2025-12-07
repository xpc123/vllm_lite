"""
vLLM Lite 可视化和调试工具
==========================

提供以下可视化功能:
1. KV Cache 使用情况
2. Block 分配状态
3. 调度队列状态
4. 推理过程追踪
5. 性能分析

这些工具帮助理解 vLLM 的内部工作原理。
"""

import time
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import deque
import math


# =============================================================================
# 1. KV Cache 可视化器
# =============================================================================

class KVCacheVisualizer:
    """KV Cache 使用情况可视化"""
    
    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
    ):
        self.num_layers = num_layers
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        
        # 跟踪块使用情况
        self.block_usage: Dict[int, Dict] = {}  # block_id -> info
        
    def allocate_block(self, block_id: int, seq_id: int, layer_idx: int = 0):
        """记录块分配"""
        self.block_usage[block_id] = {
            "seq_id": seq_id,
            "allocated_at": time.time(),
            "tokens_used": 0,
        }
    
    def update_block_usage(self, block_id: int, tokens_used: int):
        """更新块使用的 token 数"""
        if block_id in self.block_usage:
            self.block_usage[block_id]["tokens_used"] = tokens_used
    
    def free_block(self, block_id: int):
        """记录块释放"""
        if block_id in self.block_usage:
            del self.block_usage[block_id]
    
    def visualize(self) -> str:
        """生成可视化字符串"""
        lines = []
        lines.append("=" * 60)
        lines.append("KV Cache Block 使用情况")
        lines.append("=" * 60)
        
        # 计算每块内存大小
        bytes_per_block = (
            2 *  # Key + Value
            self.num_kv_heads * 
            self.block_size * 
            self.head_dim * 
            2    # FP16
        )
        
        lines.append(f"配置:")
        lines.append(f"  - 总块数: {self.num_blocks}")
        lines.append(f"  - 块大小: {self.block_size} tokens")
        lines.append(f"  - 每块内存: {bytes_per_block / 1024:.2f} KB")
        lines.append(f"  - 已使用块: {len(self.block_usage)}")
        lines.append(f"  - 空闲块: {self.num_blocks - len(self.block_usage)}")
        lines.append("")
        
        # 块状态可视化
        lines.append("块状态 (█=已用, ░=空闲):")
        
        # 每行显示 20 个块
        blocks_per_row = 20
        for row_start in range(0, self.num_blocks, blocks_per_row):
            row_end = min(row_start + blocks_per_row, self.num_blocks)
            row = ""
            for block_id in range(row_start, row_end):
                if block_id in self.block_usage:
                    usage = self.block_usage[block_id]
                    fill_ratio = usage["tokens_used"] / self.block_size
                    if fill_ratio > 0.8:
                        row += "█"
                    elif fill_ratio > 0.5:
                        row += "▓"
                    elif fill_ratio > 0:
                        row += "▒"
                    else:
                        row += "░"
                else:
                    row += "░"
            lines.append(f"  [{row_start:3d}-{row_end-1:3d}] {row}")
        
        lines.append("")
        lines.append("图例: █=满, ▓=高, ▒=低, ░=空闲")
        
        # 内存使用统计
        used_memory = len(self.block_usage) * bytes_per_block
        total_memory = self.num_blocks * bytes_per_block
        utilization = len(self.block_usage) / self.num_blocks * 100 if self.num_blocks > 0 else 0
        
        lines.append("")
        lines.append("内存统计:")
        lines.append(f"  - 已用内存: {used_memory / 1024 / 1024:.2f} MB")
        lines.append(f"  - 总内存: {total_memory / 1024 / 1024:.2f} MB")
        lines.append(f"  - 利用率: {utilization:.1f}%")
        
        return "\n".join(lines)


# =============================================================================
# 2. Block 分配可视化器
# =============================================================================

class BlockAllocationVisualizer:
    """Block 分配过程可视化"""
    
    def __init__(self, num_blocks: int, block_size: int):
        self.num_blocks = num_blocks
        self.block_size = block_size
        
        # 块状态: None=空闲, (seq_id, logical_block_idx)=已分配
        self.blocks: Dict[int, Optional[Tuple[int, int]]] = {
            i: None for i in range(num_blocks)
        }
        
        # 序列的块表
        self.block_tables: Dict[int, List[int]] = {}
        
        # 分配历史
        self.history: List[Dict] = []
    
    def allocate(self, seq_id: int, num_tokens: int):
        """为序列分配块"""
        required_blocks = (num_tokens + self.block_size - 1) // self.block_size
        
        # 检查已有的块
        existing = len(self.block_tables.get(seq_id, []))
        need = required_blocks - existing
        
        if seq_id not in self.block_tables:
            self.block_tables[seq_id] = []
        
        allocated = []
        for _ in range(need):
            # 找一个空闲块
            for block_id, status in self.blocks.items():
                if status is None:
                    logical_idx = len(self.block_tables[seq_id])
                    self.blocks[block_id] = (seq_id, logical_idx)
                    self.block_tables[seq_id].append(block_id)
                    allocated.append(block_id)
                    break
        
        if allocated:
            self.history.append({
                "action": "allocate",
                "seq_id": seq_id,
                "blocks": allocated,
                "time": time.time(),
            })
        
        return allocated
    
    def free(self, seq_id: int):
        """释放序列的所有块"""
        if seq_id not in self.block_tables:
            return
        
        freed = self.block_tables[seq_id].copy()
        for block_id in freed:
            self.blocks[block_id] = None
        
        del self.block_tables[seq_id]
        
        self.history.append({
            "action": "free",
            "seq_id": seq_id,
            "blocks": freed,
            "time": time.time(),
        })
        
        return freed
    
    def visualize_mapping(self) -> str:
        """可视化逻辑块到物理块的映射"""
        lines = []
        lines.append("=" * 60)
        lines.append("Block Table 映射")
        lines.append("=" * 60)
        
        for seq_id, block_ids in self.block_tables.items():
            lines.append(f"\n序列 {seq_id}:")
            lines.append("  逻辑块 -> 物理块")
            for logical_idx, physical_block in enumerate(block_ids):
                lines.append(f"    [{logical_idx}] -> [{physical_block}]")
        
        if not self.block_tables:
            lines.append("  (无活跃序列)")
        
        return "\n".join(lines)
    
    def visualize_physical_layout(self) -> str:
        """可视化物理块布局"""
        lines = []
        lines.append("=" * 60)
        lines.append("物理块布局")
        lines.append("=" * 60)
        
        # 获取所有序列的颜色映射
        seq_ids = list(set(
            info[0] for info in self.blocks.values() if info is not None
        ))
        colors = "🟥🟧🟨🟩🟦🟪🟫⬛"
        seq_colors = {sid: colors[i % len(colors)] for i, sid in enumerate(seq_ids)}
        
        lines.append("")
        blocks_per_row = 10
        for row_start in range(0, self.num_blocks, blocks_per_row):
            row_end = min(row_start + blocks_per_row, self.num_blocks)
            row = ""
            for block_id in range(row_start, row_end):
                info = self.blocks[block_id]
                if info is None:
                    row += "⬜"
                else:
                    row += seq_colors.get(info[0], "⬛")
            
            # 添加块号标签
            labels = [f"{i:2d}" for i in range(row_start, row_end)]
            lines.append(f"  {row}  [{', '.join(labels)}]")
        
        # 图例
        lines.append("")
        lines.append("图例:")
        lines.append("  ⬜ = 空闲")
        for seq_id, color in seq_colors.items():
            lines.append(f"  {color} = 序列 {seq_id}")
        
        return "\n".join(lines)
    
    def visualize_history(self, last_n: int = 10) -> str:
        """可视化分配历史"""
        lines = []
        lines.append("=" * 60)
        lines.append("Block 分配历史")
        lines.append("=" * 60)
        
        history = self.history[-last_n:]
        
        for event in history:
            action = event["action"]
            seq_id = event["seq_id"]
            blocks = event["blocks"]
            
            if action == "allocate":
                lines.append(f"  📥 分配: 序列 {seq_id} <- 块 {blocks}")
            else:
                lines.append(f"  📤 释放: 序列 {seq_id} -> 块 {blocks}")
        
        if not history:
            lines.append("  (无历史记录)")
        
        return "\n".join(lines)


# =============================================================================
# 3. 调度队列可视化器
# =============================================================================

@dataclass
class SchedulerState:
    """调度器状态快照"""
    waiting_count: int = 0
    running_count: int = 0
    finished_count: int = 0
    waiting_seqs: List[Dict] = field(default_factory=list)
    running_seqs: List[Dict] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)


class SchedulerVisualizer:
    """调度队列可视化"""
    
    def __init__(self, max_history: int = 100):
        self.history: deque = deque(maxlen=max_history)
    
    def record_state(
        self,
        waiting: List[Any],
        running: List[Any],
        finished_count: int = 0,
    ):
        """记录调度器状态"""
        state = SchedulerState(
            waiting_count=len(waiting),
            running_count=len(running),
            finished_count=finished_count,
            waiting_seqs=[{"id": getattr(s, "request_id", str(i))} for i, s in enumerate(waiting)],
            running_seqs=[{"id": getattr(s, "request_id", str(i))} for i, s in enumerate(running)],
            timestamp=time.time(),
        )
        self.history.append(state)
    
    def visualize_current(self) -> str:
        """可视化当前状态"""
        if not self.history:
            return "无调度历史"
        
        state = self.history[-1]
        
        lines = []
        lines.append("=" * 60)
        lines.append("调度器状态")
        lines.append("=" * 60)
        
        # 队列状态图
        lines.append("")
        lines.append("队列状态:")
        lines.append(f"  等待中 (Waiting):  {state.waiting_count}")
        lines.append(f"  运行中 (Running):  {state.running_count}")
        lines.append(f"  已完成 (Finished): {state.finished_count}")
        
        # 可视化队列
        lines.append("")
        lines.append("等待队列:")
        if state.waiting_seqs:
            for seq in state.waiting_seqs[:5]:
                lines.append(f"    📋 {seq['id']}")
            if len(state.waiting_seqs) > 5:
                lines.append(f"    ... 还有 {len(state.waiting_seqs) - 5} 个")
        else:
            lines.append("    (空)")
        
        lines.append("")
        lines.append("运行队列:")
        if state.running_seqs:
            for seq in state.running_seqs[:5]:
                lines.append(f"    🚀 {seq['id']}")
            if len(state.running_seqs) > 5:
                lines.append(f"    ... 还有 {len(state.running_seqs) - 5} 个")
        else:
            lines.append("    (空)")
        
        return "\n".join(lines)
    
    def visualize_timeline(self, last_n: int = 20) -> str:
        """可视化时间线"""
        lines = []
        lines.append("=" * 60)
        lines.append("调度时间线")
        lines.append("=" * 60)
        
        history = list(self.history)[-last_n:]
        
        if not history:
            lines.append("  (无历史记录)")
            return "\n".join(lines)
        
        lines.append("")
        lines.append("  时间点   等待  运行  完成")
        lines.append("  " + "-" * 30)
        
        for i, state in enumerate(history):
            bar_waiting = "█" * min(state.waiting_count, 10)
            bar_running = "▓" * min(state.running_count, 10)
            lines.append(f"  {i:3d}      {state.waiting_count:3d}   {state.running_count:3d}   {state.finished_count:3d}")
        
        return "\n".join(lines)


# =============================================================================
# 4. 推理过程追踪器
# =============================================================================

@dataclass
class InferenceStep:
    """推理步骤记录"""
    step_id: int
    phase: str  # "prefill" or "decode"
    batch_size: int
    input_tokens: int
    output_tokens: int
    duration_ms: float
    memory_used_mb: float = 0
    tokens_generated: List[int] = field(default_factory=list)


class InferenceTracer:
    """推理过程追踪器"""
    
    def __init__(self):
        self.steps: List[InferenceStep] = []
        self.current_step = 0
        self.start_time: Optional[float] = None
    
    def start(self):
        """开始追踪"""
        self.start_time = time.time()
        self.steps = []
        self.current_step = 0
    
    def record_step(
        self,
        phase: str,
        batch_size: int,
        input_tokens: int,
        output_tokens: int,
        duration_ms: float,
        memory_used_mb: float = 0,
        tokens_generated: List[int] = None,
    ):
        """记录推理步骤"""
        step = InferenceStep(
            step_id=self.current_step,
            phase=phase,
            batch_size=batch_size,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            duration_ms=duration_ms,
            memory_used_mb=memory_used_mb,
            tokens_generated=tokens_generated or [],
        )
        self.steps.append(step)
        self.current_step += 1
    
    def get_summary(self) -> Dict:
        """获取推理摘要"""
        if not self.steps:
            return {}
        
        prefill_steps = [s for s in self.steps if s.phase == "prefill"]
        decode_steps = [s for s in self.steps if s.phase == "decode"]
        
        total_time = sum(s.duration_ms for s in self.steps)
        prefill_time = sum(s.duration_ms for s in prefill_steps)
        decode_time = sum(s.duration_ms for s in decode_steps)
        
        total_tokens_generated = sum(len(s.tokens_generated) for s in self.steps)
        
        return {
            "total_steps": len(self.steps),
            "prefill_steps": len(prefill_steps),
            "decode_steps": len(decode_steps),
            "total_time_ms": total_time,
            "prefill_time_ms": prefill_time,
            "decode_time_ms": decode_time,
            "total_tokens": total_tokens_generated,
            "tokens_per_second": total_tokens_generated / (total_time / 1000) if total_time > 0 else 0,
            "avg_decode_latency_ms": decode_time / len(decode_steps) if decode_steps else 0,
        }
    
    def visualize(self) -> str:
        """可视化推理过程"""
        lines = []
        lines.append("=" * 60)
        lines.append("推理过程追踪")
        lines.append("=" * 60)
        
        summary = self.get_summary()
        
        lines.append("")
        lines.append("摘要:")
        lines.append(f"  总步数: {summary.get('total_steps', 0)}")
        lines.append(f"  Prefill 步数: {summary.get('prefill_steps', 0)}")
        lines.append(f"  Decode 步数: {summary.get('decode_steps', 0)}")
        lines.append(f"  总时间: {summary.get('total_time_ms', 0):.2f} ms")
        lines.append(f"  生成 tokens: {summary.get('total_tokens', 0)}")
        lines.append(f"  吞吐量: {summary.get('tokens_per_second', 0):.2f} tokens/s")
        lines.append(f"  平均 decode 延迟: {summary.get('avg_decode_latency_ms', 0):.2f} ms")
        
        # 时间分布可视化
        lines.append("")
        lines.append("时间分布:")
        
        prefill_pct = summary.get('prefill_time_ms', 0) / summary.get('total_time_ms', 1) * 100
        decode_pct = 100 - prefill_pct
        
        prefill_bar = "█" * int(prefill_pct / 5)
        decode_bar = "▓" * int(decode_pct / 5)
        
        lines.append(f"  Prefill [{prefill_bar:<20}] {prefill_pct:.1f}%")
        lines.append(f"  Decode  [{decode_bar:<20}] {decode_pct:.1f}%")
        
        # 步骤详情
        lines.append("")
        lines.append("步骤详情 (前 10 步):")
        
        for step in self.steps[:10]:
            phase_icon = "📥" if step.phase == "prefill" else "🔄"
            lines.append(
                f"  {phase_icon} Step {step.step_id}: "
                f"batch={step.batch_size}, "
                f"in={step.input_tokens}, "
                f"out={step.output_tokens}, "
                f"time={step.duration_ms:.2f}ms"
            )
        
        if len(self.steps) > 10:
            lines.append(f"  ... 还有 {len(self.steps) - 10} 步")
        
        return "\n".join(lines)


# =============================================================================
# 5. 性能分析器
# =============================================================================

class PerformanceAnalyzer:
    """性能分析器"""
    
    def __init__(self):
        self.metrics: Dict[str, List[float]] = {
            "prefill_latency_ms": [],
            "decode_latency_ms": [],
            "batch_size": [],
            "throughput_tokens_per_sec": [],
            "memory_used_mb": [],
        }
    
    def record_prefill(self, latency_ms: float, num_tokens: int):
        """记录 prefill 指标"""
        self.metrics["prefill_latency_ms"].append(latency_ms)
        throughput = num_tokens / (latency_ms / 1000) if latency_ms > 0 else 0
        self.metrics["throughput_tokens_per_sec"].append(throughput)
    
    def record_decode(self, latency_ms: float, batch_size: int):
        """记录 decode 指标"""
        self.metrics["decode_latency_ms"].append(latency_ms)
        self.metrics["batch_size"].append(batch_size)
        throughput = batch_size / (latency_ms / 1000) if latency_ms > 0 else 0
        self.metrics["throughput_tokens_per_sec"].append(throughput)
    
    def record_memory(self, memory_mb: float):
        """记录内存使用"""
        self.metrics["memory_used_mb"].append(memory_mb)
    
    def get_statistics(self) -> Dict:
        """获取统计信息"""
        stats = {}
        for name, values in self.metrics.items():
            if values:
                stats[name] = {
                    "min": min(values),
                    "max": max(values),
                    "mean": sum(values) / len(values),
                    "count": len(values),
                }
        return stats
    
    def visualize(self) -> str:
        """可视化性能指标"""
        lines = []
        lines.append("=" * 60)
        lines.append("性能分析报告")
        lines.append("=" * 60)
        
        stats = self.get_statistics()
        
        if not stats:
            lines.append("  (无数据)")
            return "\n".join(lines)
        
        lines.append("")
        
        # Prefill 延迟
        if "prefill_latency_ms" in stats:
            s = stats["prefill_latency_ms"]
            lines.append("Prefill 延迟 (TTFT):")
            lines.append(f"  最小: {s['min']:.2f} ms")
            lines.append(f"  最大: {s['max']:.2f} ms")
            lines.append(f"  平均: {s['mean']:.2f} ms")
            lines.append("")
        
        # Decode 延迟
        if "decode_latency_ms" in stats:
            s = stats["decode_latency_ms"]
            lines.append("Decode 延迟 (TPOT):")
            lines.append(f"  最小: {s['min']:.2f} ms")
            lines.append(f"  最大: {s['max']:.2f} ms")
            lines.append(f"  平均: {s['mean']:.2f} ms")
            lines.append("")
        
        # 吞吐量
        if "throughput_tokens_per_sec" in stats:
            s = stats["throughput_tokens_per_sec"]
            lines.append("吞吐量:")
            lines.append(f"  最大: {s['max']:.2f} tokens/s")
            lines.append(f"  平均: {s['mean']:.2f} tokens/s")
            lines.append("")
        
        # 批大小
        if "batch_size" in stats:
            s = stats["batch_size"]
            lines.append("批大小:")
            lines.append(f"  最小: {s['min']:.0f}")
            lines.append(f"  最大: {s['max']:.0f}")
            lines.append(f"  平均: {s['mean']:.1f}")
        
        return "\n".join(lines)


# =============================================================================
# 6. 综合调试器
# =============================================================================

class VLLMDebugger:
    """vLLM Lite 综合调试器"""
    
    def __init__(
        self,
        num_layers: int = 12,
        num_blocks: int = 100,
        block_size: int = 16,
        num_kv_heads: int = 8,
        head_dim: int = 64,
    ):
        self.kv_cache_viz = KVCacheVisualizer(
            num_layers=num_layers,
            num_blocks=num_blocks,
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
        )
        
        self.block_viz = BlockAllocationVisualizer(
            num_blocks=num_blocks,
            block_size=block_size,
        )
        
        self.scheduler_viz = SchedulerVisualizer()
        
        self.tracer = InferenceTracer()
        
        self.analyzer = PerformanceAnalyzer()
    
    def full_report(self) -> str:
        """生成完整报告"""
        lines = []
        
        lines.append("╔" + "═" * 58 + "╗")
        lines.append("║" + " vLLM Lite 调试报告 ".center(58) + "║")
        lines.append("╚" + "═" * 58 + "╝")
        lines.append("")
        
        lines.append(self.kv_cache_viz.visualize())
        lines.append("")
        lines.append(self.block_viz.visualize_physical_layout())
        lines.append("")
        lines.append(self.block_viz.visualize_mapping())
        lines.append("")
        lines.append(self.scheduler_viz.visualize_current())
        lines.append("")
        lines.append(self.tracer.visualize())
        lines.append("")
        lines.append(self.analyzer.visualize())
        
        return "\n".join(lines)


# =============================================================================
# 演示
# =============================================================================

def demo():
    """演示调试工具"""
    print("🔧 vLLM Lite 调试工具演示")
    print("=" * 60)
    
    # 创建调试器
    debugger = VLLMDebugger(
        num_layers=4,
        num_blocks=32,
        block_size=4,
        num_kv_heads=4,
        head_dim=32,
    )
    
    # 模拟一些操作
    print("\n模拟推理过程...")
    
    # 分配块
    debugger.block_viz.allocate(seq_id=1, num_tokens=10)
    debugger.block_viz.allocate(seq_id=2, num_tokens=5)
    debugger.block_viz.allocate(seq_id=3, num_tokens=15)
    
    # 更新 KV cache
    for block_id in debugger.block_viz.block_tables.get(1, []):
        debugger.kv_cache_viz.allocate_block(block_id, seq_id=1)
        debugger.kv_cache_viz.update_block_usage(block_id, 4)
    
    for block_id in debugger.block_viz.block_tables.get(2, []):
        debugger.kv_cache_viz.allocate_block(block_id, seq_id=2)
        debugger.kv_cache_viz.update_block_usage(block_id, 3)
    
    for block_id in debugger.block_viz.block_tables.get(3, []):
        debugger.kv_cache_viz.allocate_block(block_id, seq_id=3)
        debugger.kv_cache_viz.update_block_usage(block_id, 4)
    
    # 记录调度器状态
    class MockSeq:
        def __init__(self, req_id):
            self.request_id = req_id
    
    debugger.scheduler_viz.record_state(
        waiting=[MockSeq("req_4"), MockSeq("req_5")],
        running=[MockSeq("req_1"), MockSeq("req_2"), MockSeq("req_3")],
        finished_count=2,
    )
    
    # 记录推理步骤
    debugger.tracer.start()
    debugger.tracer.record_step(
        phase="prefill",
        batch_size=3,
        input_tokens=30,
        output_tokens=3,
        duration_ms=45.5,
        tokens_generated=[100, 200, 300],
    )
    
    for i in range(5):
        debugger.tracer.record_step(
            phase="decode",
            batch_size=3,
            input_tokens=3,
            output_tokens=3,
            duration_ms=8.0 + i * 0.5,
            tokens_generated=[101 + i, 201 + i, 301 + i],
        )
    
    # 记录性能指标
    debugger.analyzer.record_prefill(45.5, 30)
    for i in range(5):
        debugger.analyzer.record_decode(8.0 + i * 0.5, 3)
    
    # 释放一个序列
    debugger.block_viz.free(seq_id=2)
    
    # 打印完整报告
    print("\n" + debugger.full_report())


if __name__ == "__main__":
    demo()
