"""
vLLM Lite 调试工具
=================

提供丰富的可视化和调试功能，帮助理解 vLLM 的内部工作原理。

功能:
- KV Cache 使用情况可视化
- Block 分配状态可视化
- 调度队列状态可视化
- 推理过程追踪
- 性能分析

使用示例:

```python
from vllm_lite.debug import VLLMDebugger

# 创建调试器
debugger = VLLMDebugger()

# 获取完整报告
print(debugger.full_report())
```
"""

from vllm_lite.debug import (
    KVCacheVisualizer,
    BlockAllocationVisualizer,
    SchedulerVisualizer,
    InferenceTracer,
    PerformanceAnalyzer,
    VLLMDebugger,
)

__all__ = [
    "KVCacheVisualizer",
    "BlockAllocationVisualizer",
    "SchedulerVisualizer",
    "InferenceTracer",
    "PerformanceAnalyzer",
    "VLLMDebugger",
]
