"""
Core 模块
=========

包含 vLLM Lite 的核心推理引擎组件:
- sequence: 序列和请求管理
- scheduler: 请求调度器
- llm_engine: 原版推理引擎
- llm_engine_lite: 简化推理引擎 (推荐用于教学)

核心概念:
---------
1. Sequence: 单个生成序列，包含 prompt 和生成的 tokens
2. SequenceGroup: 一组相关的序列 (用于 beam search 等)
3. Scheduler: 调度器，决定哪些请求执行
4. LLMEngine: 推理引擎，协调所有组件

使用示例:
---------
    from vllm_lite.core import Sequence, SequenceGroup, SequenceStatus
    
    # 创建序列
    seq = Sequence(
        seq_id=1,
        prompt="Hello",
        prompt_token_ids=[1, 2, 3],
        block_size=16,
    )
    
    # 检查状态
    if seq.status == SequenceStatus.RUNNING:
        print("Sequence is running")
"""

from vllm_lite.core.sequence import (
    Sequence,
    SequenceGroup,
    SequenceStatus,
    SequenceOutput,
    RequestOutput,
    SequenceData,
)

from vllm_lite.core.scheduler import Scheduler

# 尝试导入引擎 (可能依赖其他模块)
try:
    from vllm_lite.core.llm_engine import LLMEngine
    from vllm_lite.core.llm_engine_lite import LLMEngineLite, SimplifiedScheduler
    _ENGINE_AVAILABLE = True
except ImportError:
    _ENGINE_AVAILABLE = False
    LLMEngine = None
    LLMEngineLite = None
    SimplifiedScheduler = None

__all__ = [
    # 序列相关
    "Sequence",
    "SequenceGroup",
    "SequenceStatus",
    "SequenceOutput",
    "RequestOutput",
    "SequenceData",
    
    # 调度器
    "Scheduler",
    
    # 引擎 (如果可用)
    "LLMEngine",
    "LLMEngineLite",
    "SimplifiedScheduler",
]
