"""
vLLM Lite - 轻量级教学版大模型推理引擎

这是一个专为教学和学习设计的轻量级实现,保留了 vLLM 的核心机制:
- PagedAttention: KV Cache 的分页管理
- Continuous Batching: 动态批处理
- 高效调度器: 请求调度和序列管理
"""

__version__ = "0.1.0"

from vllm_lite.llm import LLM
from vllm_lite.sampling.params import SamplingParams
from vllm_lite.core.sequence import SequenceOutput

__all__ = [
    "LLM",
    "SamplingParams",
    "SequenceOutput",
]
