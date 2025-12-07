# -*- coding: utf-8 -*-
"""
vLLM Lite - 轻量级教学版大模型推理引擎
=====================================

这是一个专为教学和学习设计的轻量级实现，保留了 vLLM 的核心机制:

核心特性:
- PagedAttention: KV Cache 的分页管理，提升内存利用率
- Continuous Batching: 动态批处理，提升吞吐量
- 高效调度器: 请求调度和序列管理

教学特性:
- 详细的中英文注释
- 完整的教程系统 (tutorials/)
- 可视化调试工具 (debug/)
- 简化的代码结构

快速开始:

    from vllm_lite import LLM, SamplingParams
    
    llm = LLM(model="gpt2")
    params = SamplingParams(temperature=0.8, max_tokens=100)
    outputs = llm.generate(["Hello, world!"], params)
    print(outputs[0].outputs[0].text)

更多信息请参阅 README.md 和 tutorials/README.md
"""

__version__ = "0.1.0"
__author__ = "vLLM Lite Team"

# 核心类
from vllm_lite.llm import LLM
from vllm_lite.sampling.params import SamplingParams
from vllm_lite.core.sequence import (
    Sequence,
    SequenceGroup,
    SequenceOutput,
    RequestOutput,
    SequenceStatus,
)

# 配置类
from vllm_lite.config import (
    ModelConfig,
    CacheConfig,
    SchedulerConfig,
    DeviceConfig,
)

# 调试工具 (可选导入)
try:
    from vllm_lite.debug import VLLMDebugger
    _DEBUG_AVAILABLE = True
except ImportError:
    _DEBUG_AVAILABLE = False
    VLLMDebugger = None

__all__ = [
    # 版本信息
    "__version__",
    
    # 核心类
    "LLM",
    "SamplingParams",
    
    # 序列相关
    "Sequence",
    "SequenceGroup",
    "SequenceOutput",
    "RequestOutput",
    "SequenceStatus",
    
    # 配置类
    "ModelConfig",
    "CacheConfig",
    "SchedulerConfig",
    "DeviceConfig",
    
    # 调试工具
    "VLLMDebugger",
]


def get_version() -> str:
    """返回版本号"""
    return __version__


def is_debug_available() -> bool:
    """检查调试工具是否可用"""
    return _DEBUG_AVAILABLE


def list_supported_models() -> list:
    """列出支持的模型"""
    return [
        "gpt2",
        "gpt2-medium",
        "gpt2-large",
        "gpt2-xl",
        # 如果有更多模型，在这里添加
    ]
