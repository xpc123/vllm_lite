"""
配置管理模块

定义了 vLLM Lite 的各种配置参数。
"""
from dataclasses import dataclass
from typing import Optional
import torch


@dataclass
class ModelConfig:
    """模型配置。
    
    Attributes:
        model: 模型名称或路径
        dtype: 模型数据类型 (float16, bfloat16, float32)
        max_model_len: 最大序列长度
        trust_remote_code: 是否信任远程代码
        hidden_size: 隐藏层维度 (从模型自动获取)
        num_attention_heads: 注意力头数 (从模型自动获取)
        num_hidden_layers: 隐藏层数 (从模型自动获取)
        num_key_value_heads: KV 头数,用于 GQA/MQA (从模型自动获取)
    """
    model: str
    dtype: str = "float16"
    max_model_len: Optional[int] = None
    trust_remote_code: bool = False
    
    # Model architecture (populated from HF config)
    hidden_size: Optional[int] = None
    num_attention_heads: Optional[int] = None
    num_hidden_layers: Optional[int] = None
    num_key_value_heads: Optional[int] = None
    
    def __post_init__(self):
        # Keep dtype as string for easier handling
        if self.dtype not in ["float16", "bfloat16", "float32", "auto"]:
            self.dtype = "float16"


@dataclass
class CacheConfig:
    """KV Cache 配置。
    
    Attributes:
        block_size: 每个内存块的大小(tokens数量),通常是16或32
        num_gpu_blocks: GPU上的物理块数量
        num_cpu_blocks: CPU上的物理块数量(用于offloading)
        swap_space_gb: CPU交换空间大小(GB)
    """
    block_size: int = 16
    num_gpu_blocks: Optional[int] = None
    num_cpu_blocks: int = 0
    swap_space_gb: float = 4.0
    
    def __post_init__(self):
        if self.block_size not in [8, 16, 32, 64]:
            raise ValueError(
                f"block_size must be 8, 16, 32, or 64, got {self.block_size}"
            )


@dataclass
class SchedulerConfig:
    """调度器配置。
    
    Attributes:
        max_num_seqs: 最大并发序列数
        max_num_batched_tokens: 单批次最大token数
        max_paddings: 最大padding比例
    """
    max_num_seqs: int = 256
    max_num_batched_tokens: int = 2048
    max_paddings: float = 0.5
    
    def __post_init__(self):
        if self.max_num_seqs <= 0:
            raise ValueError(
                f"max_num_seqs must be > 0, got {self.max_num_seqs}"
            )
        if self.max_num_batched_tokens <= 0:
            raise ValueError(
                f"max_num_batched_tokens must be > 0, got {self.max_num_batched_tokens}"
            )


@dataclass
class DeviceConfig:
    """设备配置。
    
    Attributes:
        device: 设备类型 ("cuda", "cpu")
        device_id: 设备ID
    """
    device: str = "cuda"
    device_id: int = 0
    
    def __post_init__(self):
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        
    @property
    def device_str(self) -> str:
        """返回完整的设备字符串,如 'cuda:0'"""
        if self.device == "cuda":
            return f"cuda:{self.device_id}"
        return "cpu"
