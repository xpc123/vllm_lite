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
        model_name: 模型名称或路径
        dtype: 模型数据类型 (float16, bfloat16, float32)
        max_model_len: 最大序列长度
        trust_remote_code: 是否信任远程代码
        hidden_size: 隐藏层维度
        num_attention_heads: 注意力头数
        num_hidden_layers: 隐藏层数
        num_key_value_heads: KV 头数,用于 GQA/MQA
        vocab_size: 词表大小
    """
    model_name: str
    dtype: str = "float16"
    max_model_len: Optional[int] = None
    trust_remote_code: bool = False
    
    # 模型架构参数 (从 HuggingFace config 加载或使用默认值)
    hidden_size: int = 768
    num_attention_heads: int = 12
    num_hidden_layers: int = 12
    num_key_value_heads: Optional[int] = None  # 用于 GQA, 默认等于 num_attention_heads
    vocab_size: int = 50257
    
    def __post_init__(self):
        # 验证 dtype
        if self.dtype not in ["float16", "bfloat16", "float32", "auto"]:
            self.dtype = "float16"
        
        # GQA: 如果未指定 KV 头数，默认等于注意力头数
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
    
    @property
    def head_size(self) -> int:
        """每个注意力头的维度"""
        return self.hidden_size // self.num_attention_heads
    
    @property
    def num_layers(self) -> int:
        """层数别名"""
        return self.num_hidden_layers
    
    @property
    def num_kv_heads(self) -> int:
        """KV 头数别名"""
        return self.num_key_value_heads
    
    def update_from_hf_config(self, hf_config):
        """从 HuggingFace 配置更新模型参数"""
        if hasattr(hf_config, 'hidden_size'):
            self.hidden_size = hf_config.hidden_size
        if hasattr(hf_config, 'num_attention_heads'):
            self.num_attention_heads = hf_config.num_attention_heads
        if hasattr(hf_config, 'num_hidden_layers'):
            self.num_hidden_layers = hf_config.num_hidden_layers
        if hasattr(hf_config, 'num_key_value_heads'):
            self.num_key_value_heads = hf_config.num_key_value_heads
        else:
            self.num_key_value_heads = self.num_attention_heads
        if hasattr(hf_config, 'vocab_size'):
            self.vocab_size = hf_config.vocab_size
        if hasattr(hf_config, 'max_position_embeddings') and self.max_model_len is None:
            self.max_model_len = hf_config.max_position_embeddings


@dataclass
class CacheConfig:
    """KV Cache 配置。
    
    Attributes:
        block_size: 每个内存块的大小(tokens数量),通常是16或32
        num_gpu_blocks: GPU上的物理块数量
        num_cpu_blocks: CPU上的物理块数量(用于offloading)
        gpu_memory_utilization: GPU 内存使用率
    """
    block_size: int = 16
    num_gpu_blocks: Optional[int] = None
    num_cpu_blocks: int = 0
    gpu_memory_utilization: float = 0.9
    
    def __post_init__(self):
        if self.block_size not in [8, 16, 32, 64]:
            raise ValueError(
                f"block_size must be 8, 16, 32, or 64, got {self.block_size}"
            )
        if not 0.0 < self.gpu_memory_utilization <= 1.0:
            raise ValueError(
                f"gpu_memory_utilization must be in (0, 1], got {self.gpu_memory_utilization}"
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
            import warnings
            warnings.warn("CUDA is not available, falling back to CPU")
            self.device = "cpu"
        
    @property
    def device_str(self) -> str:
        """返回完整的设备字符串,如 'cuda:0'"""
        if self.device == "cuda":
            return f"cuda:{self.device_id}"
        return "cpu"
    
    def get_torch_device(self) -> torch.device:
        """返回 torch.device 对象"""
        return torch.device(self.device_str)
