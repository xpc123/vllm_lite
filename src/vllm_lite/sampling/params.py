"""
采样参数模块

定义生成文本时的采样策略和参数。
"""
from dataclasses import dataclass
from typing import Optional, List


@dataclass
class SamplingParams:
    """采样参数配置。
    
    控制文本生成的各种策略,包括:
    - 温度采样
    - Top-K 采样
    - Top-P (nucleus) 采样
    - 长度限制
    - 停止条件
    
    Attributes:
        temperature: 温度参数,越高越随机 (0.0 表示greedy)
        top_p: Nucleus采样阈值 (0.0-1.0)
        top_k: Top-K采样,只从概率最高的k个token中选择
        max_tokens: 最大生成token数
        min_tokens: 最小生成token数
        stop: 停止字符串列表
        stop_token_ids: 停止token ID列表
        presence_penalty: 出现惩罚 [-2.0, 2.0]
        frequency_penalty: 频率惩罚 [-2.0, 2.0]
        repetition_penalty: 重复惩罚 (1.0 表示无惩罚)
        
    Example:
        >>> # Greedy decoding
        >>> params = SamplingParams(temperature=0.0)
        
        >>> # Creative sampling
        >>> params = SamplingParams(
        ...     temperature=0.8,
        ...     top_p=0.95,
        ...     top_k=50
        ... )
        
        >>> # Controlled generation
        >>> params = SamplingParams(
        ...     max_tokens=100,
        ...     stop=["\\n\\n", "END"]
        ... )
    """
    
    # 采样策略
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1  # -1 表示不使用top_k
    
    # 长度控制
    max_tokens: int = 16
    min_tokens: int = 0
    
    # 停止条件
    stop: Optional[List[str]] = None
    stop_token_ids: Optional[List[int]] = None
    
    # 惩罚参数
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0
    
    # 其他
    ignore_eos: bool = False  # 是否忽略EOS token
    
    def __post_init__(self):
        """验证参数合法性。"""
        # 温度验证
        if self.temperature < 0.0:
            raise ValueError(
                f"temperature must be >= 0.0, got {self.temperature}"
            )
        
        # Top-P验证
        if not 0.0 <= self.top_p <= 1.0:
            raise ValueError(
                f"top_p must be in [0.0, 1.0], got {self.top_p}"
            )
        
        # Top-K验证
        if self.top_k < -1 or self.top_k == 0:
            raise ValueError(
                f"top_k must be -1 (disabled) or > 0, got {self.top_k}"
            )
        
        # 长度验证
        if self.max_tokens < 1:
            raise ValueError(
                f"max_tokens must be >= 1, got {self.max_tokens}"
            )
        
        if self.min_tokens < 0:
            raise ValueError(
                f"min_tokens must be >= 0, got {self.min_tokens}"
            )
        
        if self.min_tokens > self.max_tokens:
            raise ValueError(
                f"min_tokens ({self.min_tokens}) > max_tokens ({self.max_tokens})"
            )
        
        # 惩罚验证
        if not -2.0 <= self.presence_penalty <= 2.0:
            raise ValueError(
                f"presence_penalty must be in [-2.0, 2.0], got {self.presence_penalty}"
            )
        
        if not -2.0 <= self.frequency_penalty <= 2.0:
            raise ValueError(
                f"frequency_penalty must be in [-2.0, 2.0], got {self.frequency_penalty}"
            )
        
        if self.repetition_penalty <= 0.0:
            raise ValueError(
                f"repetition_penalty must be > 0.0, got {self.repetition_penalty}"
            )
        
        # 停止条件
        if self.stop is None:
            self.stop = []
        if self.stop_token_ids is None:
            self.stop_token_ids = []
    
    @property
    def use_greedy(self) -> bool:
        """是否使用greedy decoding。"""
        return self.temperature == 0.0
    
    def __repr__(self) -> str:
        if self.use_greedy:
            return f"SamplingParams(greedy, max_tokens={self.max_tokens})"
        return (
            f"SamplingParams(temperature={self.temperature}, "
            f"top_p={self.top_p}, top_k={self.top_k}, "
            f"max_tokens={self.max_tokens})"
        )
