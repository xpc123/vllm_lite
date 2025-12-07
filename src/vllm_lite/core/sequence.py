"""
序列管理模块

定义了推理过程中的序列(Sequence)相关数据结构。
序列代表一个生成请求,包含输入、输出、状态等信息。
"""
from typing import List, Optional, Dict
from enum import Enum
from dataclasses import dataclass, field
import time


class SequenceStatus(Enum):
    """序列状态枚举。"""
    WAITING = "waiting"        # 等待调度
    RUNNING = "running"        # 正在执行
    SWAPPED = "swapped"        # 已交换到CPU
    FINISHED_STOPPED = "finished_stopped"        # 正常完成
    FINISHED_LENGTH_CAPPED = "finished_length"   # 达到长度限制
    FINISHED_ABORTED = "finished_aborted"        # 被中止
    
    @staticmethod
    def is_finished(status: "SequenceStatus") -> bool:
        """判断序列是否已完成。"""
        return status in [
            SequenceStatus.FINISHED_STOPPED,
            SequenceStatus.FINISHED_LENGTH_CAPPED,
            SequenceStatus.FINISHED_ABORTED,
        ]


@dataclass
class SequenceData:
    """序列数据,包含输入和输出tokens。
    
    Attributes:
        prompt_token_ids: 输入token ID列表
        output_token_ids: 已生成的输出token ID列表
    """
    prompt_token_ids: List[int]
    output_token_ids: List[int] = field(default_factory=list)
    
    def __len__(self) -> int:
        """返回序列总长度(输入+输出)。"""
        return len(self.prompt_token_ids) + len(self.output_token_ids)
    
    def get_len(self) -> int:
        """返回序列总长度。"""
        return len(self)
    
    def get_prompt_len(self) -> int:
        """返回输入长度。"""
        return len(self.prompt_token_ids)
    
    def get_output_len(self) -> int:
        """返回输出长度。"""
        return len(self.output_token_ids)
    
    def get_token_ids(self) -> List[int]:
        """返回完整的token序列(输入+输出)。"""
        return self.prompt_token_ids + self.output_token_ids
    
    def get_last_token_id(self) -> int:
        """返回最后一个token ID。"""
        if self.output_token_ids:
            return self.output_token_ids[-1]
        return self.prompt_token_ids[-1]
    
    def append_token_id(self, token_id: int):
        """添加一个新生成的token。"""
        self.output_token_ids.append(token_id)


class Sequence:
    """表示一个生成请求的序列。
    
    包含序列的完整状态:数据、状态、物理块映射等。
    
    Attributes:
        seq_id: 序列唯一ID
        prompt: 原始输入文本
        data: 序列数据(token IDs)
        status: 当前状态
        block_table: 物理块映射表 [逻辑块ID -> 物理块ID]
    
    Example:
        >>> seq = Sequence(
        ...     seq_id=1,
        ...     prompt="Hello",
        ...     prompt_token_ids=[101, 2182]
        ... )
        >>> seq.append_token_id(2003)
        >>> print(seq.get_len())  # 3
    """
    
    def __init__(
        self,
        seq_id: int,
        prompt: str,
        prompt_token_ids: List[int],
        block_size: int = 16,
    ):
        """初始化序列。
        
        Args:
            seq_id: 序列唯一ID
            prompt: 原始输入文本
            prompt_token_ids: 输入token IDs
            block_size: 内存块大小
        """
        self.seq_id = seq_id
        self.prompt = prompt
        self.data = SequenceData(prompt_token_ids=prompt_token_ids)
        self.block_size = block_size
        
        self.status = SequenceStatus.WAITING
        self.block_table: List[int] = []  # 物理块ID列表
        
        # 时间戳
        self.arrival_time = time.time()
        self.last_update_time = self.arrival_time
        
    def __len__(self) -> int:
        return self.data.get_len()
    
    def __repr__(self) -> str:
        return (
            f"Sequence(seq_id={self.seq_id}, "
            f"status={self.status.value}, "
            f"len={len(self)})"
        )
    
    def get_len(self) -> int:
        """返回序列总长度。"""
        return self.data.get_len()
    
    def get_prompt_len(self) -> int:
        """返回输入长度。"""
        return self.data.get_prompt_len()
    
    def get_output_len(self) -> int:
        """返回输出长度。"""
        return self.data.get_output_len()
    
    def get_token_ids(self) -> List[int]:
        """返回完整token序列。"""
        return self.data.get_token_ids()
    
    def get_last_token_id(self) -> int:
        """返回最后一个token。"""
        return self.data.get_last_token_id()
    
    def append_token_id(self, token_id: int):
        """添加新生成的token。"""
        self.data.append_token_id(token_id)
        self.last_update_time = time.time()
    
    def get_num_blocks(self) -> int:
        """计算需要的物理块数量。
        
        Returns:
            所需物理块数量
            
        Example:
            如果序列长度为35,block_size为16,则需要3个块:
            - 块0: tokens 0-15
            - 块1: tokens 16-31
            - 块2: tokens 32-34
        """
        return (len(self) + self.block_size - 1) // self.block_size
    
    def is_finished(self) -> bool:
        """检查序列是否已完成。"""
        return SequenceStatus.is_finished(self.status)


class SequenceGroup:
    """序列组,包含一个或多个相关序列。
    
    在采样过程中,一个输入可能产生多个输出序列(如beam search)。
    SequenceGroup 将这些序列组织在一起。
    
    对于简单的greedy/sampling策略,每个组只有一个序列。
    
    Attributes:
        request_id: 请求唯一ID
        seqs: 序列列表
        sampling_params: 采样参数
    """
    
    def __init__(
        self,
        request_id: str,
        seqs: List[Sequence],
        sampling_params: "SamplingParams",  # type: ignore
        arrival_time: float,
    ):
        """初始化序列组。
        
        Args:
            request_id: 请求ID
            seqs: 序列列表
            sampling_params: 采样参数
            arrival_time: 到达时间
        """
        self.request_id = request_id
        self.seqs = seqs
        self.sampling_params = sampling_params
        self.arrival_time = arrival_time
        
        # 度量指标
        self.metrics = {
            "waiting_time": 0.0,
            "execution_time": 0.0,
            "num_tokens": 0,
        }
    
    def __repr__(self) -> str:
        return (
            f"SequenceGroup(request_id={self.request_id}, "
            f"num_seqs={len(self.seqs)})"
        )
    
    def get_seqs(self, status: Optional[SequenceStatus] = None) -> List[Sequence]:
        """获取指定状态的序列。
        
        Args:
            status: 如果指定,只返回该状态的序列
            
        Returns:
            序列列表
        """
        if status is None:
            return self.seqs
        return [seq for seq in self.seqs if seq.status == status]
    
    def num_seqs(self, status: Optional[SequenceStatus] = None) -> int:
        """返回序列数量。"""
        return len(self.get_seqs(status))
    
    def is_finished(self) -> bool:
        """检查组内所有序列是否都已完成。"""
        return all(seq.is_finished() for seq in self.seqs)


@dataclass
class SequenceOutput:
    """单个序列的输出结果。
    
    Attributes:
        seq_id: 序列ID
        text: 生成的文本 (可选，用于最终输出)
        token_ids: 生成的token IDs (可选)
        token_id: 单个采样的token ID (用于 sampler 输出)
        logprob: 该 token 的对数概率
        cumulative_logprob: 累积对数概率(可选)
        finish_reason: 完成原因
    """
    seq_id: int
    text: str = ""
    token_ids: Optional[List[int]] = None
    token_id: Optional[int] = None  # 用于 sampler 输出
    logprob: Optional[float] = None
    cumulative_logprob: Optional[float] = None
    finish_reason: Optional[str] = None


@dataclass
class RequestOutput:
    """请求的完整输出结果。
    
    Attributes:
        request_id: 请求ID
        prompt: 输入文本
        outputs: 所有序列的输出列表
        finished: 是否已完成
    """
    request_id: str
    prompt: str
    outputs: List[SequenceOutput]
    finished: bool
