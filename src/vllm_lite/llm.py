"""
LLM 主接口

这是 vLLM Lite 的对外 API,提供简单易用的文本生成接口。
"""
from typing import List, Union, Optional, Iterator
import time
import logging

from vllm_lite.config import (
    ModelConfig,
    CacheConfig,
    SchedulerConfig,
    DeviceConfig,
)
from vllm_lite.sampling.params import SamplingParams
from vllm_lite.core.sequence import (
    RequestOutput,
    SequenceOutput,
)

logger = logging.getLogger(__name__)


class LLM:
    """大语言模型推理接口。
    
    这是 vLLM Lite 的主要入口点,提供简单的文本生成API。
    
    Attributes:
        model: 模型名称或路径
        
    Example:
        >>> # 初始化模型
        >>> llm = LLM(model="gpt2")
        
        >>> # 生成文本
        >>> outputs = llm.generate(
        ...     "Hello, my name is",
        ...     SamplingParams(temperature=0.8, max_tokens=50)
        ... )
        >>> print(outputs[0].outputs[0].text)
        
        >>> # 流式生成
        >>> for output in llm.generate_stream(
        ...     "Once upon a time",
        ...     SamplingParams(max_tokens=100)
        ... ):
        ...     print(output.outputs[0].text, end="", flush=True)
    """
    
    def __init__(
        self,
        model: str,
        dtype: str = "float16",
        max_model_len: Optional[int] = None,
        block_size: int = 16,
        gpu_memory_utilization: float = 0.9,
        max_num_seqs: int = 256,
        trust_remote_code: bool = False,
        device: str = "auto",
    ):
        """初始化 LLM。
        
        Args:
            model: 模型名称(HuggingFace格式)或本地路径
            dtype: 数据类型 ("float16", "bfloat16", "float32")
            max_model_len: 最大序列长度(默认从模型配置读取)
            block_size: PagedAttention 块大小
            gpu_memory_utilization: GPU 内存使用率 (0.0-1.0)
            max_num_seqs: 最大并发序列数
            trust_remote_code: 是否信任远程代码
            device: 设备类型 ("auto", "cuda", "cpu")
            
        Example:
            >>> llm = LLM(
            ...     model="gpt2",
            ...     dtype="float16",
            ...     max_model_len=1024,
            ...     block_size=16
            ... )
        """
        self.model_name = model
        
        # 设备配置
        if device == "auto":
            device = "cuda" if self._is_cuda_available() else "cpu"
        
        self.device_config = DeviceConfig(device=device)
        
        # 模型配置
        self.model_config = ModelConfig(
            model_name=model,
            dtype=dtype,
            max_model_len=max_model_len,
            trust_remote_code=trust_remote_code,
        )
        
        # 缓存配置
        self.cache_config = CacheConfig(
            block_size=block_size,
            gpu_memory_utilization=gpu_memory_utilization,
        )
        
        # 调度器配置
        self.scheduler_config = SchedulerConfig(
            max_num_seqs=max_num_seqs,
        )
        
        # 初始化引擎和 tokenizer
        self._init_engine()
        
        logger.info(f"✓ Initialized vLLM Lite with model: {model}")
        logger.info(f"  - dtype: {dtype}")
        logger.info(f"  - device: {self.device_config.device_str}")
        logger.info(f"  - block_size: {block_size}")
    
    def _is_cuda_available(self) -> bool:
        """检查 CUDA 是否可用"""
        try:
            import torch
            return torch.cuda.is_available()
        except Exception:
            return False
    
    def _init_engine(self):
        """初始化推理引擎"""
        # 延迟导入避免循环依赖
        from vllm_lite.core.llm_engine import LLMEngineLite
        
        self.llm_engine = LLMEngineLite(
            model_config=self.model_config,
            cache_config=self.cache_config,
            scheduler_config=self.scheduler_config,
            device_config=self.device_config,
        )
        
        self.tokenizer = self.llm_engine.tokenizer
    
    def generate(
        self,
        prompts: Union[str, List[str]],
        sampling_params: Optional[SamplingParams] = None,
    ) -> List[RequestOutput]:
        """生成文本。
        
        Args:
            prompts: 单个或多个输入文本
            sampling_params: 采样参数
            
        Returns:
            生成结果列表
            
        Example:
            >>> llm = LLM("gpt2")
            >>> outputs = llm.generate(
            ...     ["Hello", "World"],
            ...     SamplingParams(temperature=0.8, max_tokens=20)
            ... )
            >>> for out in outputs:
            ...     print(out.outputs[0].text)
        """
        # 规范化输入
        if isinstance(prompts, str):
            prompts = [prompts]
        
        if sampling_params is None:
            sampling_params = SamplingParams()
        
        # 添加所有请求
        for i, prompt in enumerate(prompts):
            self.llm_engine.add_request(
                prompt=prompt,
                sampling_params=sampling_params,
                request_id=f"req-{i}-{time.time()}"
            )
        
        # 运行直到所有请求完成
        outputs = []
        while self.llm_engine.has_unfinished_requests():
            step_outputs = self.llm_engine.step()
            for output in step_outputs:
                if output.finished:
                    outputs.append(output)
        
        return outputs
    
    def generate_stream(
        self,
        prompt: str,
        sampling_params: Optional[SamplingParams] = None,
    ) -> Iterator[RequestOutput]:
        """流式生成文本。
        
        逐token返回生成结果,适合需要即时反馈的场景。
        
        Args:
            prompt: 输入文本
            sampling_params: 采样参数
            
        Yields:
            每次生成新token后的结果
            
        Example:
            >>> llm = LLM("gpt2")
            >>> for output in llm.generate_stream(
            ...     "Once upon a time",
            ...     SamplingParams(max_tokens=50)
            ... ):
            ...     print(output.outputs[0].text, end="", flush=True)
        """
        if sampling_params is None:
            sampling_params = SamplingParams()
        
        request_id = f"stream-{time.time()}"
        self.llm_engine.add_request(
            prompt=prompt,
            sampling_params=sampling_params,
            request_id=request_id,
        )
        
        # 逐步生成并返回
        while self.llm_engine.has_unfinished_requests():
            step_outputs = self.llm_engine.step()
            for output in step_outputs:
                if output.request_id == request_id:
                    yield output
                    if output.finished:
                        return
    
    def encode(self, text: str) -> List[int]:
        """将文本编码为 token IDs"""
        return self.tokenizer.encode(text)
    
    def decode(self, token_ids: List[int]) -> str:
        """将 token IDs 解码为文本"""
        return self.tokenizer.decode(token_ids)


# 便捷函数
def generate(
    model: str,
    prompts: Union[str, List[str]],
    sampling_params: Optional[SamplingParams] = None,
    **kwargs,
) -> List[RequestOutput]:
    """便捷的文本生成函数。
    
    自动创建 LLM 实例并生成文本。
    
    Args:
        model: 模型名称
        prompts: 输入文本
        sampling_params: 采样参数
        **kwargs: 传递给 LLM 的其他参数
        
    Returns:
        生成结果列表
        
    Example:
        >>> from vllm_lite import generate, SamplingParams
        >>> outputs = generate(
        ...     model="gpt2",
        ...     prompts="Hello, world!",
        ...     sampling_params=SamplingParams(temperature=0.8)
        ... )
    """
    llm = LLM(model=model, **kwargs)
    return llm.generate(prompts, sampling_params)
