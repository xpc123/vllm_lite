"""
LLM 主接口

这是 vLLM Lite 的对外 API,提供简单易用的文本生成接口。
"""
from typing import List, Union, Optional, Iterator
import time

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
        trust_remote_code: bool = False,
    ):
        """初始化 LLM。
        
        Args:
            model: 模型名称(HuggingFace格式)或本地路径
            dtype: 数据类型 ("float16", "bfloat16", "float32")
            max_model_len: 最大序列长度(默认从模型配置读取)
            block_size: PagedAttention 块大小
            gpu_memory_utilization: GPU 内存使用率 (0.0-1.0)
            trust_remote_code: 是否信任远程代码
            
        Example:
            >>> llm = LLM(
            ...     model="gpt2",
            ...     dtype="float16",
            ...     max_model_len=1024,
            ...     block_size=16
            ... )
        """
        # TODO: 实际实现需要加载模型和初始化引擎
        # 这里提供一个框架
        
        self.model_name = model
        
        # 配置
        self.model_config = ModelConfig(
            model_name=model,
            dtype=dtype,
            max_model_len=max_model_len,
            trust_remote_code=trust_remote_code,
        )
        
        self.cache_config = CacheConfig(
            block_size=block_size,
        )
        
        self.scheduler_config = SchedulerConfig()
        self.device_config = DeviceConfig()
        
        # TODO: 初始化推理引擎
        # self.llm_engine = LLMEngine(
        #     model_config=self.model_config,
        #     cache_config=self.cache_config,
        #     scheduler_config=self.scheduler_config,
        # )
        
        print(f"✓ Initialized vLLM Lite with model: {model}")
        print(f"  - dtype: {dtype}")
        print(f"  - block_size: {block_size}")
    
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
        
        # TODO: 实际实现
        # 这里提供一个占位符实现
        outputs = []
        for i, prompt in enumerate(prompts):
            # 模拟生成
            generated_text = f" [Generated text for: {prompt}]"
            token_ids = list(range(sampling_params.max_tokens))
            
            output = RequestOutput(
                request_id=f"req-{i}",
                prompt=prompt,
                outputs=[
                    SequenceOutput(
                        seq_id=i,
                        prompt=prompt,
                        text=generated_text,
                        token_ids=token_ids,
                        cumulative_logprob=None,
                        finish_reason="length",
                    )
                ],
                finished=True,
            )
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
        
        # TODO: 实际实现
        # 这里提供一个占位符实现
        generated_text = ""
        for i in range(sampling_params.max_tokens):
            # 模拟逐token生成
            generated_text += f" token{i}"
            
            yield RequestOutput(
                request_id="stream-0",
                prompt=prompt,
                outputs=[
                    SequenceOutput(
                        seq_id=0,
                        prompt=prompt,
                        text=generated_text,
                        token_ids=list(range(i + 1)),
                        cumulative_logprob=None,
                        finish_reason=None,
                    )
                ],
                finished=False,
            )
            
            time.sleep(0.05)  # 模拟生成延迟
        
        # 最后一次输出标记完成
        yield RequestOutput(
            request_id="stream-0",
            prompt=prompt,
            outputs=[
                SequenceOutput(
                    seq_id=0,
                    prompt=prompt,
                    text=generated_text,
                    token_ids=list(range(sampling_params.max_tokens)),
                    cumulative_logprob=None,
                    finish_reason="length",
                )
            ],
            finished=True,
        )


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
