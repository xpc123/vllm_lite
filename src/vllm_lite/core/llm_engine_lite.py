"""
LLM Engine Lite - 轻量级推理引擎

这是 vLLM Lite 的核心引擎，协调所有组件完成推理任务。
相比完整版 LLMEngine，这个版本更简化，适合教学和理解。
"""

import time
import logging
from typing import Dict, List, Optional, Iterator
from dataclasses import dataclass

import torch

from vllm_lite.config import ModelConfig, CacheConfig, SchedulerConfig, DeviceConfig
from vllm_lite.core.sequence import (
    Sequence, SequenceGroup, SequenceStatus, RequestOutput, SequenceOutput
)
from vllm_lite.attention.block_manager import BlockManager
from vllm_lite.sampling.params import SamplingParams
from vllm_lite.sampling.sampler import Sampler

logger = logging.getLogger(__name__)


@dataclass
class SchedulerOutput:
    """调度器输出"""
    scheduled_seq_groups: List[SequenceGroup]
    num_prefill_groups: int
    num_decode_groups: int
    
    def is_empty(self) -> bool:
        return len(self.scheduled_seq_groups) == 0


class SimplifiedScheduler:
    """简化版调度器
    
    实现 Continuous Batching 的核心逻辑:
    - 管理 waiting, running 队列
    - 与 BlockManager 配合分配内存
    """
    
    def __init__(
        self,
        scheduler_config: SchedulerConfig,
        block_manager: BlockManager,
    ):
        self.config = scheduler_config
        self.block_manager = block_manager
        
        # 请求队列
        self.waiting: List[SequenceGroup] = []
        self.running: List[SequenceGroup] = []
    
    def add_sequence_group(self, seq_group: SequenceGroup):
        """添加新请求到等待队列"""
        self.waiting.append(seq_group)
    
    def has_unfinished_sequences(self) -> bool:
        """检查是否有未完成的请求"""
        return len(self.waiting) > 0 or len(self.running) > 0
    
    def schedule(self) -> SchedulerOutput:
        """调度下一批要执行的请求"""
        scheduled_seq_groups: List[SequenceGroup] = []
        num_prefill = 0
        num_decode = 0
        
        # 1. 处理运行中的序列
        still_running = []
        for seq_group in self.running:
            seq = seq_group.get_seqs()[0]  # 简化: 每组只有一个序列
            
            if seq.is_finished():
                # 释放内存
                self.block_manager.free(seq)
            else:
                # 检查是否需要新块
                if self.block_manager.can_append_slot(seq):
                    self.block_manager.append_slot(seq)
                    still_running.append(seq_group)
                    scheduled_seq_groups.append(seq_group)
                    num_decode += 1
                else:
                    # 内存不足，暂时跳过 (简化处理)
                    still_running.append(seq_group)
        
        self.running = still_running
        
        # 2. 从等待队列添加新请求
        waiting_queue = self.waiting.copy()
        self.waiting = []
        
        for seq_group in waiting_queue:
            seq = seq_group.get_seqs()[0]
            
            # 检查是否有足够的块
            if (len(self.running) < self.config.max_num_seqs and 
                self.block_manager.can_allocate(seq)):
                # 分配块
                self.block_manager.allocate(seq)
                self.running.append(seq_group)
                scheduled_seq_groups.append(seq_group)
                num_prefill += 1
                seq.status = SequenceStatus.RUNNING
            else:
                # 放回等待队列
                self.waiting.append(seq_group)
        
        return SchedulerOutput(
            scheduled_seq_groups=scheduled_seq_groups,
            num_prefill_groups=num_prefill,
            num_decode_groups=num_decode,
        )
    
    def free_finished(self):
        """释放已完成的序列"""
        still_running = []
        for seq_group in self.running:
            seq = seq_group.get_seqs()[0]
            if seq.is_finished():
                self.block_manager.free(seq)
            else:
                still_running.append(seq_group)
        self.running = still_running


class LLMEngineLite:
    """轻量级 LLM 推理引擎
    
    这个类协调:
    - 模型加载和推理
    - 调度器 (Scheduler)
    - 内存管理 (BlockManager)
    - 采样器 (Sampler)
    
    实现了完整的推理循环。
    """
    
    def __init__(
        self,
        model_config: ModelConfig,
        cache_config: CacheConfig,
        scheduler_config: SchedulerConfig,
        device_config: DeviceConfig,
    ):
        self.model_config = model_config
        self.cache_config = cache_config
        self.scheduler_config = scheduler_config
        self.device_config = device_config
        
        self.device = device_config.get_torch_device()
        
        # 加载模型和 tokenizer
        self._load_model_and_tokenizer()
        
        # 初始化组件
        self._init_cache_config()
        self._init_block_manager()
        self._init_scheduler()
        self._init_sampler()
        
        # 请求计数器
        self.request_counter = 0
        self.seq_counter = 0
        
        logger.info("LLMEngineLite initialized successfully")
    
    def _load_model_and_tokenizer(self):
        """加载模型和 tokenizer"""
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
            
            logger.info(f"Loading model: {self.model_config.model_name}")
            
            # 加载配置并更新 model_config
            hf_config = AutoConfig.from_pretrained(
                self.model_config.model_name,
                trust_remote_code=self.model_config.trust_remote_code,
            )
            self.model_config.update_from_hf_config(hf_config)
            
            # 确定 dtype
            dtype_map = {
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
                "float32": torch.float32,
                "auto": torch.float16 if self.device.type == "cuda" else torch.float32,
            }
            dtype = dtype_map.get(self.model_config.dtype, torch.float16)
            
            # 加载模型
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_config.model_name,
                torch_dtype=dtype,
                trust_remote_code=self.model_config.trust_remote_code,
                low_cpu_mem_usage=True,
            )
            self.model.to(self.device)
            self.model.eval()
            
            # 加载 tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_config.model_name,
                trust_remote_code=self.model_config.trust_remote_code,
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            logger.info(f"Model loaded: {self.model_config.model_name}")
            logger.info(f"  - hidden_size: {self.model_config.hidden_size}")
            logger.info(f"  - num_layers: {self.model_config.num_layers}")
            logger.info(f"  - num_heads: {self.model_config.num_attention_heads}")
            logger.info(f"  - vocab_size: {self.model_config.vocab_size}")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def _init_cache_config(self):
        """初始化缓存配置"""
        # 如果未指定块数，根据可用内存计算
        if self.cache_config.num_gpu_blocks is None:
            if self.device.type == "cuda":
                # 获取可用显存
                total_memory = torch.cuda.get_device_properties(self.device).total_memory
                allocated = torch.cuda.memory_allocated(self.device)
                available = total_memory - allocated
                
                # 计算 KV cache 每块大小
                block_size = self.cache_config.block_size
                head_size = self.model_config.head_size
                num_layers = self.model_config.num_layers
                num_kv_heads = self.model_config.num_kv_heads
                
                # 每块大小: 2 (K+V) * num_layers * num_kv_heads * block_size * head_size * 2 (fp16)
                bytes_per_block = 2 * num_layers * num_kv_heads * block_size * head_size * 2
                
                # 使用部分可用内存
                usable_memory = int(available * self.cache_config.gpu_memory_utilization * 0.5)
                self.cache_config.num_gpu_blocks = max(16, usable_memory // bytes_per_block)
            else:
                # CPU 模式，使用较小的默认值
                self.cache_config.num_gpu_blocks = 256
        
        logger.info(f"Cache config: {self.cache_config.num_gpu_blocks} blocks, block_size={self.cache_config.block_size}")
    
    def _init_block_manager(self):
        """初始化块管理器"""
        self.block_manager = BlockManager(
            block_size=self.cache_config.block_size,
            num_gpu_blocks=self.cache_config.num_gpu_blocks,
            num_cpu_blocks=self.cache_config.num_cpu_blocks,
        )
    
    def _init_scheduler(self):
        """初始化调度器"""
        self.scheduler = SimplifiedScheduler(
            scheduler_config=self.scheduler_config,
            block_manager=self.block_manager,
        )
    
    def _init_sampler(self):
        """初始化采样器"""
        self.sampler = Sampler()
    
    def add_request(
        self,
        prompt: str,
        sampling_params: Optional[SamplingParams] = None,
        request_id: Optional[str] = None,
    ):
        """添加新请求"""
        if request_id is None:
            request_id = f"req_{self.request_counter}"
            self.request_counter += 1
        
        if sampling_params is None:
            sampling_params = SamplingParams()
        
        # Tokenize
        prompt_token_ids = self.tokenizer.encode(prompt)
        
        # 创建序列
        seq = Sequence(
            seq_id=self.seq_counter,
            prompt=prompt,
            prompt_token_ids=prompt_token_ids,
            block_size=self.cache_config.block_size,
        )
        self.seq_counter += 1
        
        # 创建序列组
        seq_group = SequenceGroup(
            request_id=request_id,
            seqs=[seq],
            sampling_params=sampling_params,
            arrival_time=time.time(),
        )
        
        # 添加到调度器
        self.scheduler.add_sequence_group(seq_group)
    
    def has_unfinished_requests(self) -> bool:
        """检查是否有未完成的请求"""
        return self.scheduler.has_unfinished_sequences()
    
    def step(self) -> List[RequestOutput]:
        """执行一步推理"""
        # 1. 调度
        scheduler_output = self.scheduler.schedule()
        
        if scheduler_output.is_empty():
            return []
        
        # 2. 准备输入
        input_ids_list = []
        position_ids_list = []
        seq_groups = scheduler_output.scheduled_seq_groups
        
        for seq_group in seq_groups:
            seq = seq_group.get_seqs()[0]
            
            if seq.get_output_len() == 0:
                # Prefill: 使用所有 prompt tokens
                tokens = seq.get_token_ids()
            else:
                # Decode: 只使用最后一个 token
                tokens = [seq.get_last_token_id()]
            
            input_ids_list.append(tokens)
            position_ids_list.append(list(range(seq.get_len() - len(tokens), seq.get_len())))
        
        # 3. 执行模型
        with torch.inference_mode():
            # 准备 batch (简化处理: 不做 padding，逐个处理)
            all_logits = []
            
            for tokens, positions in zip(input_ids_list, position_ids_list):
                input_ids = torch.tensor([tokens], device=self.device)
                position_ids = torch.tensor([positions], device=self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    use_cache=False,  # 简化: 不使用 HF 的 cache
                )
                
                # 取最后一个 token 的 logits
                logits = outputs.logits[:, -1, :]  # [1, vocab_size]
                all_logits.append(logits)
            
            # 合并 logits
            logits = torch.cat(all_logits, dim=0)  # [batch, vocab_size]
        
        # 4. 采样
        sampling_params_list = [sg.sampling_params for sg in seq_groups]
        seq_ids = [sg.get_seqs()[0].seq_id for sg in seq_groups]
        token_ids_lists = [sg.get_seqs()[0].get_token_ids() for sg in seq_groups]
        
        sampler_outputs = self.sampler.sample(
            logits=logits,
            sampling_params_list=sampling_params_list,
            seq_ids=seq_ids,
            token_ids_lists=token_ids_lists,
        )
        
        # 5. 更新序列
        for seq_group, sampler_output in zip(seq_groups, sampler_outputs):
            seq = seq_group.get_seqs()[0]
            
            # 添加新 token
            seq.append_token_id(sampler_output.token_id)
            
            # 检查停止条件
            if self._should_stop(seq, seq_group.sampling_params):
                seq.status = SequenceStatus.FINISHED_STOPPED
        
        # 6. 生成输出
        outputs = []
        for seq_group in seq_groups:
            seq = seq_group.get_seqs()[0]
            
            # 解码输出文本
            output_token_ids = seq.data.output_token_ids
            output_text = self.tokenizer.decode(
                output_token_ids,
                skip_special_tokens=True,
            )
            
            output = RequestOutput(
                request_id=seq_group.request_id,
                prompt=seq.prompt,
                outputs=[
                    SequenceOutput(
                        seq_id=seq.seq_id,
                        text=output_text,
                        token_ids=output_token_ids.copy(),
                        cumulative_logprob=None,
                        finish_reason="stop" if seq.is_finished() else None,
                    )
                ],
                finished=seq.is_finished(),
            )
            outputs.append(output)
        
        # 7. 释放已完成的序列
        self.scheduler.free_finished()
        
        return outputs
    
    def _should_stop(self, seq: Sequence, sampling_params: SamplingParams) -> bool:
        """检查序列是否应该停止"""
        # 检查最大长度
        if seq.get_output_len() >= sampling_params.max_tokens:
            seq.status = SequenceStatus.FINISHED_LENGTH_CAPPED
            return True
        
        # 检查 EOS token
        last_token = seq.get_last_token_id()
        if last_token == self.tokenizer.eos_token_id:
            return True
        
        # 检查停止 token IDs
        if sampling_params.stop_token_ids:
            if last_token in sampling_params.stop_token_ids:
                return True
        
        return False
