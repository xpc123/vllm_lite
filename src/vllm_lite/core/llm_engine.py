"""
LLM Engine - Main orchestrator for inference.

This module implements the LLMEngine which coordinates all components
(scheduler, model runner, block manager) to perform efficient inference.
"""

import time
from typing import Dict, List, Optional, Iterator
from collections import defaultdict

from vllm_lite.config import ModelConfig, CacheConfig, SchedulerConfig, DeviceConfig
from vllm_lite.core.sequence import (
    Sequence, SequenceGroup, SequenceStatus, RequestOutput, SequenceOutput
)
from vllm_lite.core.scheduler import Scheduler, SchedulerOutputs
from vllm_lite.attention.block_manager import BlockManager
from vllm_lite.attention.kv_cache import KVCache
from vllm_lite.worker.model_runner import ModelRunner
from vllm_lite.model_loader import ModelLoader
from vllm_lite.sampling.params import SamplingParams

import torch


class LLMEngine:
    """
    Main LLM inference engine.
    
    The LLMEngine coordinates:
    - Request scheduling (Scheduler)
    - Memory management (BlockManager)
    - Model execution (ModelRunner)
    - KV cache management (KVCache)
    
    It implements the continuous batching algorithm and manages the
    entire inference pipeline.
    """
    
    def __init__(
        self,
        model_config: ModelConfig,
        cache_config: CacheConfig,
        scheduler_config: SchedulerConfig,
        device_config: DeviceConfig,
    ):
        """
        Initialize the LLM engine.
        
        Args:
            model_config: Model configuration
            cache_config: Cache configuration
            scheduler_config: Scheduler configuration
            device_config: Device configuration
        """
        self.model_config = model_config
        self.cache_config = cache_config
        self.scheduler_config = scheduler_config
        self.device_config = device_config
        
        # Device
        self.device = torch.device(device_config.device)
        
        # Initialize components
        self._init_block_manager()
        self._init_scheduler()
        self._init_model_runner()
        self._init_kv_cache()
        
        # Request tracking
        self.request_counter = 0
        self.seq_counter = 0
        
    def _init_block_manager(self) -> None:
        """Initialize the block manager."""
        self.block_manager = BlockManager(
            block_size=self.cache_config.block_size,
            num_gpu_blocks=self.cache_config.num_gpu_blocks,
            num_cpu_blocks=self.cache_config.num_cpu_blocks,
        )
    
    def _init_scheduler(self) -> None:
        """Initialize the scheduler."""
        self.scheduler = Scheduler(
            scheduler_config=self.scheduler_config,
            block_manager=self.block_manager,
        )
    
    def _init_model_runner(self) -> None:
        """Initialize the model runner."""
        self.model_runner = ModelRunner(
            model_config=self.model_config,
            cache_config=self.cache_config,
            device=self.device,
        )
        
        # Load model
        model_loader = ModelLoader(self.model_config)
        model, tokenizer = model_loader.load_model()
        
        self.model_runner.set_model(model)
        self.tokenizer = tokenizer
    
    def _init_kv_cache(self) -> None:
        """Initialize the KV cache."""
        self.kv_cache = KVCache(
            num_blocks=self.cache_config.num_gpu_blocks,
            block_size=self.cache_config.block_size,
            num_layers=self.model_config.num_layers,
            num_heads=self.model_config.num_kv_heads,
            head_size=self.model_config.head_size,
            dtype=getattr(torch, self.model_config.dtype),
            device=self.device,
        )
        
        self.model_runner.set_kv_cache(self.kv_cache)
    
    def add_request(
        self,
        prompt: str,
        sampling_params: Optional[SamplingParams] = None,
        request_id: Optional[str] = None,
    ) -> None:
        """
        Add a new request to the engine.
        
        Args:
            prompt: Input prompt text
            sampling_params: Sampling parameters (uses defaults if None)
            request_id: Optional request ID (auto-generated if None)
        """
        if request_id is None:
            request_id = f"request_{self.request_counter}"
            self.request_counter += 1
        
        if sampling_params is None:
            sampling_params = SamplingParams()
        
        # Tokenize prompt
        prompt_token_ids = self.tokenizer.encode(prompt)
        
        # Create sequence
        seq_id = self.seq_counter
        self.seq_counter += 1
        
        seq = Sequence(
            seq_id=seq_id,
            prompt=prompt,
            prompt_token_ids=prompt_token_ids,
            block_size=self.cache_config.block_size,
        )
        
        # Create sequence group
        seq_group = SequenceGroup(
            request_id=request_id,
            sequences=[seq],
            sampling_params=sampling_params,
            arrival_time=time.time(),
        )
        
        # Add to scheduler
        self.scheduler.add_sequence_group(seq_group)
    
    def abort_request(self, request_id: str) -> None:
        """
        Abort a request.
        
        Args:
            request_id: ID of request to abort
        """
        self.scheduler.abort_sequence_group(request_id)
    
    def has_unfinished_requests(self) -> bool:
        """Check if there are unfinished requests."""
        return self.scheduler.has_unfinished_sequences()
    
    def step(self) -> List[RequestOutput]:
        """
        Perform one step of inference.
        
        Returns:
            List of RequestOutput for completed or updated requests
        """
        # Schedule sequences for this step
        scheduler_outputs = self.scheduler.schedule()
        
        if scheduler_outputs.is_empty():
            return []
        
        # Get block tables for scheduled sequences
        block_tables = self._get_block_tables(scheduler_outputs.scheduled_seq_groups)
        
        # Execute model
        seq_outputs = self.model_runner.run(
            seq_groups=scheduler_outputs.scheduled_seq_groups,
            block_tables=block_tables,
        )
        
        # Update sequences with sampled tokens
        self._update_sequences(
            scheduler_outputs.scheduled_seq_groups,
            seq_outputs,
        )
        
        # Free finished sequences
        self.scheduler.free_finished_sequence_groups()
        
        # Generate outputs
        request_outputs = self._generate_outputs(scheduler_outputs.scheduled_seq_groups)
        
        return request_outputs
    
    def _get_block_tables(
        self,
        seq_groups: List[SequenceGroup],
    ) -> Dict[int, List[int]]:
        """
        Get block tables for sequences.
        
        Args:
            seq_groups: Sequence groups
            
        Returns:
            Dict mapping sequence ID to block table
        """
        block_tables = {}
        
        for seq_group in seq_groups:
            for seq in seq_group.get_sequences():
                block_table = self.block_manager.get_block_table(seq)
                block_tables[seq.seq_id] = block_table
        
        return block_tables
    
    def _update_sequences(
        self,
        seq_groups: List[SequenceGroup],
        seq_outputs: List[SequenceOutput],
    ) -> None:
        """
        Update sequences with sampled tokens.
        
        Args:
            seq_groups: Sequence groups that were processed
            seq_outputs: Sampled outputs for each sequence
        """
        # Create mapping from seq_id to output
        output_map = {output.seq_id: output for output in seq_outputs}
        
        for seq_group in seq_groups:
            for seq in seq_group.get_sequences():
                if seq.seq_id not in output_map:
                    continue
                
                output = output_map[seq.seq_id]
                
                # Append token
                seq.append_token_id(output.token_id, output.logprob)
                
                # Check stopping conditions
                if self._should_stop(seq, seq_group.sampling_params):
                    seq.status = SequenceStatus.FINISHED_STOPPED
                elif seq.get_len() >= seq_group.sampling_params.max_tokens:
                    seq.status = SequenceStatus.FINISHED_LENGTH_CAPPED
    
    def _should_stop(
        self,
        seq: Sequence,
        sampling_params: SamplingParams,
    ) -> bool:
        """
        Check if sequence should stop.
        
        Args:
            seq: Sequence to check
            sampling_params: Sampling parameters
            
        Returns:
            True if sequence should stop
        """
        # Check for stop token IDs
        last_token_id = seq.get_last_token_id()
        
        if last_token_id in sampling_params.stop_token_ids:
            return True
        
        # Check for EOS token
        if hasattr(self.tokenizer, 'eos_token_id'):
            if last_token_id == self.tokenizer.eos_token_id:
                return True
        
        return False
    
    def _generate_outputs(
        self,
        seq_groups: List[SequenceGroup],
    ) -> List[RequestOutput]:
        """
        Generate request outputs.
        
        Args:
            seq_groups: Sequence groups to generate outputs for
            
        Returns:
            List of RequestOutput
        """
        outputs = []
        
        for seq_group in seq_groups:
            # Get sequences
            seqs = seq_group.get_sequences()
            
            # Decode tokens for each sequence
            for seq in seqs:
                # Decode output text
                output_token_ids = seq.data.get_output_token_ids()
                output_text = self.tokenizer.decode(
                    output_token_ids,
                    skip_special_tokens=True,
                )
                
                # Create output
                request_output = RequestOutput(
                    request_id=seq_group.request_id,
                    prompt=seq.prompt,
                    outputs=[output_text],
                    finished=seq.is_finished(),
                )
                
                outputs.append(request_output)
        
        return outputs
    
    def generate(
        self,
        prompt: str,
        sampling_params: Optional[SamplingParams] = None,
    ) -> RequestOutput:
        """
        Generate completion for a single prompt (blocking).
        
        Args:
            prompt: Input prompt
            sampling_params: Sampling parameters
            
        Returns:
            Final RequestOutput
        """
        request_id = f"sync_request_{self.request_counter}"
        self.add_request(prompt, sampling_params, request_id)
        
        # Run until request is finished
        final_output = None
        
        while self.has_unfinished_requests():
            outputs = self.step()
            
            for output in outputs:
                if output.request_id == request_id:
                    final_output = output
                    if output.finished:
                        return final_output
        
        return final_output
    
    def generate_stream(
        self,
        prompt: str,
        sampling_params: Optional[SamplingParams] = None,
    ) -> Iterator[RequestOutput]:
        """
        Generate completion for a single prompt (streaming).
        
        Args:
            prompt: Input prompt
            sampling_params: Sampling parameters
            
        Yields:
            RequestOutput for each generation step
        """
        request_id = f"stream_request_{self.request_counter}"
        self.add_request(prompt, sampling_params, request_id)
        
        # Run until request is finished
        while self.has_unfinished_requests():
            outputs = self.step()
            
            for output in outputs:
                if output.request_id == request_id:
                    yield output
                    if output.finished:
                        return
