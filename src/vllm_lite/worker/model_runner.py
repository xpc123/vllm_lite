"""
ModelRunner for executing model inference with PagedAttention.

This module is responsible for preparing inputs, running the model,
and managing the KV cache during inference.
"""

import torch
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

from vllm_lite.config import ModelConfig, CacheConfig
from vllm_lite.core.sequence import SequenceGroup, SequenceOutput
from vllm_lite.attention.kv_cache import KVCache
from vllm_lite.attention.paged_attention import reshape_and_cache, paged_attention
from vllm_lite.sampling.sampler import Sampler
from vllm_lite.sampling.params import SamplingParams


@dataclass
class ModelInput:
    """
    Input data for model execution.
    
    Attributes:
        input_ids: Token IDs tensor of shape (num_tokens,)
        positions: Position IDs tensor of shape (num_tokens,)
        slot_mapping: Slot mapping for KV cache of shape (num_tokens,)
        block_tables: Block tables for attention of shape (num_seqs, max_blocks)
        context_lens: Context lengths of shape (num_seqs,)
        is_prompt: Whether this is a prefill (True) or decode (False) batch
    """
    input_ids: torch.Tensor
    positions: torch.Tensor
    slot_mapping: torch.Tensor
    block_tables: torch.Tensor
    context_lens: torch.Tensor
    is_prompt: bool


class ModelRunner:
    """
    ModelRunner handles model execution with PagedAttention.
    
    Responsibilities:
    - Prepare model inputs from sequence groups
    - Execute the model with KV cache
    - Sample next tokens
    - Update sequence states
    """
    
    def __init__(
        self,
        model_config: ModelConfig,
        cache_config: CacheConfig,
        device: torch.device,
    ):
        """
        Initialize the ModelRunner.
        
        Args:
            model_config: Model configuration
            cache_config: Cache configuration
            device: Device to run on
        """
        self.model_config = model_config
        self.cache_config = cache_config
        self.device = device
        
        # Model will be set externally
        self.model = None
        
        # KV cache
        self.kv_cache: Optional[KVCache] = None
        
        # Sampler
        self.sampler = Sampler()
    
    def set_model(self, model: torch.nn.Module) -> None:
        """
        Set the model to run.
        
        Args:
            model: PyTorch model
        """
        self.model = model
        self.model.to(self.device)
        self.model.eval()
    
    def set_kv_cache(self, kv_cache: KVCache) -> None:
        """
        Set the KV cache.
        
        Args:
            kv_cache: KV cache instance
        """
        self.kv_cache = kv_cache
    
    def prepare_inputs(
        self,
        seq_groups: List[SequenceGroup],
        block_tables: Dict[int, List[int]],
    ) -> ModelInput:
        """
        Prepare model inputs from sequence groups.
        
        Args:
            seq_groups: List of sequence groups to process
            block_tables: Mapping from sequence ID to block table
            
        Returns:
            ModelInput containing prepared tensors
        """
        input_ids_list = []
        positions_list = []
        slot_mapping_list = []
        context_lens_list = []
        
        # Determine if this is a prefill or decode batch
        # Prefill: processing prompt tokens
        # Decode: generating one token at a time
        is_prompt = any(
            not seq.get_last_token_id() 
            for seq_group in seq_groups 
            for seq in seq_group.get_sequences()
        )
        
        for seq_group in seq_groups:
            seqs = seq_group.get_sequences()
            
            for seq in seqs:
                seq_id = seq.seq_id
                seq_data = seq.data
                
                # Get token IDs
                if is_prompt and len(seq_data.get_output_token_ids()) == 0:
                    # Prefill: use all prompt tokens
                    token_ids = seq_data.get_prompt_token_ids()
                    positions = list(range(len(token_ids)))
                else:
                    # Decode: use only the last generated token
                    token_ids = [seq_data.get_last_token_id()]
                    positions = [seq_data.get_len() - 1]
                
                input_ids_list.extend(token_ids)
                positions_list.extend(positions)
                
                # Compute slot mapping (where to store KV in cache)
                block_table = block_tables.get(seq_id, [])
                for pos in positions:
                    block_idx = pos // self.cache_config.block_size
                    block_offset = pos % self.cache_config.block_size
                    
                    if block_idx < len(block_table):
                        physical_block = block_table[block_idx]
                        slot = physical_block * self.cache_config.block_size + block_offset
                    else:
                        slot = -1  # Invalid slot
                    
                    slot_mapping_list.append(slot)
                
                # Context length (total number of tokens so far)
                context_lens_list.append(seq_data.get_len())
        
        # Convert to tensors
        input_ids = torch.tensor(input_ids_list, dtype=torch.long, device=self.device)
        positions = torch.tensor(positions_list, dtype=torch.long, device=self.device)
        slot_mapping = torch.tensor(slot_mapping_list, dtype=torch.long, device=self.device)
        context_lens = torch.tensor(context_lens_list, dtype=torch.long, device=self.device)
        
        # Prepare block tables tensor
        max_blocks = max(len(block_tables.get(seq.seq_id, [])) 
                        for seq_group in seq_groups 
                        for seq in seq_group.get_sequences())
        
        block_tables_list = []
        for seq_group in seq_groups:
            for seq in seq_group.get_sequences():
                block_table = block_tables.get(seq.seq_id, [])
                # Pad to max_blocks
                padded_table = block_table + [-1] * (max_blocks - len(block_table))
                block_tables_list.append(padded_table)
        
        block_tables_tensor = torch.tensor(
            block_tables_list, dtype=torch.long, device=self.device
        )
        
        return ModelInput(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            block_tables=block_tables_tensor,
            context_lens=context_lens,
            is_prompt=is_prompt,
        )
    
    def execute_model(
        self,
        model_input: ModelInput,
    ) -> torch.Tensor:
        """
        Execute the model with PagedAttention.
        
        Args:
            model_input: Prepared model input
            
        Returns:
            Logits tensor of shape (num_tokens, vocab_size)
        """
        if self.model is None:
            raise RuntimeError("Model not set. Call set_model() first.")
        
        if self.kv_cache is None:
            raise RuntimeError("KV cache not set. Call set_kv_cache() first.")
        
        # For a simple implementation, we'll assume the model has a custom
        # forward method that accepts our KV cache
        # In practice, you'd need to modify the model's attention layers
        
        # This is a simplified version - real implementation would integrate
        # with the model's attention mechanism
        with torch.no_grad():
            # Run model
            # Note: This assumes the model accepts these parameters
            # In practice, you'd need to modify the model or wrap it
            outputs = self.model(
                input_ids=model_input.input_ids.unsqueeze(0) if model_input.input_ids.dim() == 1 else model_input.input_ids,
                attention_mask=None,  # We handle attention via PagedAttention
                position_ids=model_input.positions.unsqueeze(0) if model_input.positions.dim() == 1 else model_input.positions,
            )
            
            # Extract logits
            if hasattr(outputs, 'logits'):
                logits = outputs.logits
            else:
                logits = outputs[0]
            
            # Get logits for the last token of each sequence
            # For now, we'll return all logits
            if logits.dim() == 3:
                logits = logits.squeeze(0)
            
            return logits
    
    def sample(
        self,
        logits: torch.Tensor,
        seq_groups: List[SequenceGroup],
    ) -> List[SequenceOutput]:
        """
        Sample next tokens from logits.
        
        Args:
            logits: Logits tensor from model
            seq_groups: Sequence groups being processed
            
        Returns:
            List of SequenceOutput with sampled tokens
        """
        # Collect sampling params and sequence info
        sampling_params_list = []
        seq_ids = []
        token_ids_lists = []
        
        for seq_group in seq_groups:
            for seq in seq_group.get_sequences():
                sampling_params_list.append(seq_group.sampling_params)
                seq_ids.append(seq.seq_id)
                token_ids_lists.append(seq.data.get_token_ids())
        
        # For prefill, we only sample the last token's logits
        # For decode, we sample all logits
        if logits.shape[0] > len(seq_ids):
            # Prefill case: extract logits for last token of each sequence
            # This is simplified; in practice you'd track which tokens belong to which sequence
            logits = logits[-len(seq_ids):]
        
        # Sample
        outputs = self.sampler.sample(
            logits=logits,
            sampling_params_list=sampling_params_list,
            seq_ids=seq_ids,
            token_ids_lists=token_ids_lists,
        )
        
        return outputs
    
    @torch.inference_mode()
    def run(
        self,
        seq_groups: List[SequenceGroup],
        block_tables: Dict[int, List[int]],
    ) -> List[SequenceOutput]:
        """
        Run model inference for a batch of sequences.
        
        Args:
            seq_groups: Sequence groups to process
            block_tables: Block tables for each sequence
            
        Returns:
            List of SequenceOutput with sampled tokens
        """
        # Prepare inputs
        model_input = self.prepare_inputs(seq_groups, block_tables)
        
        # Execute model
        logits = self.execute_model(model_input)
        
        # Sample next tokens
        outputs = self.sample(logits, seq_groups)
        
        return outputs
