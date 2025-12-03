"""
Sampler for token sampling strategies.

This module implements various sampling methods including:
- Greedy sampling
- Temperature sampling
- Top-k sampling
- Top-p (nucleus) sampling
- Frequency and presence penalties
"""

import torch
import torch.nn.functional as F
from typing import List, Optional, Tuple
from vllm_lite.sampling.params import SamplingParams
from vllm_lite.core.sequence import SequenceOutput


class Sampler:
    """
    Token sampler that implements various sampling strategies.
    
    The Sampler takes logits from the model and applies various sampling
    techniques to generate the next token for each sequence.
    """
    
    def __init__(self):
        """Initialize the sampler."""
        pass
    
    def sample(
        self,
        logits: torch.Tensor,
        sampling_params_list: List[SamplingParams],
        seq_ids: List[int],
        token_ids_lists: Optional[List[List[int]]] = None,
    ) -> List[SequenceOutput]:
        """
        Sample next tokens for a batch of sequences.
        
        Args:
            logits: Tensor of shape (batch_size, vocab_size) containing logits
            sampling_params_list: List of SamplingParams for each sequence
            seq_ids: List of sequence IDs corresponding to each row in logits
            token_ids_lists: Optional list of token ID lists for applying penalties
            
        Returns:
            List of SequenceOutput objects containing sampled tokens and scores
        """
        batch_size = logits.shape[0]
        assert len(sampling_params_list) == batch_size
        assert len(seq_ids) == batch_size
        
        if token_ids_lists is None:
            token_ids_lists = [[] for _ in range(batch_size)]
        
        outputs = []
        
        for i in range(batch_size):
            seq_logits = logits[i]  # (vocab_size,)
            params = sampling_params_list[i]
            seq_id = seq_ids[i]
            token_ids = token_ids_lists[i]
            
            # Apply penalties
            if params.frequency_penalty != 0.0 or params.presence_penalty != 0.0:
                seq_logits = self._apply_penalties(
                    seq_logits,
                    token_ids,
                    params.frequency_penalty,
                    params.presence_penalty,
                )
            
            # Apply temperature
            if params.temperature > 0:
                seq_logits = seq_logits / params.temperature
            
            # Apply top-k filtering
            if params.top_k > 0:
                seq_logits = self._apply_top_k(seq_logits, params.top_k)
            
            # Apply top-p filtering
            if params.top_p < 1.0:
                seq_logits = self._apply_top_p(seq_logits, params.top_p)
            
            # Sample token
            if params.temperature == 0:
                # Greedy sampling
                token_id = torch.argmax(seq_logits).item()
                logprob = F.log_softmax(seq_logits, dim=-1)[token_id].item()
            else:
                # Multinomial sampling
                probs = F.softmax(seq_logits, dim=-1)
                token_id = torch.multinomial(probs, num_samples=1).item()
                logprob = torch.log(probs[token_id]).item()
            
            outputs.append(
                SequenceOutput(
                    seq_id=seq_id,
                    token_id=token_id,
                    logprob=logprob,
                )
            )
        
        return outputs
    
    def _apply_penalties(
        self,
        logits: torch.Tensor,
        token_ids: List[int],
        frequency_penalty: float,
        presence_penalty: float,
    ) -> torch.Tensor:
        """
        Apply frequency and presence penalties to logits.
        
        Args:
            logits: Logits tensor of shape (vocab_size,)
            token_ids: List of previously generated token IDs
            frequency_penalty: Penalty for token frequency
            presence_penalty: Penalty for token presence
            
        Returns:
            Modified logits tensor
        """
        if not token_ids:
            return logits
        
        # Count token frequencies
        token_counts = {}
        for token_id in token_ids:
            token_counts[token_id] = token_counts.get(token_id, 0) + 1
        
        # Apply penalties
        logits = logits.clone()
        for token_id, count in token_counts.items():
            # Frequency penalty scales with count
            freq_penalty = frequency_penalty * count
            # Presence penalty is binary (applied if token appeared at least once)
            pres_penalty = presence_penalty if count > 0 else 0.0
            
            logits[token_id] -= (freq_penalty + pres_penalty)
        
        return logits
    
    def _apply_top_k(
        self,
        logits: torch.Tensor,
        top_k: int,
    ) -> torch.Tensor:
        """
        Apply top-k filtering to logits.
        
        Only keeps the top-k logits and sets others to -inf.
        
        Args:
            logits: Logits tensor of shape (vocab_size,)
            top_k: Number of top logits to keep
            
        Returns:
            Filtered logits tensor
        """
        if top_k <= 0 or top_k >= logits.shape[0]:
            return logits
        
        # Get indices of top-k logits
        top_k_logits, top_k_indices = torch.topk(logits, top_k)
        
        # Create new logits with -inf for non-top-k
        filtered_logits = torch.full_like(logits, float('-inf'))
        filtered_logits[top_k_indices] = top_k_logits
        
        return filtered_logits
    
    def _apply_top_p(
        self,
        logits: torch.Tensor,
        top_p: float,
    ) -> torch.Tensor:
        """
        Apply top-p (nucleus) filtering to logits.
        
        Keeps the smallest set of tokens whose cumulative probability >= top_p.
        
        Args:
            logits: Logits tensor of shape (vocab_size,)
            top_p: Cumulative probability threshold
            
        Returns:
            Filtered logits tensor
        """
        if top_p >= 1.0:
            return logits
        
        # Sort logits in descending order
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        
        # Compute cumulative probabilities
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        
        # Find cutoff index (first index where cumsum > top_p)
        cutoff_index = torch.where(cumulative_probs > top_p)[0]
        if len(cutoff_index) > 0:
            cutoff_index = cutoff_index[0].item()
        else:
            cutoff_index = len(sorted_logits)
        
        # Keep tokens up to cutoff, set rest to -inf
        filtered_logits = torch.full_like(logits, float('-inf'))
        filtered_logits[sorted_indices[:cutoff_index + 1]] = sorted_logits[:cutoff_index + 1]
        
        return filtered_logits


def _get_logprobs(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    num_logprobs: int = 0,
) -> Tuple[List[float], List[List[Tuple[int, float]]]]:
    """
    Get log probabilities for sampled tokens and top-k alternatives.
    
    Args:
        logits: Logits tensor of shape (batch_size, vocab_size)
        token_ids: Sampled token IDs of shape (batch_size,)
        num_logprobs: Number of top log probabilities to return
        
    Returns:
        Tuple of:
            - List of log probabilities for sampled tokens
            - List of lists of (token_id, logprob) tuples for top-k alternatives
    """
    log_probs = F.log_softmax(logits, dim=-1)
    batch_size = logits.shape[0]
    
    # Get logprobs for sampled tokens
    sampled_logprobs = []
    for i in range(batch_size):
        sampled_logprobs.append(log_probs[i, token_ids[i]].item())
    
    # Get top-k logprobs if requested
    top_logprobs = []
    if num_logprobs > 0:
        for i in range(batch_size):
            top_k_logprobs, top_k_indices = torch.topk(
                log_probs[i], min(num_logprobs, log_probs.shape[1])
            )
            top_logprobs.append(
                [(idx.item(), logprob.item()) 
                 for idx, logprob in zip(top_k_indices, top_k_logprobs)]
            )
    
    return sampled_logprobs, top_logprobs
