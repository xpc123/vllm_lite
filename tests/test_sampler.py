"""Tests for the sampler module."""

import pytest
import torch
from vllm_lite.sampling.params import SamplingParams
from vllm_lite.sampling.sampler import Sampler


class TestSampler:
    """Test cases for Sampler."""

    def test_greedy_sampling(self):
        """Test greedy sampling selects the highest probability token."""
        sampler = Sampler()
        
        # Create logits where token 5 has the highest probability
        logits = torch.tensor([
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.9, 0.1, 0.2]
        ])
        
        params = SamplingParams(temperature=0.0)  # Greedy
        outputs = sampler.sample(
            logits,
            sampling_params_list=[params],
            seq_ids=[0],
        )
        
        assert len(outputs) == 1
        assert outputs[0].token_id == 5
    
    def test_temperature_sampling(self):
        """Test temperature sampling produces valid tokens."""
        sampler = Sampler()
        
        logits = torch.randn(3, 100)
        params = SamplingParams(temperature=0.8)
        
        outputs = sampler.sample(
            logits,
            sampling_params_list=[params, params, params],
            seq_ids=[0, 1, 2],
        )
        
        assert len(outputs) == 3
        assert all(0 <= out.token_id < 100 for out in outputs)
    
    def test_top_k_sampling(self):
        """Test top-k sampling only selects from top k tokens."""
        sampler = Sampler()
        torch.manual_seed(42)
        
        # Create logits where we know the top-k
        logits = torch.tensor([
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.9, 0.8, 0.7]
        ])
        
        params = SamplingParams(temperature=1.0, top_k=3)
        
        # Sample multiple times to check it only picks from top-3 (indices 5, 6, 7)
        samples = []
        for _ in range(20):
            outputs = sampler.sample(
                logits,
                sampling_params_list=[params],
                seq_ids=[0],
            )
            samples.append(outputs[0].token_id)
        
        # All samples should be from top-3 tokens (indices 5, 6, 7)
        assert all(token in [5, 6, 7] for token in samples)
    
    def test_top_p_sampling(self):
        """Test top-p (nucleus) sampling."""
        sampler = Sampler()
        torch.manual_seed(42)
        
        logits = torch.randn(1, 50)
        params = SamplingParams(temperature=1.0, top_p=0.9)
        
        outputs = sampler.sample(
            logits,
            sampling_params_list=[params],
            seq_ids=[0],
        )
        
        assert len(outputs) == 1
        assert 0 <= outputs[0].token_id < 50
    
    def test_frequency_penalty(self):
        """Test frequency penalty based on token occurrence count."""
        sampler = Sampler()
        
        logits = torch.tensor([
            [0.5, 0.5, 0.5, 0.5, 0.5]
        ])
        
        # Token 1 appears 3 times, token 2 appears once
        token_ids = [0, 1, 1, 1, 2]
        params = SamplingParams(temperature=0.0, frequency_penalty=1.0)
        
        outputs = sampler.sample(
            logits,
            sampling_params_list=[params],
            seq_ids=[0],
            token_ids_lists=[token_ids],
        )
        
        # Should pick token that's not penalized heavily
        assert len(outputs) == 1
    
    def test_presence_penalty(self):
        """Test presence penalty for tokens that appeared at least once."""
        sampler = Sampler()
        
        logits = torch.tensor([
            [0.5, 0.5, 0.5, 0.5, 0.9]  # Token 4 has highest logit
        ])
        
        # Tokens 0, 1, 2 appeared, token 4 did not
        token_ids = [0, 1, 2]
        params = SamplingParams(temperature=0.0, presence_penalty=1.0)
        
        outputs = sampler.sample(
            logits,
            sampling_params_list=[params],
            seq_ids=[0],
            token_ids_lists=[token_ids],
        )
        
        # Token 4 should be selected (highest logit, not penalized)
        assert outputs[0].token_id == 4
    
    def test_batch_sampling(self):
        """Test sampling for a batch of sequences."""
        sampler = Sampler()
        
        batch_size = 4
        vocab_size = 100
        logits = torch.randn(batch_size, vocab_size)
        params = SamplingParams(temperature=0.8)
        
        outputs = sampler.sample(
            logits,
            sampling_params_list=[params] * batch_size,
            seq_ids=list(range(batch_size)),
        )
        
        assert len(outputs) == batch_size
        assert all(0 <= out.token_id < vocab_size for out in outputs)
    
    def test_temperature_zero_deterministic(self):
        """Test that temperature=0 produces deterministic results."""
        sampler = Sampler()
        
        logits = torch.randn(1, 50)
        params = SamplingParams(temperature=0.0)
        
        outputs1 = sampler.sample(
            logits,
            sampling_params_list=[params],
            seq_ids=[0],
        )
        outputs2 = sampler.sample(
            logits,
            sampling_params_list=[params],
            seq_ids=[0],
        )
        
        assert outputs1[0].token_id == outputs2[0].token_id
    
    def test_invalid_temperature(self):
        """Test that invalid temperature raises error."""
        with pytest.raises(ValueError):
            SamplingParams(temperature=-1.0)
    
    def test_invalid_top_k(self):
        """Test that invalid top_k raises error."""
        with pytest.raises(ValueError):
            SamplingParams(top_k=0)
    
    def test_invalid_top_p(self):
        """Test that invalid top_p raises error."""
        with pytest.raises(ValueError):
            SamplingParams(top_p=1.5)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
