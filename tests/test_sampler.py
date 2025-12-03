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
        next_tokens = sampler.sample(logits, params)
        
        assert next_tokens.shape == (1,)
        assert next_tokens[0].item() == 5
    
    def test_temperature_sampling(self):
        """Test temperature sampling produces valid tokens."""
        sampler = Sampler()
        
        logits = torch.randn(3, 100)
        params = SamplingParams(temperature=0.8)
        
        next_tokens = sampler.sample(logits, params)
        
        assert next_tokens.shape == (3,)
        assert all(0 <= token < 100 for token in next_tokens)
    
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
            next_tokens = sampler.sample(logits, params)
            samples.append(next_tokens[0].item())
        
        # All samples should be from top-3 tokens (indices 5, 6, 7)
        assert all(token in [5, 6, 7] for token in samples)
    
    def test_top_p_sampling(self):
        """Test top-p (nucleus) sampling."""
        sampler = Sampler()
        torch.manual_seed(42)
        
        logits = torch.randn(1, 50)
        params = SamplingParams(temperature=1.0, top_p=0.9)
        
        next_tokens = sampler.sample(logits, params)
        
        assert next_tokens.shape == (1,)
        assert 0 <= next_tokens[0] < 50
    
    def test_repetition_penalty(self):
        """Test repetition penalty reduces probability of repeated tokens."""
        sampler = Sampler()
        
        # Create logits where token 2 has highest probability
        logits = torch.tensor([
            [0.1, 0.2, 0.9, 0.3, 0.4]
        ])
        
        # Apply repetition penalty to token 2
        previous_tokens = torch.tensor([[0, 1, 2, 2, 2]])
        params = SamplingParams(temperature=0.0, repetition_penalty=2.0)
        
        modified_logits = sampler._apply_penalties(
            logits.clone(), 
            previous_tokens, 
            params
        )
        
        # Token 2 should now have reduced logit
        assert modified_logits[0, 2] < logits[0, 2]
    
    def test_frequency_penalty(self):
        """Test frequency penalty based on token occurrence count."""
        sampler = Sampler()
        
        logits = torch.tensor([
            [0.5, 0.5, 0.5, 0.5, 0.5]
        ])
        
        # Token 1 appears 3 times, token 2 appears once
        previous_tokens = torch.tensor([[0, 1, 1, 1, 2]])
        params = SamplingParams(temperature=1.0, frequency_penalty=1.0)
        
        modified_logits = sampler._apply_penalties(
            logits.clone(),
            previous_tokens,
            params
        )
        
        # Token 1 should be penalized more than token 2
        assert modified_logits[0, 1] < modified_logits[0, 2]
    
    def test_presence_penalty(self):
        """Test presence penalty for tokens that appeared at least once."""
        sampler = Sampler()
        
        logits = torch.tensor([
            [0.5, 0.5, 0.5, 0.5, 0.5]
        ])
        
        # Tokens 1 and 2 appeared, token 3 did not
        previous_tokens = torch.tensor([[0, 1, 2]])
        params = SamplingParams(temperature=1.0, presence_penalty=1.0)
        
        modified_logits = sampler._apply_penalties(
            logits.clone(),
            previous_tokens,
            params
        )
        
        # Tokens 1 and 2 should be penalized equally
        assert abs(modified_logits[0, 1] - modified_logits[0, 2]) < 1e-6
        # Token 3 should not be penalized
        assert modified_logits[0, 3] > modified_logits[0, 1]
    
    def test_batch_sampling(self):
        """Test sampling for a batch of sequences."""
        sampler = Sampler()
        
        batch_size = 4
        vocab_size = 100
        logits = torch.randn(batch_size, vocab_size)
        params = SamplingParams(temperature=0.8)
        
        next_tokens = sampler.sample(logits, params)
        
        assert next_tokens.shape == (batch_size,)
        assert all(0 <= token < vocab_size for token in next_tokens)
    
    def test_temperature_zero_deterministic(self):
        """Test that temperature=0 produces deterministic results."""
        sampler = Sampler()
        
        logits = torch.randn(1, 50)
        params = SamplingParams(temperature=0.0)
        
        token1 = sampler.sample(logits, params)
        token2 = sampler.sample(logits, params)
        
        assert token1[0] == token2[0]
    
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
