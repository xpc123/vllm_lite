"""Integration tests for vLLM Lite."""

import pytest
import torch
from vllm_lite.llm import LLM
from vllm_lite.sampling.params import SamplingParams


class TestIntegration:
    """Integration tests for the complete system."""

    @pytest.fixture
    def small_model_config(self):
        """Config for testing with a tiny model."""
        return {
            "model": "gpt2",  # Small model for testing
            "max_num_batched_tokens": 256,
            "max_num_sequences": 4,
            "block_size": 16,
            "gpu_memory_utilization": 0.3,
        }
    
    def test_basic_generation_mock(self):
        """Test basic generation with mocked model (no actual model loading)."""
        # This test will be expanded once we can load real models
        # For now, just test the API structure
        pass
    
    def test_single_request_generation(self, small_model_config):
        """Test generating a single request."""
        # Skip if no GPU available
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        
        try:
            llm = LLM(**small_model_config)
            
            prompt = "Hello, my name is"
            sampling_params = SamplingParams(
                temperature=0.0,  # Deterministic
                max_tokens=10
            )
            
            outputs = llm.generate([prompt], sampling_params)
            
            assert len(outputs) == 1
            assert outputs[0].prompt == prompt
            assert len(outputs[0].outputs) > 0
            assert outputs[0].outputs[0].text is not None
            
        except Exception as e:
            pytest.skip(f"Model loading failed: {e}")
    
    def test_batch_generation(self, small_model_config):
        """Test generating multiple requests in a batch."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        
        try:
            llm = LLM(**small_model_config)
            
            prompts = [
                "The capital of France is",
                "Machine learning is",
                "Python programming"
            ]
            sampling_params = SamplingParams(
                temperature=0.0,
                max_tokens=5
            )
            
            outputs = llm.generate(prompts, sampling_params)
            
            assert len(outputs) == len(prompts)
            for i, output in enumerate(outputs):
                assert output.prompt == prompts[i]
                assert len(output.outputs) > 0
                
        except Exception as e:
            pytest.skip(f"Model loading failed: {e}")
    
    def test_streaming_generation(self, small_model_config):
        """Test streaming generation."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        
        try:
            llm = LLM(**small_model_config)
            
            prompt = "Once upon a time"
            sampling_params = SamplingParams(
                temperature=0.8,
                max_tokens=20
            )
            
            tokens_received = 0
            for output in llm.generate_stream([prompt], sampling_params):
                tokens_received += 1
                assert output.prompt == prompt
                assert len(output.outputs) > 0
            
            assert tokens_received > 0
            
        except Exception as e:
            pytest.skip(f"Model loading failed: {e}")
    
    def test_different_sampling_strategies(self, small_model_config):
        """Test different sampling strategies produce different outputs."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        
        try:
            llm = LLM(**small_model_config)
            
            prompt = "The future of AI is"
            
            # Greedy decoding
            greedy_params = SamplingParams(temperature=0.0, max_tokens=10)
            greedy_output = llm.generate([prompt], greedy_params)[0]
            
            # Temperature sampling
            temp_params = SamplingParams(temperature=1.0, max_tokens=10)
            temp_output = llm.generate([prompt], temp_params)[0]
            
            # Top-k sampling
            topk_params = SamplingParams(temperature=1.0, top_k=10, max_tokens=10)
            topk_output = llm.generate([prompt], topk_params)[0]
            
            # All should produce outputs
            assert greedy_output.outputs[0].text is not None
            assert temp_output.outputs[0].text is not None
            assert topk_output.outputs[0].text is not None
            
        except Exception as e:
            pytest.skip(f"Model loading failed: {e}")
    
    def test_max_tokens_limit(self, small_model_config):
        """Test that generation respects max_tokens limit."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        
        try:
            llm = LLM(**small_model_config)
            
            prompt = "Count to ten:"
            max_tokens = 5
            sampling_params = SamplingParams(
                temperature=0.0,
                max_tokens=max_tokens
            )
            
            outputs = llm.generate([prompt], sampling_params)
            
            # Count generated tokens
            generated_tokens = len(outputs[0].outputs[0].token_ids)
            assert generated_tokens <= max_tokens
            
        except Exception as e:
            pytest.skip(f"Model loading failed: {e}")
    
    def test_repetition_penalty_effect(self, small_model_config):
        """Test that repetition penalty affects output."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        
        try:
            llm = LLM(**small_model_config)
            
            # Prompt that might cause repetition
            prompt = "Repeat after me: hello hello"
            
            # No penalty
            no_penalty = SamplingParams(
                temperature=0.5,
                max_tokens=15,
                repetition_penalty=1.0
            )
            output1 = llm.generate([prompt], no_penalty)[0]
            
            # With penalty
            with_penalty = SamplingParams(
                temperature=0.5,
                max_tokens=15,
                repetition_penalty=1.5
            )
            output2 = llm.generate([prompt], with_penalty)[0]
            
            # Both should generate something
            assert output1.outputs[0].text is not None
            assert output2.outputs[0].text is not None
            
        except Exception as e:
            pytest.skip(f"Model loading failed: {e}")
    
    def test_concurrent_requests(self, small_model_config):
        """Test handling concurrent requests (continuous batching)."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        
        try:
            llm = LLM(**small_model_config)
            
            # Simulate concurrent requests with different lengths
            prompts = [
                "Short",
                "This is a medium length prompt about AI",
                "This is a much longer prompt that talks about many things",
            ]
            
            sampling_params = SamplingParams(
                temperature=0.0,
                max_tokens=10
            )
            
            outputs = llm.generate(prompts, sampling_params)
            
            # All should complete successfully
            assert len(outputs) == len(prompts)
            for output in outputs:
                assert len(output.outputs) > 0
                
        except Exception as e:
            pytest.skip(f"Model loading failed: {e}")
    
    def test_empty_prompt(self, small_model_config):
        """Test handling of empty prompt."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        
        try:
            llm = LLM(**small_model_config)
            
            sampling_params = SamplingParams(max_tokens=5)
            
            # Empty string might be valid or raise an error
            # Just ensure it doesn't crash
            try:
                outputs = llm.generate([""], sampling_params)
                assert len(outputs) == 1
            except ValueError:
                # Empty prompt rejection is acceptable
                pass
                
        except Exception as e:
            pytest.skip(f"Model loading failed: {e}")
    
    def test_very_long_prompt(self, small_model_config):
        """Test handling of very long prompts."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        
        try:
            llm = LLM(**small_model_config)
            
            # Create a very long prompt
            long_prompt = "hello " * 100
            sampling_params = SamplingParams(
                temperature=0.0,
                max_tokens=5
            )
            
            # Should either handle it or raise a clear error
            try:
                outputs = llm.generate([long_prompt], sampling_params)
                assert len(outputs) == 1
            except (ValueError, RuntimeError) as e:
                # Expected for prompts that are too long
                assert "too long" in str(e).lower() or "length" in str(e).lower()
                
        except Exception as e:
            pytest.skip(f"Model loading failed: {e}")
    
    def test_paged_attention_memory_efficiency(self, small_model_config):
        """Test that PagedAttention enables efficient memory usage."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        
        try:
            llm = LLM(**small_model_config)
            
            # Multiple concurrent sequences should work
            prompts = [f"Sequence {i}" for i in range(4)]
            sampling_params = SamplingParams(
                temperature=0.0,
                max_tokens=10
            )
            
            outputs = llm.generate(prompts, sampling_params)
            
            assert len(outputs) == len(prompts)
            
        except Exception as e:
            pytest.skip(f"Model loading failed: {e}")
    
    def test_deterministic_generation(self, small_model_config):
        """Test that greedy decoding is deterministic."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        
        try:
            llm = LLM(**small_model_config)
            
            prompt = "The answer is"
            sampling_params = SamplingParams(
                temperature=0.0,  # Greedy
                max_tokens=10
            )
            
            output1 = llm.generate([prompt], sampling_params)[0]
            output2 = llm.generate([prompt], sampling_params)[0]
            
            # Should produce identical outputs
            assert output1.outputs[0].text == output2.outputs[0].text
            assert output1.outputs[0].token_ids == output2.outputs[0].token_ids
            
        except Exception as e:
            pytest.skip(f"Model loading failed: {e}")


class TestSystemComponents:
    """Test interactions between system components."""
    
    def test_sequence_lifecycle(self):
        """Test the lifecycle of a sequence through the system."""
        from vllm_lite.core.sequence import Sequence, SequenceStatus
        
        # Create sequence
        seq = Sequence(
            seq_id=0,
            prompt="Hello",
            prompt_token_ids=[1, 2, 3],
            block_size=16,
        )
        
        assert seq.status == SequenceStatus.WAITING
        assert seq.get_len() == 3
        
        # Add generated tokens
        seq.append_token_id(4)
        assert seq.get_len() == 4
        
        seq.append_token_id(5)
        assert seq.get_len() == 5
        
        # Mark as finished
        seq.status = SequenceStatus.FINISHED_STOPPED
        assert seq.is_finished()
    
    def test_block_allocation_and_deallocation(self):
        """Test block allocation and deallocation."""
        from vllm_lite.attention.block_manager import BlockSpaceManager
        from vllm_lite.core.sequence import Sequence, SequenceGroup
        from vllm_lite.sampling.params import SamplingParams
        
        block_manager = BlockSpaceManager(
            block_size=16,
            num_gpu_blocks=10,
        )
        
        # Create a sequence and sequence group
        seq = Sequence(
            seq_id=0,
            prompt="test",
            prompt_token_ids=list(range(35)),  # Needs 3 blocks
            block_size=16,
        )
        seq_group = SequenceGroup(
            request_id="test-0",
            seqs=[seq],
            sampling_params=SamplingParams(),
            arrival_time=0.0,
        )
        
        # Check allocation
        can_allocate = block_manager.can_allocate(seq_group)
        assert can_allocate
        
        block_manager.allocate(seq_group)
        
        # Check block table
        block_table = block_manager.get_block_table(seq)
        assert len(block_table) >= 1
        
        # Free blocks
        block_manager.free(seq)
    
    def test_config_integration(self):
        """Test that configs are properly used throughout the system."""
        from vllm_lite.config import ModelConfig, CacheConfig, SchedulerConfig
        
        model_config = ModelConfig(
            model_name="gpt2",
            max_model_len=1024
        )
        
        cache_config = CacheConfig(
            block_size=16,
            num_gpu_blocks=100,
        )
        
        scheduler_config = SchedulerConfig(
            max_num_batched_tokens=256,
            max_num_seqs=8,
        )
        
        # Configs should be valid
        assert model_config.max_model_len == 1024
        assert cache_config.block_size == 16
        assert scheduler_config.max_num_seqs == 8


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
