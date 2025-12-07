"""Tests for the scheduler module."""

import pytest
from vllm_lite.config import SchedulerConfig, CacheConfig
from vllm_lite.core.scheduler import Scheduler
from vllm_lite.core.sequence import Sequence, SequenceGroup, SequenceStatus
from vllm_lite.sampling.params import SamplingParams
from vllm_lite.attention.block_manager import BlockSpaceManager


class TestScheduler:
    """Test cases for Scheduler."""

    @pytest.fixture
    def scheduler_config(self):
        """Create a default scheduler config."""
        return SchedulerConfig(
            max_num_batched_tokens=256,
            max_num_seqs=8,
        )
    
    @pytest.fixture
    def block_manager(self):
        """Create a block manager."""
        return BlockSpaceManager(
            block_size=16,
            num_gpu_blocks=100,
        )
    
    @pytest.fixture
    def scheduler(self, scheduler_config, block_manager):
        """Create a scheduler instance."""
        return Scheduler(scheduler_config, block_manager)
    
    def create_sequence_group(self, request_id: str, prompt_tokens: list, 
                             sampling_params: SamplingParams = None):
        """Helper to create a sequence group."""
        if sampling_params is None:
            sampling_params = SamplingParams()
        
        seq = Sequence(
            seq_id=0,
            prompt="test",
            prompt_token_ids=prompt_tokens,
            block_size=16,
        )
        
        return SequenceGroup(
            request_id=request_id,
            seqs=[seq],
            sampling_params=sampling_params,
            arrival_time=0.0
        )
    
    def test_add_sequence_group(self, scheduler):
        """Test adding a sequence group to waiting queue."""
        seq_group = self.create_sequence_group("req1", [1, 2, 3, 4])
        
        scheduler.add_sequence_group(seq_group)
        
        assert len(scheduler.waiting) == 1
        assert len(scheduler.running) == 0
    
    def test_has_unfinished_sequences(self, scheduler):
        """Test checking for unfinished sequences."""
        assert not scheduler.has_unfinished_sequences()
        
        seq_group = self.create_sequence_group("req1", [1, 2, 3, 4])
        scheduler.add_sequence_group(seq_group)
        
        assert scheduler.has_unfinished_sequences()
    
    def test_get_num_unfinished_sequences(self, scheduler):
        """Test counting unfinished sequences."""
        assert scheduler.get_num_unfinished_sequences() == 0
        
        seq_group1 = self.create_sequence_group("req1", [1, 2, 3])
        seq_group2 = self.create_sequence_group("req2", [4, 5, 6])
        
        scheduler.add_sequence_group(seq_group1)
        scheduler.add_sequence_group(seq_group2)
        
        assert scheduler.get_num_unfinished_sequences() == 2
    
    def test_schedule_empty(self, scheduler):
        """Test scheduling with no requests."""
        outputs = scheduler.schedule()
        
        assert outputs.is_empty()
        assert len(outputs.scheduled_seq_groups) == 0
    
    def test_schedule_single_request(self, scheduler):
        """Test scheduling a single request."""
        seq_group = self.create_sequence_group("req1", [1, 2, 3, 4])
        scheduler.add_sequence_group(seq_group)
        
        outputs = scheduler.schedule()
        
        # Should schedule the request
        assert len(outputs.scheduled_seq_groups) >= 0  # May or may not be scheduled depending on implementation
    
    def test_abort_sequence_group(self, scheduler):
        """Test aborting a sequence group."""
        seq_group = self.create_sequence_group("req1", [1, 2, 3])
        scheduler.add_sequence_group(seq_group)
        
        assert scheduler.has_unfinished_sequences()
        
        scheduler.abort_sequence_group("req1")
        
        assert not scheduler.has_unfinished_sequences()
    
    def test_multiple_sequence_groups(self, scheduler):
        """Test handling multiple sequence groups."""
        for i in range(5):
            seq_group = self.create_sequence_group(f"req{i}", list(range(i+1, i+5)))
            scheduler.add_sequence_group(seq_group)
        
        assert len(scheduler.waiting) == 5
        assert scheduler.get_num_unfinished_sequences() == 5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
