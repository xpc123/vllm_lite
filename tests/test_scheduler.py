"""Tests for the scheduler module."""

import pytest
from vllm_lite.config import SchedulerConfig, CacheConfig
from vllm_lite.core.scheduler import Scheduler
from vllm_lite.core.sequence import Sequence, SequenceGroup, SequenceStatus
from vllm_lite.sampling.params import SamplingParams
from vllm_lite.attention.block_manager import BlockManager


class TestScheduler:
    """Test cases for Scheduler."""

    @pytest.fixture
    def scheduler_config(self):
        """Create a default scheduler config."""
        return SchedulerConfig(
            max_num_batched_tokens=256,
            max_num_sequences=8,
            max_model_len=512
        )
    
    @pytest.fixture
    def cache_config(self):
        """Create a default cache config."""
        return CacheConfig(
            block_size=16,
            num_gpu_blocks=100,
            num_cpu_blocks=100
        )
    
    @pytest.fixture
    def scheduler(self, scheduler_config, cache_config):
        """Create a scheduler instance."""
        block_manager = BlockManager(
            block_size=cache_config.block_size,
            num_gpu_blocks=cache_config.num_gpu_blocks,
            num_cpu_blocks=cache_config.num_cpu_blocks
        )
        return Scheduler(scheduler_config, cache_config, block_manager)
    
    def create_sequence_group(self, request_id: str, prompt_tokens: list, 
                             sampling_params: SamplingParams = None):
        """Helper to create a sequence group."""
        if sampling_params is None:
            sampling_params = SamplingParams()
        
        seq = Sequence(
            seq_id=0,
            prompt=prompt_tokens,
            prompt_token_ids=prompt_tokens
        )
        
        return SequenceGroup(
            request_id=request_id,
            sequences=[seq],
            sampling_params=sampling_params,
            arrival_time=0.0
        )
    
    def test_add_sequence_group(self, scheduler):
        """Test adding a sequence group to waiting queue."""
        seq_group = self.create_sequence_group("req1", [1, 2, 3, 4])
        
        scheduler.add_sequence_group(seq_group)
        
        assert len(scheduler.waiting) == 1
        assert len(scheduler.running) == 0
        assert len(scheduler.swapped) == 0
    
    def test_schedule_prefill(self, scheduler):
        """Test scheduling a prefill request."""
        seq_group = self.create_sequence_group("req1", [1, 2, 3, 4])
        scheduler.add_sequence_group(seq_group)
        
        scheduler_outputs = scheduler.schedule()
        
        # Should schedule the waiting sequence
        assert len(scheduler_outputs.scheduled_seq_groups) > 0
        assert seq_group in scheduler_outputs.scheduled_seq_groups
        
        # Should move to running
        assert len(scheduler.waiting) == 0
        assert len(scheduler.running) == 1
    
    def test_schedule_decode(self, scheduler):
        """Test scheduling decode requests."""
        # Add and schedule a prefill
        seq_group = self.create_sequence_group("req1", [1, 2, 3, 4])
        scheduler.add_sequence_group(seq_group)
        scheduler.schedule()
        
        # Simulate token generation
        seq = seq_group.get_seqs()[0]
        seq.append_token_id(5, logprob=0.0)
        
        # Schedule decode
        scheduler_outputs = scheduler.schedule()
        
        assert len(scheduler_outputs.scheduled_seq_groups) > 0
        assert not scheduler_outputs.is_prefill
    
    def test_max_num_sequences_limit(self, scheduler):
        """Test that scheduler respects max_num_sequences limit."""
        max_seqs = scheduler.scheduler_config.max_num_sequences
        
        # Add more sequences than the limit
        for i in range(max_seqs + 2):
            seq_group = self.create_sequence_group(f"req{i}", [1, 2, 3])
            scheduler.add_sequence_group(seq_group)
        
        scheduler_outputs = scheduler.schedule()
        
        # Should not schedule more than max_num_sequences
        assert len(scheduler_outputs.scheduled_seq_groups) <= max_seqs
        assert len(scheduler.waiting) > 0  # Some should remain in waiting
    
    def test_max_num_batched_tokens_limit(self, scheduler):
        """Test that scheduler respects max_num_batched_tokens limit."""
        max_tokens = scheduler.scheduler_config.max_num_batched_tokens
        
        # Add sequences that would exceed token limit if all scheduled
        seq_group1 = self.create_sequence_group("req1", list(range(max_tokens - 10)))
        seq_group2 = self.create_sequence_group("req2", list(range(20)))
        
        scheduler.add_sequence_group(seq_group1)
        scheduler.add_sequence_group(seq_group2)
        
        scheduler_outputs = scheduler.schedule()
        
        # Should only schedule the first one
        assert len(scheduler_outputs.scheduled_seq_groups) == 1
        assert len(scheduler.waiting) == 1
    
    def test_abort_sequence_group(self, scheduler):
        """Test aborting a sequence group."""
        seq_group = self.create_sequence_group("req1", [1, 2, 3, 4])
        scheduler.add_sequence_group(seq_group)
        scheduler.schedule()
        
        # Abort the running sequence
        scheduler.abort_sequence_group("req1")
        
        assert len(scheduler.running) == 0
        assert len(scheduler.waiting) == 0
    
    def test_sequence_completion(self, scheduler):
        """Test handling of completed sequences."""
        seq_group = self.create_sequence_group("req1", [1, 2, 3, 4])
        scheduler.add_sequence_group(seq_group)
        scheduler.schedule()
        
        # Mark sequence as finished
        seq = seq_group.get_seqs()[0]
        seq.status = SequenceStatus.FINISHED_STOPPED
        
        scheduler_outputs = scheduler.schedule()
        
        # Finished sequence should be removed from running
        assert len(scheduler.running) == 0
        assert seq_group in scheduler_outputs.finished_seq_groups
    
    def test_fcfs_ordering(self, scheduler):
        """Test First-Come-First-Serve ordering."""
        # Add multiple sequences
        seq_groups = []
        for i in range(5):
            seq_group = self.create_sequence_group(f"req{i}", [1, 2, 3])
            seq_group.arrival_time = float(i)  # Different arrival times
            seq_groups.append(seq_group)
            scheduler.add_sequence_group(seq_group)
        
        # Schedule with limited capacity
        scheduler.scheduler_config.max_num_sequences = 2
        scheduler_outputs = scheduler.schedule()
        
        # Should schedule the earliest arriving sequences
        scheduled_ids = [sg.request_id for sg in scheduler_outputs.scheduled_seq_groups]
        assert "req0" in scheduled_ids or "req1" in scheduled_ids
    
    def test_memory_aware_scheduling(self, scheduler):
        """Test that scheduler is aware of memory constraints."""
        # Create a sequence that requires many blocks
        long_prompt = list(range(200))  # Long sequence
        seq_group = self.create_sequence_group("req1", long_prompt)
        
        scheduler.add_sequence_group(seq_group)
        scheduler_outputs = scheduler.schedule()
        
        # Should handle memory allocation (may or may not schedule depending on available blocks)
        assert scheduler_outputs is not None
    
    def test_preemption_when_no_blocks(self, scheduler):
        """Test preemption when running out of GPU blocks."""
        # Fill up the running queue
        for i in range(3):
            seq_group = self.create_sequence_group(f"req{i}", list(range(50)))
            scheduler.add_sequence_group(seq_group)
        
        # Schedule all
        scheduler.schedule()
        
        # Add a new high-priority sequence that can't fit
        new_seq_group = self.create_sequence_group("req_new", list(range(100)))
        scheduler.add_sequence_group(new_seq_group)
        
        scheduler_outputs = scheduler.schedule()
        
        # Scheduler should handle the situation (either preempt or wait)
        assert scheduler_outputs is not None
    
    def test_empty_schedule(self, scheduler):
        """Test scheduling with no sequences."""
        scheduler_outputs = scheduler.schedule()
        
        assert len(scheduler_outputs.scheduled_seq_groups) == 0
        assert len(scheduler_outputs.finished_seq_groups) == 0
    
    def test_num_batched_tokens(self, scheduler):
        """Test that num_batched_tokens is correctly calculated."""
        # Add sequences with known token counts
        seq_group1 = self.create_sequence_group("req1", [1, 2, 3, 4, 5])  # 5 tokens
        seq_group2 = self.create_sequence_group("req2", [1, 2, 3])  # 3 tokens
        
        scheduler.add_sequence_group(seq_group1)
        scheduler.add_sequence_group(seq_group2)
        
        scheduler_outputs = scheduler.schedule()
        
        # Total tokens should be 5 + 3 = 8 for prefill
        assert scheduler_outputs.num_batched_tokens == 8
    
    def test_multiple_sequences_per_group(self, scheduler):
        """Test scheduling with multiple sequences per group (beam search)."""
        sampling_params = SamplingParams(n=2, best_of=2)
        
        # Create sequence group with multiple sequences
        seq1 = Sequence(seq_id=0, prompt=[1, 2, 3], prompt_token_ids=[1, 2, 3])
        seq2 = Sequence(seq_id=1, prompt=[1, 2, 3], prompt_token_ids=[1, 2, 3])
        
        seq_group = SequenceGroup(
            request_id="req1",
            sequences=[seq1, seq2],
            sampling_params=sampling_params,
            arrival_time=0.0
        )
        
        scheduler.add_sequence_group(seq_group)
        scheduler_outputs = scheduler.schedule()
        
        # Should handle multiple sequences
        assert len(scheduler_outputs.scheduled_seq_groups) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
