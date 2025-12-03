"""
测试序列管理功能
"""
import pytest
from vllm_lite.core.sequence import (
    Sequence,
    SequenceGroup,
    SequenceStatus,
    SequenceData,
)
from vllm_lite.sampling.params import SamplingParams


class TestSequenceData:
    """测试 SequenceData。"""
    
    def test_init(self):
        """测试初始化。"""
        data = SequenceData(prompt_token_ids=[1, 2, 3])
        
        assert data.get_prompt_len() == 3
        assert data.get_output_len() == 0
        assert data.get_len() == 3
    
    def test_append_token(self):
        """测试添加 token。"""
        data = SequenceData(prompt_token_ids=[1, 2, 3])
        
        data.append_token_id(4)
        assert data.get_output_len() == 1
        assert data.get_len() == 4
        assert data.get_last_token_id() == 4
        
        data.append_token_id(5)
        assert data.get_output_len() == 2
        assert data.get_len() == 5
        assert data.get_last_token_id() == 5
    
    def test_get_token_ids(self):
        """测试获取完整 token 序列。"""
        data = SequenceData(prompt_token_ids=[1, 2, 3])
        data.append_token_id(4)
        data.append_token_id(5)
        
        assert data.get_token_ids() == [1, 2, 3, 4, 5]


class TestSequence:
    """测试 Sequence。"""
    
    def test_init(self):
        """测试初始化。"""
        seq = Sequence(
            seq_id=1,
            prompt="test",
            prompt_token_ids=[1, 2, 3],
            block_size=16,
        )
        
        assert seq.seq_id == 1
        assert seq.prompt == "test"
        assert len(seq) == 3
        assert seq.status == SequenceStatus.WAITING
    
    def test_append_token(self):
        """测试添加 token。"""
        seq = Sequence(
            seq_id=1,
            prompt="test",
            prompt_token_ids=[1, 2, 3],
            block_size=16,
        )
        
        seq.append_token_id(4)
        assert len(seq) == 4
        assert seq.get_last_token_id() == 4
    
    def test_get_num_blocks(self):
        """测试计算所需块数。"""
        # 长度 15, block_size 16 -> 需要 1 块
        seq = Sequence(
            seq_id=1,
            prompt="test",
            prompt_token_ids=list(range(15)),
            block_size=16,
        )
        assert seq.get_num_blocks() == 1
        
        # 添加 1 个 token -> 长度 16 -> 仍需 1 块
        seq.append_token_id(100)
        assert seq.get_num_blocks() == 1
        
        # 再添加 1 个 -> 长度 17 -> 需要 2 块
        seq.append_token_id(101)
        assert seq.get_num_blocks() == 2
        
        # 长度 35, block_size 16 -> 需要 3 块
        seq2 = Sequence(
            seq_id=2,
            prompt="test",
            prompt_token_ids=list(range(35)),
            block_size=16,
        )
        assert seq2.get_num_blocks() == 3
    
    def test_is_finished(self):
        """测试完成状态。"""
        seq = Sequence(
            seq_id=1,
            prompt="test",
            prompt_token_ids=[1, 2, 3],
            block_size=16,
        )
        
        assert not seq.is_finished()
        
        seq.status = SequenceStatus.FINISHED_STOPPED
        assert seq.is_finished()
        
        seq.status = SequenceStatus.FINISHED_LENGTH_CAPPED
        assert seq.is_finished()


class TestSequenceGroup:
    """测试 SequenceGroup。"""
    
    def test_init(self):
        """测试初始化。"""
        seq1 = Sequence(
            seq_id=1,
            prompt="test",
            prompt_token_ids=[1, 2, 3],
            block_size=16,
        )
        
        sampling_params = SamplingParams()
        
        seq_group = SequenceGroup(
            request_id="req-1",
            seqs=[seq1],
            sampling_params=sampling_params,
            arrival_time=0.0,
        )
        
        assert seq_group.request_id == "req-1"
        assert seq_group.num_seqs() == 1
    
    def test_get_seqs(self):
        """测试获取序列。"""
        seq1 = Sequence(
            seq_id=1,
            prompt="test",
            prompt_token_ids=[1, 2, 3],
            block_size=16,
        )
        seq1.status = SequenceStatus.RUNNING
        
        seq2 = Sequence(
            seq_id=2,
            prompt="test",
            prompt_token_ids=[4, 5, 6],
            block_size=16,
        )
        seq2.status = SequenceStatus.FINISHED_STOPPED
        
        sampling_params = SamplingParams()
        
        seq_group = SequenceGroup(
            request_id="req-1",
            seqs=[seq1, seq2],
            sampling_params=sampling_params,
            arrival_time=0.0,
        )
        
        # 获取所有序列
        assert seq_group.num_seqs() == 2
        
        # 获取运行中的序列
        running = seq_group.get_seqs(SequenceStatus.RUNNING)
        assert len(running) == 1
        assert running[0].seq_id == 1
        
        # 获取已完成的序列
        finished = seq_group.get_seqs(SequenceStatus.FINISHED_STOPPED)
        assert len(finished) == 1
        assert finished[0].seq_id == 2
    
    def test_is_finished(self):
        """测试组完成状态。"""
        seq1 = Sequence(
            seq_id=1,
            prompt="test",
            prompt_token_ids=[1, 2, 3],
            block_size=16,
        )
        
        sampling_params = SamplingParams()
        
        seq_group = SequenceGroup(
            request_id="req-1",
            seqs=[seq1],
            sampling_params=sampling_params,
            arrival_time=0.0,
        )
        
        assert not seq_group.is_finished()
        
        seq1.status = SequenceStatus.FINISHED_STOPPED
        assert seq_group.is_finished()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
