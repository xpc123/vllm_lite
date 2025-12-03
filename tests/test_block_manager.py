"""
测试 BlockManager 功能
"""
import pytest
from vllm_lite.attention.block_manager import (
    BlockSpaceManager,
    BlockAllocator,
    BlockTable,
)
from vllm_lite.core.sequence import Sequence, SequenceGroup
from vllm_lite.sampling.params import SamplingParams


class TestBlockAllocator:
    """测试块分配器。"""
    
    def test_allocate_and_free(self):
        """测试分配和释放。"""
        allocator = BlockAllocator("cuda", num_blocks=10, block_size=16)
        
        # 初始状态
        assert allocator.get_num_free_blocks() == 10
        
        # 分配一个块
        block_id = allocator.allocate()
        assert block_id is not None
        assert allocator.get_num_free_blocks() == 9
        
        # 释放块
        allocator.free(block_id)
        assert allocator.get_num_free_blocks() == 10
    
    def test_allocate_all(self):
        """测试分配所有块。"""
        allocator = BlockAllocator("cuda", num_blocks=5, block_size=16)
        
        # 分配所有块
        allocated = []
        for _ in range(5):
            block_id = allocator.allocate()
            assert block_id is not None
            allocated.append(block_id)
        
        # 无法再分配
        block_id = allocator.allocate()
        assert block_id is None
        
        # 释放一个块
        allocator.free(allocated[0])
        
        # 可以再次分配
        block_id = allocator.allocate()
        assert block_id is not None


class TestBlockTable:
    """测试块表。"""
    
    def test_append_and_get(self):
        """测试添加和获取块。"""
        table = BlockTable(block_size=16)
        
        assert len(table) == 0
        
        table.append_physical_block(3)
        table.append_physical_block(7)
        table.append_physical_block(1)
        
        assert len(table) == 3
        assert table.get_physical_blocks() == [3, 7, 1]
        assert table[0] == 3
        assert table[1] == 7
        assert table[2] == 1


class TestBlockSpaceManager:
    """测试块空间管理器。"""
    
    def test_can_allocate(self):
        """测试是否可以分配。"""
        manager = BlockSpaceManager(
            block_size=16,
            num_gpu_blocks=100,
        )
        
        # 创建序列
        seq = Sequence(
            seq_id=1,
            prompt="test",
            prompt_token_ids=list(range(35)),  # 需要3个块
            block_size=16,
        )
        
        sampling_params = SamplingParams()
        seq_group = SequenceGroup(
            request_id="test-0",
            seqs=[seq],
            sampling_params=sampling_params,
            arrival_time=0.0,
        )
        
        # 应该可以分配
        assert manager.can_allocate(seq_group)
        
        # 分配
        manager.allocate(seq_group)
        
        # 检查块表
        block_table = manager.get_block_table(seq)
        assert len(block_table) == 3
        
        # 检查空闲块数
        assert manager.get_num_free_gpu_blocks() == 97
    
    def test_append_slot(self):
        """测试添加 slot。"""
        manager = BlockSpaceManager(
            block_size=16,
            num_gpu_blocks=100,
        )
        
        # 创建序列 (长度15,需要1个块)
        seq = Sequence(
            seq_id=1,
            prompt="test",
            prompt_token_ids=list(range(15)),
            block_size=16,
        )
        
        sampling_params = SamplingParams()
        seq_group = SequenceGroup(
            request_id="test-0",
            seqs=[seq],
            sampling_params=sampling_params,
            arrival_time=0.0,
        )
        
        # 分配
        manager.allocate(seq_group)
        assert len(manager.get_block_table(seq)) == 1
        
        # 添加一个token (仍然在第一个块内)
        seq.append_token_id(100)
        assert manager.can_append_slot(seq_group)
        manager.append_slot(seq)
        assert len(manager.get_block_table(seq)) == 1
        
        # 再添加一个token (需要新块)
        seq.append_token_id(101)
        assert manager.can_append_slot(seq_group)
        manager.append_slot(seq)
        assert len(manager.get_block_table(seq)) == 2
    
    def test_free(self):
        """测试释放块。"""
        manager = BlockSpaceManager(
            block_size=16,
            num_gpu_blocks=100,
        )
        
        # 创建并分配序列
        seq = Sequence(
            seq_id=1,
            prompt="test",
            prompt_token_ids=list(range(35)),
            block_size=16,
        )
        
        sampling_params = SamplingParams()
        seq_group = SequenceGroup(
            request_id="test-0",
            seqs=[seq],
            sampling_params=sampling_params,
            arrival_time=0.0,
        )
        
        manager.allocate(seq_group)
        assert manager.get_num_free_gpu_blocks() == 97
        
        # 释放
        manager.free(seq)
        assert manager.get_num_free_gpu_blocks() == 100
        assert manager.get_block_table(seq) == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
