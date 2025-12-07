"""
PagedAttention 单元测试
========================

测试 PagedAttention 的各种实现和功能。
"""

import pytest
import torch
import math

# 导入被测试的模块
from vllm_lite.attention.paged_attention import (
    paged_attention,
    paged_attention_batched,
    reshape_and_cache,
    reshape_and_cache_vectorized,
    paged_attention_with_kv_cache,
    compute_slot_mapping,
    get_paged_attention_impl,
    TRITON_AVAILABLE,
)


class TestPagedAttention:
    """测试 PagedAttention 核心函数"""
    
    @pytest.fixture
    def setup_tensors(self):
        """创建测试用的 tensors"""
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        num_seqs = 2
        num_heads = 8
        num_kv_heads = 4  # GQA
        head_size = 64
        block_size = 4
        num_blocks = 20
        
        query = torch.randn(num_seqs, num_heads, head_size, device=device)
        key_cache = torch.randn(num_blocks, num_kv_heads, block_size, head_size, device=device)
        value_cache = torch.randn(num_blocks, num_kv_heads, block_size, head_size, device=device)
        
        block_tables = torch.tensor([
            [0, 1, 2, -1, -1],
            [3, 4, 5, 6, -1],
        ], device=device)
        
        context_lens = torch.tensor([10, 14], device=device)
        
        return {
            'query': query,
            'key_cache': key_cache,
            'value_cache': value_cache,
            'block_tables': block_tables,
            'context_lens': context_lens,
            'block_size': block_size,
            'num_kv_heads': num_kv_heads,
            'device': device,
        }
    
    def test_paged_attention_output_shape(self, setup_tensors):
        """测试输出形状正确"""
        data = setup_tensors
        
        output = paged_attention(
            query=data['query'],
            key_cache=data['key_cache'],
            value_cache=data['value_cache'],
            block_tables=data['block_tables'],
            context_lens=data['context_lens'],
            block_size=data['block_size'],
            num_kv_heads=data['num_kv_heads'],
        )
        
        assert output.shape == data['query'].shape
    
    def test_paged_attention_no_nan(self, setup_tensors):
        """测试输出没有 NaN"""
        data = setup_tensors
        
        output = paged_attention(
            query=data['query'],
            key_cache=data['key_cache'],
            value_cache=data['value_cache'],
            block_tables=data['block_tables'],
            context_lens=data['context_lens'],
            block_size=data['block_size'],
            num_kv_heads=data['num_kv_heads'],
        )
        
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()
    
    def test_paged_attention_with_zero_context(self, setup_tensors):
        """测试上下文长度为 0 的情况"""
        data = setup_tensors
        
        # 设置第一个序列的上下文长度为 0
        context_lens = data['context_lens'].clone()
        context_lens[0] = 0
        
        output = paged_attention(
            query=data['query'],
            key_cache=data['key_cache'],
            value_cache=data['value_cache'],
            block_tables=data['block_tables'],
            context_lens=context_lens,
            block_size=data['block_size'],
            num_kv_heads=data['num_kv_heads'],
        )
        
        # 第一个序列的输出应该是 0
        assert output[0].abs().sum() == 0
        # 第二个序列的输出应该正常
        assert output[1].abs().sum() > 0
    
    def test_paged_attention_mha(self, setup_tensors):
        """测试 MHA (不使用 GQA)"""
        device = setup_tensors['device']
        num_heads = 8
        head_size = 64
        block_size = 4
        num_blocks = 20
        
        query = torch.randn(2, num_heads, head_size, device=device)
        key_cache = torch.randn(num_blocks, num_heads, block_size, head_size, device=device)
        value_cache = torch.randn(num_blocks, num_heads, block_size, head_size, device=device)
        block_tables = torch.tensor([[0, 1], [2, 3]], device=device)
        context_lens = torch.tensor([8, 7], device=device)
        
        output = paged_attention(
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            block_tables=block_tables,
            context_lens=context_lens,
            block_size=block_size,
            # 不指定 num_kv_heads，使用默认值
        )
        
        assert output.shape == query.shape
        assert not torch.isnan(output).any()


class TestReshapeAndCache:
    """测试 reshape_and_cache 函数"""
    
    def test_basic_caching(self):
        """测试基本的缓存功能"""
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        num_tokens = 3
        num_kv_heads = 4
        head_size = 32
        num_blocks = 10
        block_size = 4
        
        key = torch.randn(num_tokens, num_kv_heads, head_size, device=device)
        value = torch.randn(num_tokens, num_kv_heads, head_size, device=device)
        
        key_cache = torch.zeros(num_blocks, num_kv_heads, block_size, head_size, device=device)
        value_cache = torch.zeros(num_blocks, num_kv_heads, block_size, head_size, device=device)
        
        # slot_mapping: token 0 -> slot 8, token 1 -> slot 9, token 2 -> slot 10
        # block_size = 4, 所以 slot 8 -> block 2, offset 0
        slot_mapping = torch.tensor([8, 9, 10], device=device)
        
        reshape_and_cache(key, value, key_cache, value_cache, slot_mapping)
        
        # 验证写入
        assert torch.allclose(key_cache[2, :, 0, :], key[0])
        assert torch.allclose(key_cache[2, :, 1, :], key[1])
        assert torch.allclose(key_cache[2, :, 2, :], key[2])
    
    def test_caching_with_invalid_slots(self):
        """测试带有无效 slot 的情况"""
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        num_tokens = 3
        num_kv_heads = 4
        head_size = 32
        num_blocks = 10
        block_size = 4
        
        key = torch.randn(num_tokens, num_kv_heads, head_size, device=device)
        value = torch.randn(num_tokens, num_kv_heads, head_size, device=device)
        
        key_cache = torch.zeros(num_blocks, num_kv_heads, block_size, head_size, device=device)
        value_cache = torch.zeros(num_blocks, num_kv_heads, block_size, head_size, device=device)
        
        # slot_mapping 中有无效 slot (-1)
        slot_mapping = torch.tensor([4, -1, 5], device=device)
        
        reshape_and_cache(key, value, key_cache, value_cache, slot_mapping)
        
        # 验证: slot 4 -> block 1, offset 0
        assert torch.allclose(key_cache[1, :, 0, :], key[0])
        # slot 5 -> block 1, offset 1
        assert torch.allclose(key_cache[1, :, 1, :], key[2])
        # 无效 slot 不应该写入任何数据


class TestComputeSlotMapping:
    """测试 slot mapping 计算"""
    
    def test_basic_mapping(self):
        """测试基本的映射计算"""
        block_table = torch.tensor([2, 5, 0])  # 物理块
        context_len = 10  # 10 tokens
        block_size = 4
        
        slot_mapping = compute_slot_mapping(block_table, context_len, block_size)
        
        # 验证
        # token 0: block 2, offset 0 -> slot 8
        assert slot_mapping[0] == 8
        # token 1: block 2, offset 1 -> slot 9
        assert slot_mapping[1] == 9
        # token 4: block 5, offset 0 -> slot 20
        assert slot_mapping[4] == 20
        # token 9: block 0, offset 1 -> slot 1
        assert slot_mapping[9] == 1


class TestPagedAttentionWithKVCache:
    """测试组合操作"""
    
    def test_combined_operation(self):
        """测试组合的 cache 更新 + attention 计算"""
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        num_tokens = 2
        num_heads = 4
        num_kv_heads = 2
        head_size = 32
        num_blocks = 10
        block_size = 4
        
        query = torch.randn(num_tokens, num_heads, head_size, device=device)
        key = torch.randn(num_tokens, num_kv_heads, head_size, device=device)
        value = torch.randn(num_tokens, num_kv_heads, head_size, device=device)
        
        key_cache = torch.randn(num_blocks, num_kv_heads, block_size, head_size, device=device)
        value_cache = torch.randn(num_blocks, num_kv_heads, block_size, head_size, device=device)
        
        slot_mapping = torch.tensor([4, 5], device=device)
        block_tables = torch.tensor([[0, 1], [2, 3]], device=device)
        context_lens = torch.tensor([6, 8], device=device)
        
        output = paged_attention_with_kv_cache(
            query=query,
            key=key,
            value=value,
            key_cache=key_cache,
            value_cache=value_cache,
            slot_mapping=slot_mapping,
            block_tables=block_tables,
            context_lens=context_lens,
            block_size=block_size,
            num_kv_heads=num_kv_heads,
        )
        
        assert output.shape == query.shape
        assert not torch.isnan(output).any()


@pytest.mark.skipif(not TRITON_AVAILABLE, reason="Triton not available")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestTritonImplementation:
    """测试 Triton 实现"""
    
    def test_triton_vs_pytorch(self):
        """比较 Triton 和 PyTorch 实现的结果"""
        from vllm_lite.attention.paged_attention import paged_attention_triton
        
        device = 'cuda'
        
        num_seqs = 2
        num_heads = 8
        num_kv_heads = 4
        head_size = 64
        block_size = 4
        num_blocks = 20
        
        query = torch.randn(num_seqs, num_heads, head_size, device=device, dtype=torch.float16)
        key_cache = torch.randn(num_blocks, num_kv_heads, block_size, head_size, device=device, dtype=torch.float16)
        value_cache = torch.randn(num_blocks, num_kv_heads, block_size, head_size, device=device, dtype=torch.float16)
        block_tables = torch.tensor([[0, 1, 2], [3, 4, 5]], device=device)
        context_lens = torch.tensor([10, 12], device=device)
        
        # PyTorch 实现
        output_pytorch = paged_attention(
            query, key_cache, value_cache,
            block_tables, context_lens, block_size,
            num_kv_heads=num_kv_heads,
        )
        
        # Triton 实现
        output_triton = paged_attention_triton(
            query, key_cache, value_cache,
            block_tables, context_lens, block_size,
            num_kv_heads=num_kv_heads,
        )
        
        # 比较结果 (允许一定误差)
        diff = (output_pytorch.float() - output_triton.float()).abs().max().item()
        assert diff < 1e-2, f"Max difference: {diff}"


class TestGetImplementation:
    """测试获取实现函数"""
    
    def test_get_pytorch_impl(self):
        """测试获取 PyTorch 实现"""
        attn_fn, cache_fn = get_paged_attention_impl(use_triton=False)
        
        assert attn_fn is paged_attention
        assert cache_fn is reshape_and_cache
    
    @pytest.mark.skipif(not TRITON_AVAILABLE, reason="Triton not available")
    def test_get_triton_impl(self):
        """测试获取 Triton 实现"""
        from vllm_lite.attention.paged_attention import (
            paged_attention_triton,
            reshape_and_cache_triton,
        )
        
        attn_fn, cache_fn = get_paged_attention_impl(use_triton=True)
        
        assert attn_fn is paged_attention_triton
        assert cache_fn is reshape_and_cache_triton


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
