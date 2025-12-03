#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Simple verification script to check basic imports and structure."""

import sys


def verify_imports():
    """Verify that all main modules can be imported."""
    print("Verifying imports...")
    errors = []
    
    # Test main package
    try:
        import vllm_lite
        version = getattr(vllm_lite, '__version__', '0.1.0')
        print(f"✓ vllm_lite (version {version})")
    except Exception as e:
        errors.append(f"✗ vllm_lite: {e}")
    
    # Test config
    try:
        from vllm_lite.config import ModelConfig, CacheConfig, SchedulerConfig, DeviceConfig
        print("✓ vllm_lite.config")
    except Exception as e:
        errors.append(f"✗ vllm_lite.config: {e}")
    
    # Test core modules
    try:
        from vllm_lite.core import Sequence, SequenceGroup, SequenceStatus
        print("✓ vllm_lite.core")
    except Exception as e:
        errors.append(f"✗ vllm_lite.core: {e}")
    
    # Test attention modules
    try:
        from vllm_lite.attention import BlockManager, KVCache, paged_attention
        print("✓ vllm_lite.attention")
    except Exception as e:
        errors.append(f"✗ vllm_lite.attention: {e}")
    
    # Test sampling
    try:
        from vllm_lite.sampling import SamplingParams
        from vllm_lite.sampling.sampler import Sampler
        print("✓ vllm_lite.sampling")
    except Exception as e:
        errors.append(f"✗ vllm_lite.sampling: {e}")
    
    # Test scheduler
    try:
        from vllm_lite.core.scheduler import Scheduler
        print("✓ vllm_lite.core.scheduler")
    except Exception as e:
        errors.append(f"✗ vllm_lite.core.scheduler: {e}")
    
    # Test model loader
    try:
        from vllm_lite.model_loader import ModelLoader
        print("✓ vllm_lite.model_loader")
    except Exception as e:
        errors.append(f"✗ vllm_lite.model_loader: {e}")
    
    # Test worker
    try:
        from vllm_lite.worker import ModelRunner
        print("✓ vllm_lite.worker")
    except Exception as e:
        errors.append(f"✗ vllm_lite.worker: {e}")
    
    # Test engine
    try:
        from vllm_lite.core.llm_engine import LLMEngine
        print("✓ vllm_lite.core.llm_engine")
    except Exception as e:
        errors.append(f"✗ vllm_lite.core.llm_engine: {e}")
    
    # Test main API
    try:
        from vllm_lite import LLM, SamplingParams
        print("✓ vllm_lite.LLM")
    except Exception as e:
        errors.append(f"✗ vllm_lite.LLM: {e}")
    
    print()
    if errors:
        print("Import errors found:")
        for error in errors:
            print(f"  {error}")
        return False
    else:
        print("✓ All imports successful!")
        return True


def verify_basic_functionality():
    """Verify basic functionality without loading models."""
    print("\nVerifying basic functionality...")
    
    try:
        from vllm_lite.config import ModelConfig, CacheConfig, SchedulerConfig
        from vllm_lite.core import Sequence, SequenceGroup, SequenceStatus
        from vllm_lite.sampling import SamplingParams
        from vllm_lite.attention import BlockManager
        
        # Test config creation
        model_config = ModelConfig(model="test-model")
        cache_config = CacheConfig(block_size=16)
        scheduler_config = SchedulerConfig()
        print("✓ Config creation")
        
        # Test sequence creation
        seq = Sequence(
            seq_id=0,
            prompt="Test prompt",
            prompt_token_ids=[1, 2, 3, 4]
        )
        assert seq.get_len() == 4
        print("✓ Sequence creation")
        
        # Test sequence group creation
        sampling_params = SamplingParams(temperature=0.8, max_tokens=10)
        seq_group = SequenceGroup(
            request_id="test",
            sequences=[seq],
            sampling_params=sampling_params,
            arrival_time=0.0
        )
        print("✓ SequenceGroup creation")
        
        # Test block manager
        block_manager = BlockManager(
            block_size=16,
            num_gpu_blocks=100,
            num_cpu_blocks=100
        )
        can_allocate = block_manager.can_allocate(5)
        assert can_allocate
        print("✓ BlockManager creation")
        
        # Test sampling params
        params = SamplingParams(
            temperature=0.8,
            top_p=0.9,
            top_k=50,
            max_tokens=100
        )
        print("✓ SamplingParams creation")
        
        print("\n✓ All basic functionality tests passed!")
        return True
        
    except Exception as e:
        print(f"\n✗ Basic functionality test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all verification checks."""
    print("=" * 60)
    print("vLLM Lite - System Verification")
    print("=" * 60)
    print()
    
    success = True
    
    # Verify imports
    if not verify_imports():
        success = False
    
    # Verify basic functionality
    if not verify_basic_functionality():
        success = False
    
    print()
    print("=" * 60)
    if success:
        print("✓ All verification checks passed!")
        print("=" * 60)
        return 0
    else:
        print("✗ Some verification checks failed!")
        print("=" * 60)
        return 1


if __name__ == "__main__":
    sys.exit(main())
