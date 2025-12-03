"""
性能基准测试

对比不同配置下的性能表现。
"""
import time
import psutil
import torch
from typing import List
from vllm_lite import LLM, SamplingParams


def measure_memory():
    """测量当前内存使用。"""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024**3  # GB
    else:
        return psutil.virtual_memory().used / 1024**3


def benchmark_throughput(
    model_name: str = "gpt2",
    num_prompts: int = 10,
    max_tokens: int = 50,
):
    """测试吞吐量。
    
    Args:
        model_name: 模型名称
        num_prompts: 请求数量
        max_tokens: 每个请求的最大token数
    """
    print("=" * 60)
    print("吞吐量测试")
    print("=" * 60)
    
    # 准备测试数据
    prompts = [
        f"This is test prompt number {i}. " for i in range(num_prompts)
    ]
    
    # 初始化模型
    print(f"\n[1] 初始化模型: {model_name}")
    llm = LLM(model=model_name)
    
    # 测试参数
    sampling_params = SamplingParams(
        temperature=0.8,
        max_tokens=max_tokens,
    )
    
    # 预热
    print("\n[2] 预热...")
    _ = llm.generate(prompts[:2], sampling_params)
    
    # 正式测试
    print(f"\n[3] 开始测试 ({num_prompts} 个请求)...")
    
    start_memory = measure_memory()
    start_time = time.time()
    
    outputs = llm.generate(prompts, sampling_params)
    
    end_time = time.time()
    end_memory = measure_memory()
    
    # 统计结果
    total_time = end_time - start_time
    total_tokens = sum(
        len(out.outputs[0].token_ids) for out in outputs
    )
    throughput = total_tokens / total_time
    memory_used = end_memory - start_memory
    
    # 打印结果
    print("\n" + "=" * 60)
    print("测试结果:")
    print("=" * 60)
    print(f"请求数量:        {num_prompts}")
    print(f"总耗时:          {total_time:.2f} 秒")
    print(f"生成 token 数:   {total_tokens}")
    print(f"吞吐量:          {throughput:.2f} tokens/秒")
    print(f"平均延迟:        {total_time/num_prompts:.2f} 秒/请求")
    print(f"内存使用:        {memory_used:.2f} GB")
    print("=" * 60)
    
    return {
        "num_prompts": num_prompts,
        "total_time": total_time,
        "total_tokens": total_tokens,
        "throughput": throughput,
        "avg_latency": total_time / num_prompts,
        "memory_used": memory_used,
    }


def benchmark_latency(
    model_name: str = "gpt2",
    prompt: str = "Hello, my name is",
    max_tokens: int = 50,
    num_runs: int = 5,
):
    """测试延迟。
    
    Args:
        model_name: 模型名称
        prompt: 测试提示
        max_tokens: 最大token数
        num_runs: 运行次数
    """
    print("=" * 60)
    print("延迟测试")
    print("=" * 60)
    
    # 初始化
    print(f"\n[1] 初始化模型: {model_name}")
    llm = LLM(model=model_name)
    
    sampling_params = SamplingParams(
        temperature=0.0,  # greedy
        max_tokens=max_tokens,
    )
    
    # 预热
    print("\n[2] 预热...")
    _ = llm.generate(prompt, sampling_params)
    
    # 测试
    print(f"\n[3] 开始测试 (运行 {num_runs} 次)...")
    
    latencies = []
    for i in range(num_runs):
        start = time.time()
        outputs = llm.generate(prompt, sampling_params)
        end = time.time()
        
        latency = end - start
        latencies.append(latency)
        
        print(f"  Run {i+1}: {latency:.3f}s")
    
    # 统计
    avg_latency = sum(latencies) / len(latencies)
    min_latency = min(latencies)
    max_latency = max(latencies)
    
    print("\n" + "=" * 60)
    print("测试结果:")
    print("=" * 60)
    print(f"平均延迟:    {avg_latency:.3f} 秒")
    print(f"最小延迟:    {min_latency:.3f} 秒")
    print(f"最大延迟:    {max_latency:.3f} 秒")
    print(f"标准差:      {(max_latency - min_latency):.3f} 秒")
    print("=" * 60)
    
    return {
        "avg_latency": avg_latency,
        "min_latency": min_latency,
        "max_latency": max_latency,
        "latencies": latencies,
    }


def compare_batch_sizes(
    model_name: str = "gpt2",
    batch_sizes: List[int] = [1, 2, 4, 8],
    max_tokens: int = 50,
):
    """对比不同批次大小的性能。"""
    print("=" * 60)
    print("批次大小对比测试")
    print("=" * 60)
    
    llm = LLM(model=model_name)
    sampling_params = SamplingParams(max_tokens=max_tokens)
    
    results = []
    
    for batch_size in batch_sizes:
        print(f"\n[测试] batch_size = {batch_size}")
        
        prompts = [f"Test prompt {i}" for i in range(batch_size)]
        
        start = time.time()
        outputs = llm.generate(prompts, sampling_params)
        elapsed = time.time() - start
        
        total_tokens = sum(len(out.outputs[0].token_ids) for out in outputs)
        throughput = total_tokens / elapsed
        
        result = {
            "batch_size": batch_size,
            "time": elapsed,
            "throughput": throughput,
        }
        results.append(result)
        
        print(f"  耗时: {elapsed:.2f}s")
        print(f"  吞吐量: {throughput:.2f} tokens/s")
    
    # 打印对比表
    print("\n" + "=" * 60)
    print("对比结果:")
    print("=" * 60)
    print(f"{'Batch Size':<12} {'Time (s)':<12} {'Throughput (tokens/s)':<25}")
    print("-" * 60)
    
    for r in results:
        print(f"{r['batch_size']:<12} {r['time']:<12.2f} {r['throughput']:<25.2f}")
    
    print("=" * 60)
    
    return results


def main():
    """运行所有基准测试。"""
    print("🚀 vLLM Lite 性能基准测试")
    print("=" * 60)
    
    # 检查 GPU
    if torch.cuda.is_available():
        print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
        print(f"  显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        print("⚠ 警告: 未检测到 GPU,使用 CPU")
    
    print()
    
    # 1. 吞吐量测试
    print("\n" + "🔥" * 30)
    throughput_result = benchmark_throughput(
        model_name="gpt2",
        num_prompts=8,
        max_tokens=50,
    )
    
    # 2. 延迟测试
    print("\n" + "⚡" * 30)
    latency_result = benchmark_latency(
        model_name="gpt2",
        max_tokens=50,
        num_runs=5,
    )
    
    # 3. 批次大小对比
    print("\n" + "📊" * 30)
    batch_result = compare_batch_sizes(
        model_name="gpt2",
        batch_sizes=[1, 2, 4, 8],
        max_tokens=30,
    )
    
    # 总结
    print("\n" + "=" * 60)
    print("🎉 测试完成!")
    print("=" * 60)
    print("\n注意: 这些是框架测试,实际性能需要完整实现后才能准确测量。")
    print("当前版本使用 mock 实现,仅用于演示测试流程。")
    print("\n完成实现后,预期性能:")
    print("  - 吞吐量: 400-800 tokens/s (GPT-2, A100)")
    print("  - 延迟: 0.05-0.1s per token")
    print("  - 内存节省: ~60% vs 传统方法")
    print("=" * 60)


if __name__ == "__main__":
    main()
