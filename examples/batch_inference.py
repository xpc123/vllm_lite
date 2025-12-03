"""
批量推理示例

演示如何高效地批量处理多个请求。
"""
from vllm_lite import LLM, SamplingParams
import time


def main():
    """批量推理示例。"""
    print("=" * 50)
    print("vLLM Lite - 批量推理示例")
    print("=" * 50)
    
    # 1. 初始化模型
    print("\n[1] 加载模型...")
    llm = LLM(model="gpt2")
    print("✓ 模型加载完成!")
    
    # 2. 准备大量输入
    prompts = [
        "The capital of France is",
        "Python is a programming language that",
        "Machine learning is",
        "The universe began with",
        "Artificial intelligence will",
        "Climate change is",
        "The secret to happiness is",
        "In the future, humans will",
    ]
    
    sampling_params = SamplingParams(
        temperature=0.7,
        max_tokens=30,
    )
    
    print(f"\n[2] 批量大小: {len(prompts)}")
    print(f"[3] 开始批量生成...")
    
    # 3. 批量生成并计时
    start_time = time.time()
    outputs = llm.generate(prompts, sampling_params)
    end_time = time.time()
    
    # 4. 打印结果
    print("\n" + "=" * 50)
    for i, output in enumerate(outputs, 1):
        print(f"\n[{i}] {output.prompt}")
        print(f"    → {output.outputs[0].text}")
    
    # 5. 性能统计
    elapsed = end_time - start_time
    total_tokens = sum(len(out.outputs[0].token_ids) for out in outputs)
    throughput = total_tokens / elapsed
    
    print("\n" + "=" * 50)
    print(f"性能统计:")
    print(f"  - 总耗时: {elapsed:.2f}秒")
    print(f"  - 生成token数: {total_tokens}")
    print(f"  - 吞吐量: {throughput:.2f} tokens/秒")
    print(f"  - 平均延迟: {elapsed/len(prompts):.2f}秒/请求")


if __name__ == "__main__":
    main()
