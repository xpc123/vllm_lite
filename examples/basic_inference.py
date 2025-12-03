"""
基础推理示例

演示如何使用 vLLM Lite 进行简单的文本生成。
"""
from vllm_lite import LLM, SamplingParams


def main():
    """基础推理示例。"""
    print("=" * 50)
    print("vLLM Lite - 基础推理示例")
    print("=" * 50)
    
    # 1. 初始化模型
    print("\n[1] 加载模型...")
    llm = LLM(model="gpt2")
    print("✓ 模型加载完成!")
    
    # 2. 准备输入
    prompts = [
        "Hello, my name is",
        "The future of AI is",
        "Once upon a time",
    ]
    
    # 3. 设置采样参数
    sampling_params = SamplingParams(
        temperature=0.8,
        top_p=0.95,
        max_tokens=50,
    )
    
    print(f"\n[2] 生成参数:")
    print(f"   - Temperature: {sampling_params.temperature}")
    print(f"   - Top-P: {sampling_params.top_p}")
    print(f"   - Max tokens: {sampling_params.max_tokens}")
    
    # 4. 生成文本
    print(f"\n[3] 开始生成...")
    print("=" * 50)
    
    outputs = llm.generate(prompts, sampling_params)
    
    # 5. 打印结果
    for i, output in enumerate(outputs, 1):
        print(f"\n示例 {i}:")
        print(f"输入:  {output.prompt}")
        print(f"输出:  {output.outputs[0].text}")
        print("-" * 50)
    
    print("\n✓ 生成完成!")


if __name__ == "__main__":
    main()
