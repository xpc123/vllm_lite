"""
流式生成示例

演示如何使用流式输出,逐token生成文本。
"""
from vllm_lite import LLM, SamplingParams
import sys


def main():
    """流式生成示例。"""
    print("=" * 50)
    print("vLLM Lite - 流式生成示例")
    print("=" * 50)
    
    # 1. 初始化模型
    print("\n[1] 加载模型...")
    llm = LLM(model="gpt2")
    print("✓ 模型加载完成!")
    
    # 2. 设置采样参数
    sampling_params = SamplingParams(
        temperature=0.8,
        top_p=0.95,
        max_tokens=100,
    )
    
    # 3. 流式生成
    prompt = "Once upon a time in a land far away"
    
    print(f"\n[2] 输入: {prompt}")
    print(f"[3] 生成中...\n")
    print("-" * 50)
    
    # 逐token输出
    for output in llm.generate_stream(prompt, sampling_params):
        # 获取最新生成的文本
        text = output.outputs[0].text
        print(text, end="", flush=True)
    
    print("\n" + "-" * 50)
    print("\n✓ 生成完成!")


if __name__ == "__main__":
    main()
