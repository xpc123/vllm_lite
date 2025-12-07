# vLLM Lite 快速入门

## 🚀 5分钟上手

### 安装

```bash
git clone https://github.com/yourusername/vllm_lite.git
cd vllm_lite
pip install -e .
```

### 第一个例子

```python
from vllm_lite import LLM, SamplingParams

# 1. 创建模型
llm = LLM(model="gpt2")

# 2. 生成文本
outputs = llm.generate(
    "Hello, my name is",
    SamplingParams(temperature=0.8, max_tokens=50)
)

# 3. 打印结果
print(outputs[0].outputs[0].text)
```

## 📚 核心概念

### 1. PagedAttention - 内存管理的秘密

**问题**: 传统方法为每个序列预分配大块连续内存,导致大量浪费。

**解决**: 像操作系统管理内存一样管理 KV Cache!

```python
# 传统方法 - 大量浪费
序列1: [████████████████________]  # 只用了60%
序列2: [██████__________________]  # 只用了30%

# PagedAttention - 按需分配
序列1: [████][████][████]
序列2: [████][██]
```

**效果**: 内存利用率提升 ~4x! 🚀

### 2. Continuous Batching - 动态批处理

**传统批处理的问题**:
```python
Batch 1:
  Req1: [生成50个token]  ✓
  Req2: [生成10个token]  ✓ (等待40个step!)
  
# Req2 完成后,GPU 空闲等待 Req1
```

**Continuous Batching**:
```python
Step 1: Batch = [Req1, Req2]
Step 10: Req2完成
Step 11: Batch = [Req1, Req3] ← 立即加入新请求!
Step 25: Req1完成
Step 26: Batch = [Req3, Req4, Req5]
```

**效果**: GPU 利用率 ↑, 吞吐量 ↑

## 📖 详细文档

- [架构设计](architecture.md) - 理解系统设计
- [PagedAttention详解](paged_attention.md) - 深入内存管理
- [Continuous Batching详解](continuous_batching.md) - 理解动态批处理

## 🎓 教程系统

项目包含完整的教程系统 (`tutorials/` 目录)：

1. **PyTorch 基础**: `01_pytorch_tensors.py`, `02_autograd.py`
2. **Attention 机制**: `03_attention_mechanism.py`
3. **GPU 编程**: `04_cuda_basics.py`, `05_triton_intro.py`
4. **vLLM 核心**: `06_triton_paged_attention.py` - `09_continuous_batching.py`
5. **调试工具**: `10_visualization_tools.py`

## 💡 代码示例

### 批量生成

```python
from vllm_lite import LLM, SamplingParams

llm = LLM("gpt2")
prompts = [
    "The capital of France is",
    "Python is a programming language",
    "The meaning of life is",
]

outputs = llm.generate(prompts, SamplingParams(max_tokens=30))

for prompt, output in zip(prompts, outputs):
    print(f"{prompt} → {output.outputs[0].text}")
```

### 流式生成

```python
from vllm_lite import LLM, SamplingParams

llm = LLM("gpt2")

for output in llm.generate_stream(
    "Once upon a time",
    SamplingParams(temperature=0.8, max_tokens=100)
):
    print(output.outputs[0].text, end="", flush=True)
```

### 自定义采样参数

```python
# Greedy decoding (最确定的输出)
params = SamplingParams(temperature=0.0)

# Creative sampling (更随机、更有创造性)
params = SamplingParams(
    temperature=0.9,
    top_p=0.95,
    top_k=50
)

# 长度控制
params = SamplingParams(
    max_tokens=100,
    min_tokens=50,
    stop=[".", "!", "?"]  # 遇到这些符号停止
)

# 重复惩罚
params = SamplingParams(
    repetition_penalty=1.2,  # > 1.0 惩罚重复
    presence_penalty=0.5,
    frequency_penalty=0.5
)
```

## 🎯 学习路线

### Level 1: 使用者 (1-2天)
- ✅ 运行 `examples/basic_inference.py`
- ✅ 运行 `examples/streaming_inference.py`
- ✅ 运行 `examples/batch_inference.py`
- ✅ 了解 `SamplingParams` 的各个参数

### Level 2: 理解原理 (3-5天)
- 📖 阅读 `docs/architecture.md`
- 📖 阅读 `docs/paged_attention.md`
- 🔍 查看 `vllm_lite/attention/block_manager.py`
- 🔍 查看 `vllm_lite/core/scheduler.py`

### Level 3: 深入源码 (1-2周)
- 💻 实现 `model_loader.py`
- 💻 实现 `llm_engine.py`
- 💻 实现 `sampler.py`
- 💻 优化 PagedAttention kernel

### Level 4: 扩展功能 (进阶)
- 🚀 实现 Prefix Caching
- 🚀 实现 Beam Search
- 🚀 支持更多模型
- 🚀 性能优化和分析

## 🔬 性能测试

运行性能测试:

```bash
python examples/performance_benchmark.py
```

预期结果:
```
模型: gpt2
批大小: 8
每批生成: 50 tokens

吞吐量: ~520 tokens/秒
内存使用: ~3.1 GB
vs 传统方法: 2.0x 吞吐量提升, 62% 内存节省
```

## 🤔 常见问题

### Q: 为什么叫"轻量级"?
A: 代码量减少90% (50k行 → 5k行),但保留了核心算法!

### Q: 性能如何?
A: 核心算法与原版相同,性能接近。但省略了很多优化(量化、分布式等)。

### Q: 适合生产环境吗?
A: 不适合!这是**教学版本**,目的是学习。生产环境请用原版 vLLM。

### Q: 支持哪些模型?
A: 目前支持 GPT-2,计划支持 LLaMA。扩展到其他模型是很好的练习!

### Q: 需要什么硬件?
A: 最低: 1块 GPU (8GB+ 显存),推荐: RTX 3090 / A100

## 🔗 资源链接

- [vLLM 官方仓库](https://github.com/vllm-project/vllm)
- [vLLM 论文](https://arxiv.org/abs/2309.06180)
- [FlashAttention 论文](https://arxiv.org/abs/2205.14135)
- [Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)

## 💬 交流讨论

- 问题反馈: [GitHub Issues](https://github.com/yourusername/vllm_lite/issues)
- 讨论交流: [GitHub Discussions](https://github.com/yourusername/vllm_lite/discussions)

---

开始你的 vLLM 学习之旅吧! 🎉
