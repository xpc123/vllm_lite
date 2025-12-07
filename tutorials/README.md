# vLLM Lite 教程

本教程旨在帮助您理解大模型推理引擎的核心概念和实现。

## 📚 教程目录

### 第一部分：PyTorch 基础 (01-03)
| 教程 | 主题 | 描述 |
|------|------|------|
| [01_pytorch_tensors.py](01_pytorch_tensors.py) | Tensor 操作 | 张量创建、运算、广播机制 |
| [02_autograd.py](02_autograd.py) | 自动求导 | 计算图、反向传播、梯度计算 |
| [03_attention_mechanism.py](03_attention_mechanism.py) | 注意力机制 | Self-Attention、Multi-Head Attention |

### 第二部分：CUDA/Triton 编程 (04-06)
| 教程 | 主题 | 描述 |
|------|------|------|
| [04_cuda_basics.py](04_cuda_basics.py) | GPU 并行 | CUDA 编程模型、线程层次 |
| [05_triton_intro.py](05_triton_intro.py) | Triton 入门 | Triton 编程基础、kernel 编写 |
| [06_triton_paged_attention.py](06_triton_paged_attention.py) | PagedAttention | Triton 实现 PagedAttention |

### 第三部分：vLLM 核心概念 (07-10)
| 教程 | 主题 | 描述 |
|------|------|------|
| [07_kv_cache.py](07_kv_cache.py) | KV Cache | 为什么需要缓存、GQA/MQA 优化 |
| [08_complete_inference.py](08_complete_inference.py) | 推理流程 | Prefill/Decode、调度器、内存管理 |
| [09_continuous_batching.py](09_continuous_batching.py) | 连续批处理 | 动态 batching、调度策略 |
| [10_visualization_tools.py](10_visualization_tools.py) | 调试工具 | 可视化、性能分析、追踪 |

## 🚀 快速开始

```bash
# 确保在项目根目录
cd vllm_lite

# 安装依赖
pip install -e .

# 运行教程
python tutorials/01_pytorch_tensors.py
```

## 📖 学习路径

建议按照以下顺序学习:

```
┌─────────────────────────────────────────────────────────────────┐
│                        学习路径                                  │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Stage 1: PyTorch 基础 (2-3 小时)                               │
│  ┌──────────┐   ┌──────────┐   ┌──────────────┐                │
│  │ Tensor   │ → │ Autograd │ → │  Attention   │                │
│  └──────────┘   └──────────┘   └──────────────┘                │
│                                                                 │
│  Stage 2: GPU 编程 (3-4 小时)                                   │
│  ┌──────────┐   ┌──────────┐   ┌──────────────┐                │
│  │  CUDA    │ → │  Triton  │ → │ PagedAttn    │                │
│  │  Basics  │   │  Intro   │   │ Triton       │                │
│  └──────────┘   └──────────┘   └──────────────┘                │
│                                                                 │
│  Stage 3: vLLM 核心 (4-5 小时)                                  │
│  ┌──────────┐   ┌──────────┐   ┌──────────────┐                │
│  │ KV Cache │ → │ Inference│ → │ Continuous   │                │
│  │          │   │  Flow    │   │ Batching     │                │
│  └──────────┘   └──────────┘   └──────────────┘                │
│                       ↓                                         │
│              ┌──────────────┐                                   │
│              │ Debug Tools  │                                   │
│              └──────────────┘                                   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## 🎯 学习目标

完成本教程后，您将能够:

1. **理解 PyTorch 核心**
   - 熟练使用 Tensor 操作
   - 理解自动求导机制
   - 实现各种 Attention 变体

2. **掌握 GPU 编程基础**
   - 理解 CUDA 并行编程模型
   - 使用 Triton 编写高效 kernel
   - 实现 PagedAttention kernel

3. **深入 vLLM 架构**
   - 理解 KV Cache 管理
   - 掌握 PagedAttention 原理
   - 实现 Continuous Batching 调度
   - 使用调试工具分析性能

## 💡 使用提示

### 运行单个教程
```bash
python tutorials/07_kv_cache.py
```

### 在 Jupyter 中学习
```python
# 导入教程模块并运行特定章节
import sys
sys.path.append('tutorials')

from 07_kv_cache import section_1_why_kv_cache
section_1_why_kv_cache()
```

### 调试和实验
```python
# 使用调试工具
from vllm_lite.debug import VLLMDebugger

debugger = VLLMDebugger()
# ... 进行实验 ...
print(debugger.full_report())
```

## 📁 相关资源

- [主项目 README](../README.md)
- [架构文档](../docs/architecture.md)
- [PagedAttention 详解](../docs/paged_attention.md)
- [Continuous Batching 详解](../docs/continuous_batching.md)

## ❓ 常见问题

**Q: 没有 GPU 可以学习吗?**

A: 可以! 大部分教程都支持 CPU 模式。Triton 相关的代码会展示概念和伪代码。

**Q: 需要多少背景知识?**

A: 建议具备:
- Python 基础
- 基本的线性代数知识
- 对 Transformer 架构有基本了解

**Q: 如何获取帮助?**

A: 每个教程文件都包含详细注释和讲解。如有问题，可以查看 [issues](https://github.com/your-repo/issues)。
