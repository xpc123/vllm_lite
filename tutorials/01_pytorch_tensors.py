"""
教程 1: PyTorch Tensor 基础
==========================

本教程涵盖:
1. Tensor 创建和基本操作
2. 设备管理 (CPU/GPU)
3. 内存布局和视图
4. 广播机制
5. 在 LLM 推理中的应用

这些是理解 vLLM 实现的基础。
"""

import torch
import numpy as np


def section_1_tensor_creation():
    """第一节: Tensor 创建方法"""
    print("=" * 60)
    print("第一节: Tensor 创建方法")
    print("=" * 60)
    
    # 1.1 从数据创建
    print("\n1.1 从数据创建 Tensor:")
    data = [[1, 2, 3], [4, 5, 6]]
    tensor_from_list = torch.tensor(data)
    print(f"从列表创建: {tensor_from_list}")
    print(f"形状: {tensor_from_list.shape}, 数据类型: {tensor_from_list.dtype}")
    
    # 1.2 指定数据类型
    print("\n1.2 指定数据类型:")
    float_tensor = torch.tensor(data, dtype=torch.float32)
    print(f"Float32 Tensor: {float_tensor}")
    
    # LLM 中常用的数据类型
    print("\n📌 LLM 推理中常用的数据类型:")
    print("  - torch.float32 (FP32): 高精度，内存占用大")
    print("  - torch.float16 (FP16): 推理常用，速度快")
    print("  - torch.bfloat16 (BF16): 训练常用，数值稳定")
    
    # 1.3 特殊 Tensor
    print("\n1.3 特殊 Tensor 创建:")
    zeros = torch.zeros(2, 3)
    ones = torch.ones(2, 3)
    rand = torch.rand(2, 3)  # 均匀分布 [0, 1)
    randn = torch.randn(2, 3)  # 标准正态分布
    
    print(f"zeros:\n{zeros}")
    print(f"ones:\n{ones}")
    print(f"rand (均匀分布):\n{rand}")
    print(f"randn (正态分布):\n{randn}")
    
    # 1.4 在 LLM 中的应用: KV Cache 初始化
    print("\n📌 实际应用: KV Cache 初始化")
    print("在 vLLM 中，KV Cache 使用 zeros 初始化:")
    
    num_blocks = 100
    num_kv_heads = 8
    block_size = 16
    head_dim = 64
    
    # 这就是 PagedAttention 中 KV Cache 的形状
    kv_cache = torch.zeros(
        num_blocks,     # 物理块数量
        2,              # Key 和 Value
        num_kv_heads,   # KV 头数
        block_size,     # 每块 token 数
        head_dim,       # 每头维度
        dtype=torch.float16
    )
    print(f"KV Cache 形状: {kv_cache.shape}")
    print(f"内存占用: {kv_cache.numel() * 2 / 1024 / 1024:.2f} MB (FP16)")


def section_2_device_management():
    """第二节: 设备管理"""
    print("\n" + "=" * 60)
    print("第二节: 设备管理 (CPU/GPU)")
    print("=" * 60)
    
    # 2.1 检查 CUDA 可用性
    print("\n2.1 检查 CUDA 可用性:")
    cuda_available = torch.cuda.is_available()
    print(f"CUDA 可用: {cuda_available}")
    
    if cuda_available:
        print(f"GPU 数量: {torch.cuda.device_count()}")
        print(f"当前 GPU: {torch.cuda.current_device()}")
        print(f"GPU 名称: {torch.cuda.get_device_name(0)}")
    
    # 2.2 创建 GPU Tensor
    print("\n2.2 设备上创建 Tensor:")
    cpu_tensor = torch.tensor([1, 2, 3])
    print(f"CPU Tensor: {cpu_tensor}, device: {cpu_tensor.device}")
    
    if cuda_available:
        gpu_tensor = torch.tensor([1, 2, 3], device='cuda')
        print(f"GPU Tensor: {gpu_tensor}, device: {gpu_tensor.device}")
        
        # 2.3 设备间移动
        print("\n2.3 设备间移动:")
        moved_to_gpu = cpu_tensor.to('cuda')
        moved_to_cpu = gpu_tensor.to('cpu')
        print(f"CPU -> GPU: {moved_to_gpu.device}")
        print(f"GPU -> CPU: {moved_to_cpu.device}")
        
        # 使用 .cuda() 和 .cpu() 快捷方法
        print(f"使用 .cuda(): {cpu_tensor.cuda().device}")
    
    # 2.4 在 LLM 中的应用
    print("\n📌 实际应用: 模型和数据放置")
    print("""
    在 vLLM 中:
    - 模型权重: GPU
    - KV Cache: GPU (主要) + CPU (换出)
    - 输入 token IDs: CPU -> GPU
    - 输出 logits: GPU -> CPU (采样后)
    
    代码示例:
    ```python
    # 模型加载到 GPU
    model = model.to('cuda')
    model.eval()
    
    # 输入处理
    input_ids = tokenizer.encode(prompt)  # CPU
    input_ids = torch.tensor(input_ids, device='cuda')  # -> GPU
    
    # 推理
    with torch.no_grad():
        logits = model(input_ids)  # GPU 计算
    
    # 采样 (可在 GPU 或 CPU)
    next_token = torch.argmax(logits[:, -1, :], dim=-1)
    ```
    """)


def section_3_memory_layout():
    """第三节: 内存布局和视图"""
    print("\n" + "=" * 60)
    print("第三节: 内存布局和视图")
    print("=" * 60)
    
    # 3.1 连续内存
    print("\n3.1 连续内存 (Contiguous):")
    x = torch.arange(12).reshape(3, 4)
    print(f"原始 Tensor:\n{x}")
    print(f"是否连续: {x.is_contiguous()}")
    print(f"步长 (stride): {x.stride()}")
    
    # 3.2 转置破坏连续性
    print("\n3.2 转置操作:")
    x_t = x.t()  # 转置
    print(f"转置后:\n{x_t}")
    print(f"是否连续: {x_t.is_contiguous()}")
    print(f"步长: {x_t.stride()}")
    
    # 恢复连续性
    x_t_contig = x_t.contiguous()
    print(f"调用 contiguous() 后是否连续: {x_t_contig.is_contiguous()}")
    
    # 3.3 视图操作 (不复制数据)
    print("\n3.3 视图操作 (共享内存):")
    original = torch.arange(6)
    view = original.view(2, 3)
    print(f"原始: {original}")
    print(f"视图: {view}")
    
    # 修改视图会影响原始数据
    view[0, 0] = 100
    print(f"修改视图后，原始数据: {original}")
    
    # 3.4 在 LLM 中的应用
    print("\n📌 实际应用: Attention 中的 reshape")
    print("""
    在 Transformer 的多头注意力中，需要频繁 reshape:
    
    # 输入: [batch, seq_len, hidden_size]
    # 目标: [batch, num_heads, seq_len, head_dim]
    
    batch, seq_len, hidden = 2, 10, 768
    num_heads, head_dim = 12, 64
    
    x = torch.randn(batch, seq_len, hidden)
    
    # 方法1: view + transpose
    x_heads = x.view(batch, seq_len, num_heads, head_dim)
    x_heads = x_heads.transpose(1, 2)  # [batch, heads, seq, dim]
    
    # 方法2: reshape + permute
    x_heads = x.reshape(batch, seq_len, num_heads, head_dim)
    x_heads = x_heads.permute(0, 2, 1, 3)
    """)
    
    # 实际演示
    batch, seq_len, hidden = 2, 10, 768
    num_heads, head_dim = 12, 64
    x = torch.randn(batch, seq_len, hidden)
    
    x_heads = x.view(batch, seq_len, num_heads, head_dim).transpose(1, 2)
    print(f"输入形状: {x.shape}")
    print(f"多头形状: {x_heads.shape}")


def section_4_broadcasting():
    """第四节: 广播机制"""
    print("\n" + "=" * 60)
    print("第四节: 广播机制 (Broadcasting)")
    print("=" * 60)
    
    # 4.1 基本广播
    print("\n4.1 基本广播:")
    a = torch.tensor([[1, 2, 3],
                      [4, 5, 6]])  # shape: [2, 3]
    b = torch.tensor([10, 20, 30])  # shape: [3]
    
    result = a + b
    print(f"a (2x3):\n{a}")
    print(f"b (3,): {b}")
    print(f"a + b:\n{result}")
    
    # 4.2 广播规则
    print("\n4.2 广播规则:")
    print("""
    规则: 从右向左对齐维度，满足以下条件可广播:
    1. 维度相等
    2. 其中一个维度为 1
    
    示例:
    [2, 3, 4] + [   3, 4] -> [2, 3, 4]  ✓
    [2, 3, 4] + [   1, 4] -> [2, 3, 4]  ✓
    [2, 3, 4] + [   3, 1] -> [2, 3, 4]  ✓
    [2, 3, 4] + [   2, 4] -> 错误!       ✗
    """)
    
    # 4.3 在 LLM 中的应用: Attention Mask
    print("\n📌 实际应用: Attention Mask 广播")
    
    batch, num_heads, seq_len = 2, 8, 10
    
    # Attention scores: [batch, heads, seq, seq]
    attn_scores = torch.randn(batch, num_heads, seq_len, seq_len)
    
    # Causal mask: [1, 1, seq, seq] - 广播到所有 batch 和 heads
    causal_mask = torch.triu(
        torch.ones(seq_len, seq_len) * float('-inf'),
        diagonal=1
    )
    causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)
    
    print(f"Attention scores 形状: {attn_scores.shape}")
    print(f"Causal mask 形状: {causal_mask.shape}")
    
    masked_scores = attn_scores + causal_mask
    print(f"Masked scores 形状: {masked_scores.shape}")
    print("Mask 自动广播到所有 batch 和 heads!")


def section_5_efficient_operations():
    """第五节: 高效操作"""
    print("\n" + "=" * 60)
    print("第五节: 高效 Tensor 操作")
    print("=" * 60)
    
    # 5.1 原地操作
    print("\n5.1 原地操作 (节省内存):")
    x = torch.tensor([1.0, 2.0, 3.0])
    print(f"原始: {x}")
    
    x.add_(10)  # 原地加法，注意下划线后缀
    print(f"x.add_(10): {x}")
    
    x.mul_(2)   # 原地乘法
    print(f"x.mul_(2): {x}")
    
    print("📌 原地操作节省内存，但可能影响自动求导!")
    
    # 5.2 索引和切片
    print("\n5.2 高级索引:")
    x = torch.arange(20).reshape(4, 5)
    print(f"原始:\n{x}")
    
    # 花式索引
    indices = torch.tensor([0, 2, 3])
    selected = x[indices]
    print(f"选择行 [0, 2, 3]:\n{selected}")
    
    # 5.3 scatter 和 gather (PagedAttention 核心操作!)
    print("\n5.3 gather 操作 (PagedAttention 核心!):")
    
    # 模拟从 KV Cache 中按 block table 读取
    num_blocks = 8
    block_size = 4
    hidden_dim = 3
    
    # 假设的 KV Cache
    kv_cache = torch.arange(num_blocks * block_size * hidden_dim).reshape(
        num_blocks, block_size, hidden_dim
    ).float()
    print(f"KV Cache 形状: {kv_cache.shape}")
    
    # Block table: 序列使用的物理块 ID
    block_table = torch.tensor([2, 5, 1])  # 使用块 2, 5, 1
    
    # 从 cache 中 gather 这些块
    selected_blocks = kv_cache[block_table]
    print(f"Block table: {block_table}")
    print(f"选中的块形状: {selected_blocks.shape}")
    print("这就是 PagedAttention 中读取 KV Cache 的核心操作!")
    
    # 5.4 torch.no_grad()
    print("\n5.4 推理模式优化:")
    print("""
    # 推理时禁用梯度计算，节省内存和时间
    model.eval()
    
    with torch.no_grad():
        outputs = model(inputs)
    
    # 或使用 inference_mode (更快)
    with torch.inference_mode():
        outputs = model(inputs)
    """)


def main():
    """运行所有教程章节"""
    print("🚀 PyTorch Tensor 基础教程")
    print("=" * 60)
    print("本教程是 vLLM Lite 学习系列的第一部分")
    print("=" * 60)
    
    section_1_tensor_creation()
    section_2_device_management()
    section_3_memory_layout()
    section_4_broadcasting()
    section_5_efficient_operations()
    
    print("\n" + "=" * 60)
    print("✅ 教程完成!")
    print("=" * 60)
    print("""
    📚 下一步学习:
    - 02_autograd.py: 自动求导机制
    - 03_attention_mechanism.py: 注意力机制实现
    
    💡 关键收获:
    1. LLM 推理使用 FP16/BF16 节省内存
    2. KV Cache 需要高效的内存管理
    3. gather/scatter 是 PagedAttention 的核心
    4. 推理时使用 no_grad/inference_mode
    """)


if __name__ == "__main__":
    main()
