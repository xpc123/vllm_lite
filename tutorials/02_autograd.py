"""
教程 2: PyTorch 自动求导机制
===========================

本教程涵盖:
1. 计算图和自动求导基础
2. requires_grad 和 backward()
3. 自定义 autograd Function
4. 梯度累积和清零
5. 在 LLM 推理中禁用梯度的重要性

虽然推理不需要求导，但理解这些概念有助于:
- 理解内存管理
- 优化推理性能
- 未来的微调工作
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def section_1_basics():
    """第一节: 自动求导基础"""
    print("=" * 60)
    print("第一节: 自动求导基础")
    print("=" * 60)
    
    # 1.1 requires_grad
    print("\n1.1 requires_grad 属性:")
    x = torch.tensor([2.0, 3.0], requires_grad=True)
    print(f"x = {x}")
    print(f"x.requires_grad = {x.requires_grad}")
    
    # 1.2 前向计算构建计算图
    print("\n1.2 前向计算:")
    y = x * 2
    z = y.sum()
    print(f"y = x * 2 = {y}")
    print(f"z = sum(y) = {z}")
    print(f"z.grad_fn = {z.grad_fn}")  # 记录了如何计算得到 z
    
    # 1.3 反向传播
    print("\n1.3 反向传播 (backward):")
    z.backward()
    print(f"dz/dx = {x.grad}")  # 应该是 [2, 2]
    
    # 1.4 计算图可视化
    print("\n1.4 计算图结构:")
    print("""
    x (requires_grad=True)
    │
    ├─> y = x * 2  (MulBackward)
    │
    └─> z = sum(y) (SumBackward)
    
    backward() 时，梯度从 z 反向传播到 x
    """)


def section_2_neural_network():
    """第二节: 神经网络中的自动求导"""
    print("\n" + "=" * 60)
    print("第二节: 神经网络中的自动求导")
    print("=" * 60)
    
    # 2.1 简单的线性层
    print("\n2.1 简单线性层:")
    
    # 创建一个简单的线性层
    linear = nn.Linear(4, 2)
    print(f"权重形状: {linear.weight.shape}")
    print(f"权重 requires_grad: {linear.weight.requires_grad}")
    
    # 前向传播
    x = torch.randn(3, 4)  # batch=3, features=4
    y = linear(x)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {y.shape}")
    
    # 计算损失并反向传播
    loss = y.sum()
    loss.backward()
    print(f"权重梯度形状: {linear.weight.grad.shape}")
    
    # 2.2 梯度累积
    print("\n2.2 梯度累积问题:")
    
    # 再次前向传播和反向传播
    y2 = linear(x)
    loss2 = y2.sum()
    loss2.backward()
    
    print("⚠️ 梯度会累积! 需要手动清零:")
    print(f"累积后的梯度范围: [{linear.weight.grad.min():.2f}, {linear.weight.grad.max():.2f}]")
    
    # 正确做法
    linear.zero_grad()  # 或 optimizer.zero_grad()
    y3 = linear(x)
    loss3 = y3.sum()
    loss3.backward()
    print(f"清零后重新计算的梯度范围: [{linear.weight.grad.min():.2f}, {linear.weight.grad.max():.2f}]")


def section_3_custom_autograd():
    """第三节: 自定义 autograd Function"""
    print("\n" + "=" * 60)
    print("第三节: 自定义 autograd Function")
    print("=" * 60)
    
    print("""
    自定义 Function 允许你定义:
    1. forward(): 前向计算
    2. backward(): 反向传播（梯度计算）
    
    这在实现自定义 CUDA kernel 时非常有用!
    """)
    
    # 3.1 自定义 ReLU
    class MyReLU(torch.autograd.Function):
        """自定义 ReLU 实现"""
        
        @staticmethod
        def forward(ctx, input):
            """前向传播
            
            Args:
                ctx: 上下文，用于保存反向传播需要的信息
                input: 输入 tensor
            """
            # 保存用于 backward 的信息
            ctx.save_for_backward(input)
            # 返回 ReLU 结果
            return input.clamp(min=0)
        
        @staticmethod
        def backward(ctx, grad_output):
            """反向传播
            
            Args:
                ctx: 上下文
                grad_output: 从后续层传来的梯度
            """
            # 获取保存的信息
            input, = ctx.saved_tensors
            # 计算梯度: ReLU 的导数是阶跃函数
            grad_input = grad_output.clone()
            grad_input[input < 0] = 0
            return grad_input
    
    # 使用自定义 ReLU
    print("\n3.1 自定义 ReLU 示例:")
    x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], requires_grad=True)
    
    # 使用自定义函数
    my_relu = MyReLU.apply
    y = my_relu(x)
    
    print(f"输入: {x.data}")
    print(f"ReLU 输出: {y.data}")
    
    # 反向传播
    y.sum().backward()
    print(f"梯度: {x.grad}")  # 负数位置梯度为0
    
    # 3.2 PagedAttention 中的应用
    print("\n📌 在 PagedAttention 中的应用:")
    print("""
    PagedAttention 的 CUDA kernel 可以用类似方式包装:
    
    class PagedAttentionFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, query, key_cache, value_cache, ...):
            # 调用 CUDA kernel
            output = paged_attention_cuda(query, key_cache, ...)
            ctx.save_for_backward(query, key_cache, value_cache)
            return output
        
        @staticmethod
        def backward(ctx, grad_output):
            # 推理时通常不需要 backward
            raise NotImplementedError("推理模式不支持反向传播")
    """)


def section_4_inference_mode():
    """第四节: 推理模式优化"""
    print("\n" + "=" * 60)
    print("第四节: 推理模式优化 (关键!)")
    print("=" * 60)
    
    # 4.1 为什么要禁用梯度
    print("\n4.1 为什么推理时要禁用梯度:")
    print("""
    1. 节省内存: 不需要存储中间结果用于反向传播
    2. 提高速度: 不需要构建计算图
    3. 避免错误: 推理结果不应该有梯度
    """)
    
    # 4.2 三种禁用梯度的方法
    print("\n4.2 三种禁用梯度的方法:")
    
    model = nn.Linear(100, 100)
    x = torch.randn(10, 100)
    
    # 方法1: torch.no_grad()
    print("\n方法1: torch.no_grad()")
    with torch.no_grad():
        y1 = model(x)
        print(f"  requires_grad: {y1.requires_grad}")  # False
    
    # 方法2: torch.inference_mode() - 推荐!
    print("\n方法2: torch.inference_mode() [推荐!]")
    with torch.inference_mode():
        y2 = model(x)
        print(f"  requires_grad: {y2.requires_grad}")  # False
    
    # 方法3: tensor.detach()
    print("\n方法3: tensor.detach()")
    y3 = model(x)
    y3_detached = y3.detach()
    print(f"  原始 requires_grad: {y3.requires_grad}")  # True
    print(f"  detach 后: {y3_detached.requires_grad}")  # False
    
    # 4.3 性能对比
    print("\n4.3 性能对比:")
    import time
    
    large_model = nn.Sequential(
        nn.Linear(1024, 1024),
        nn.ReLU(),
        nn.Linear(1024, 1024),
        nn.ReLU(),
        nn.Linear(1024, 1024),
    )
    large_x = torch.randn(64, 1024)
    
    # 预热
    _ = large_model(large_x)
    
    # 有梯度
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    start = time.perf_counter()
    for _ in range(100):
        y = large_model(large_x)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    with_grad_time = time.perf_counter() - start
    
    # 无梯度
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    start = time.perf_counter()
    with torch.inference_mode():
        for _ in range(100):
            y = large_model(large_x)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    no_grad_time = time.perf_counter() - start
    
    print(f"有梯度: {with_grad_time:.4f}s")
    print(f"无梯度: {no_grad_time:.4f}s")
    print(f"加速比: {with_grad_time / no_grad_time:.2f}x")


def section_5_vllm_patterns():
    """第五节: vLLM 中的常见模式"""
    print("\n" + "=" * 60)
    print("第五节: vLLM 中的常见模式")
    print("=" * 60)
    
    print("""
    5.1 模型加载和推理设置:
    
    ```python
    # 1. 加载模型
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,  # 使用半精度
    )
    
    # 2. 移动到 GPU
    model = model.cuda()
    
    # 3. 设置为评估模式 (禁用 dropout 等)
    model.eval()
    
    # 4. 推理循环
    with torch.inference_mode():
        for batch in batches:
            logits = model(batch)
            next_tokens = sample(logits)
    ```
    
    5.2 KV Cache 更新 (无需梯度):
    
    ```python
    with torch.inference_mode():
        # 计算新的 key, value
        key = self.k_proj(hidden_states)
        value = self.v_proj(hidden_states)
        
        # 原地更新 cache (高效)
        kv_cache[block_id, 0, :, slot, :] = key
        kv_cache[block_id, 1, :, slot, :] = value
    ```
    
    5.3 采样 (可能需要梯度):
    
    ```python
    # 某些高级采样可能需要梯度 (如 Gumbel-Softmax)
    # 但普通推理不需要
    
    with torch.inference_mode():
        probs = F.softmax(logits / temperature, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
    ```
    """)


def main():
    """运行所有教程章节"""
    print("🚀 PyTorch 自动求导机制教程")
    print("=" * 60)
    
    section_1_basics()
    section_2_neural_network()
    section_3_custom_autograd()
    section_4_inference_mode()
    section_5_vllm_patterns()
    
    print("\n" + "=" * 60)
    print("✅ 教程完成!")
    print("=" * 60)
    print("""
    📚 关键收获:
    
    1. 推理时必须禁用梯度:
       - 使用 model.eval()
       - 使用 torch.inference_mode() 或 torch.no_grad()
    
    2. inference_mode() 比 no_grad() 更快
    
    3. 自定义 autograd.Function 可用于包装 CUDA kernel
    
    4. 原地操作节省内存但要小心梯度问题
    
    📚 下一步学习:
    - 03_attention_mechanism.py: 注意力机制实现
    """)


if __name__ == "__main__":
    main()
