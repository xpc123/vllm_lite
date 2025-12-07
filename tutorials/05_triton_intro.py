"""
教程 5: Triton 编程入门
=====================

本教程涵盖:
1. Triton 简介和优势
2. Triton 编程模型
3. 第一个 Triton Kernel: 向量加法
4. Triton 内存操作
5. 矩阵乘法 Kernel

Triton 是编写高效 GPU kernel 的最佳方式之一!
"""

import torch

# 尝试导入 Triton
try:
    import triton
    import triton.language as tl
    TRITON_AVAILABLE = True
except ImportError:
    TRITON_AVAILABLE = False
    print("⚠️ Triton 未安装，将展示概念和伪代码")
    print("安装: pip install triton")


def section_1_introduction():
    """第一节: Triton 简介"""
    print("=" * 60)
    print("第一节: Triton 简介")
    print("=" * 60)
    
    print("""
    什么是 Triton?
    ─────────────
    Triton 是 OpenAI 开发的 GPU 编程语言和编译器，旨在:
    1. 比 CUDA 更简单
    2. 比 PyTorch 更高效
    3. 自动处理很多底层优化
    
    Triton vs CUDA vs PyTorch:
    
    ┌──────────────┬─────────────────┬──────────────────┐
    │    PyTorch   │     Triton      │      CUDA        │
    ├──────────────┼─────────────────┼──────────────────┤
    │ 最高层       │  中间层          │  最底层          │
    │ 最简单       │  较简单          │  最复杂          │
    │ 性能一般     │  接近最优        │  可达最优        │
    │ 算子组合     │  自定义 kernel   │  自定义 kernel   │
    └──────────────┴─────────────────┴──────────────────┘
    
    为什么用 Triton?
    ───────────────
    1. 比 CUDA 简单得多 (无需手动管理共享内存等)
    2. 编译器自动优化内存访问、并行策略
    3. Python 语法，易于调试
    4. 性能接近手写 CUDA
    
    谁在用?
    ──────
    - vLLM: PagedAttention kernel
    - Flash Attention 2: 高效注意力
    - PyTorch 2.0: torch.compile 后端
    """)


def section_2_programming_model():
    """第二节: Triton 编程模型"""
    print("\n" + "=" * 60)
    print("第二节: Triton 编程模型")
    print("=" * 60)
    
    print("""
    Triton 的编程模型:
    
    ┌─────────────────────────────────────────────────────────┐
    │                      Grid (网格)                        │
    │  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐        │
    │  │  Program 0  │ │  Program 1  │ │  Program 2  │ ...    │
    │  │             │ │             │ │             │        │
    │  │ 处理一个    │ │ 处理一个    │ │ 处理一个    │        │
    │  │ 数据块      │ │ 数据块      │ │ 数据块      │        │
    │  └─────────────┘ └─────────────┘ └─────────────┘        │
    └─────────────────────────────────────────────────────────┘
    
    关键概念:
    
    1. Program (程序实例):
       - 类似 CUDA 的 block
       - 每个 program 处理一块数据
       - 由 program_id 标识
    
    2. 块操作 (Block Operations):
       - Triton 以块为单位操作数据
       - 一次性加载/计算/存储一整块
       - 编译器自动映射到 CUDA threads
    
    3. 指针算术:
       - 使用指针 + 偏移访问数据
       - 类似 C 的指针操作
    """)
    
    print("""
    基本语法:
    
    ```python
    @triton.jit
    def my_kernel(
        # 指针参数
        x_ptr,
        y_ptr,
        output_ptr,
        # 标量参数
        n_elements,
        # 编译时常量
        BLOCK_SIZE: tl.constexpr,
    ):
        # 获取当前 program 的 ID
        pid = tl.program_id(axis=0)
        
        # 计算当前 block 处理的数据范围
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        
        # 边界检查
        mask = offsets < n_elements
        
        # 加载数据
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        
        # 计算
        output = x + y
        
        # 存储结果
        tl.store(output_ptr + offsets, output, mask=mask)
    ```
    """)


def section_3_vector_add():
    """第三节: 第一个 Triton Kernel - 向量加法"""
    print("\n" + "=" * 60)
    print("第三节: 向量加法 Kernel")
    print("=" * 60)
    
    if not TRITON_AVAILABLE:
        print("\n⚠️ Triton 未安装，显示代码结构")
        print("""
        @triton.jit
        def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            # 获取 program ID
            pid = tl.program_id(axis=0)
            
            # 计算偏移
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            
            # 边界掩码
            mask = offsets < n_elements
            
            # 加载、计算、存储
            x = tl.load(x_ptr + offsets, mask=mask)
            y = tl.load(y_ptr + offsets, mask=mask)
            output = x + y
            tl.store(output_ptr + offsets, output, mask=mask)
        """)
        return
    
    # 实际的 Triton kernel
    @triton.jit
    def add_kernel(
        x_ptr,      # 输入 x 的指针
        y_ptr,      # 输入 y 的指针
        output_ptr, # 输出的指针
        n_elements, # 元素总数
        BLOCK_SIZE: tl.constexpr,  # 每个 block 处理的元素数
    ):
        """向量加法 kernel: output = x + y"""
        # 步骤 1: 获取当前 program 的 ID
        pid = tl.program_id(axis=0)
        
        # 步骤 2: 计算当前 block 处理的偏移量
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        
        # 步骤 3: 创建边界掩码 (处理不整除的情况)
        mask = offsets < n_elements
        
        # 步骤 4: 加载数据
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        
        # 步骤 5: 计算
        output = x + y
        
        # 步骤 6: 存储结果
        tl.store(output_ptr + offsets, output, mask=mask)
    
    # 包装函数
    def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """使用 Triton kernel 的向量加法"""
        # 检查输入
        assert x.shape == y.shape
        assert x.is_cuda and y.is_cuda
        
        # 分配输出
        output = torch.empty_like(x)
        n_elements = output.numel()
        
        # 配置 grid
        BLOCK_SIZE = 1024
        grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
        
        # 启动 kernel
        add_kernel[grid](
            x, y, output, n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        
        return output
    
    # 测试
    if torch.cuda.is_available():
        print("\n运行 Triton 向量加法测试:")
        
        size = 100000
        x = torch.rand(size, device='cuda')
        y = torch.rand(size, device='cuda')
        
        # Triton 版本
        output_triton = add(x, y)
        
        # PyTorch 版本
        output_torch = x + y
        
        # 验证正确性
        print(f"向量长度: {size}")
        print(f"最大误差: {(output_triton - output_torch).abs().max():.2e}")
        print("✓ 结果正确!" if torch.allclose(output_triton, output_torch) else "✗ 结果错误!")
        
        # 性能对比
        import time
        
        # 预热
        for _ in range(10):
            _ = add(x, y)
            _ = x + y
        torch.cuda.synchronize()
        
        # Triton 计时
        start = time.perf_counter()
        for _ in range(1000):
            _ = add(x, y)
        torch.cuda.synchronize()
        triton_time = time.perf_counter() - start
        
        # PyTorch 计时
        start = time.perf_counter()
        for _ in range(1000):
            _ = x + y
        torch.cuda.synchronize()
        torch_time = time.perf_counter() - start
        
        print(f"\n性能对比 (1000 次迭代):")
        print(f"Triton: {triton_time * 1000:.2f} ms")
        print(f"PyTorch: {torch_time * 1000:.2f} ms")
    else:
        print("\n⚠️ 需要 CUDA GPU 来运行 Triton kernel")


def section_4_memory_operations():
    """第四节: Triton 内存操作"""
    print("\n" + "=" * 60)
    print("第四节: Triton 内存操作")
    print("=" * 60)
    
    print("""
    Triton 的内存操作:
    
    1. tl.load(ptr, mask=None, other=0.0)
       ──────────────────────────────────
       从内存加载数据
       - ptr: 指针 + 偏移
       - mask: 布尔掩码，False 的位置不加载
       - other: mask=False 时使用的默认值
       
       示例:
       ```python
       # 加载连续数据
       data = tl.load(ptr + offsets, mask=offsets < n)
       
       # 2D 加载 (用于矩阵)
       data = tl.load(ptr + row_offs[:, None] * stride + col_offs[None, :])
       ```
    
    2. tl.store(ptr, value, mask=None)
       ────────────────────────────────
       将数据写入内存
       - ptr: 目标指针 + 偏移
       - value: 要写入的值
       - mask: 布尔掩码，False 的位置不写入
       
       示例:
       ```python
       tl.store(output_ptr + offsets, result, mask=offsets < n)
       ```
    
    3. tl.atomic_add(ptr, value)
       ─────────────────────────
       原子加操作，用于多个 program 更新同一位置
       
       示例:
       ```python
       # 规约求和
       tl.atomic_add(sum_ptr, partial_sum)
       ```
    
    4. 多维索引
       ─────────
       ```python
       # 矩阵元素访问: ptr[row, col]
       # 假设矩阵按行存储，stride 为行宽
       offsets = row_offs[:, None] * stride + col_offs[None, :]
       data = tl.load(ptr + offsets, mask=mask)
       ```
    """)
    
    print("""
    PagedAttention 中的内存操作:
    
    ```python
    # 根据 block table 加载 KV cache
    block_ids = tl.load(block_table_ptr + block_offsets)
    
    # 计算物理地址
    physical_offsets = block_ids * block_size + in_block_offsets
    
    # 加载 keys 和 values
    keys = tl.load(key_cache_ptr + physical_offsets)
    values = tl.load(value_cache_ptr + physical_offsets)
    ```
    
    这就是 "Paged" 的实现方式:
    - 逻辑地址 (block_table) -> 物理地址 (cache 中的实际位置)
    """)


def section_5_matmul():
    """第五节: 矩阵乘法 Kernel"""
    print("\n" + "=" * 60)
    print("第五节: 矩阵乘法 Kernel")
    print("=" * 60)
    
    if not TRITON_AVAILABLE:
        print("\n⚠️ Triton 未安装，显示代码结构")
        print("""
        矩阵乘法是理解 GPU 优化的经典问题:
        C = A @ B
        其中 A: (M, K), B: (K, N), C: (M, N)
        
        优化技巧:
        1. 分块 (Tiling): 将大矩阵分成小块
        2. 数据复用: 每个块被多次使用
        3. 内存合并: 连续线程访问连续内存
        """)
        return
    
    @triton.jit
    def matmul_kernel(
        # 矩阵指针
        a_ptr, b_ptr, c_ptr,
        # 矩阵维度
        M, N, K,
        # 矩阵 stride
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_cm, stride_cn,
        # 块大小
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """
        分块矩阵乘法 kernel
        
        每个 program 计算 C 的一个 BLOCK_M x BLOCK_N 的块
        """
        # 获取当前 program 处理的块位置
        pid_m = tl.program_id(axis=0)
        pid_n = tl.program_id(axis=1)
        
        # 计算该块在 A 和 B 中的起始位置
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        
        # 初始化 A 和 B 的指针
        a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
        b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)
        
        # 累加器初始化为 0
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        
        # 沿 K 维度分块累加
        for k in range(0, K, BLOCK_K):
            # 边界检查
            k_mask = (k + offs_k) < K
            
            # 加载 A 和 B 的当前块
            a = tl.load(a_ptrs, mask=offs_m[:, None] < M, other=0.0)
            b = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0)
            
            # 块矩阵乘法并累加
            acc += tl.dot(a, b)
            
            # 移动到下一个 K 块
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk
        
        # 存储结果
        c_ptrs = c_ptr + (offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn)
        c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, acc, mask=c_mask)
    
    def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """使用 Triton kernel 的矩阵乘法"""
        assert a.dim() == 2 and b.dim() == 2
        assert a.shape[1] == b.shape[0]
        assert a.is_cuda and b.is_cuda
        
        M, K = a.shape
        K, N = b.shape
        
        c = torch.empty((M, N), device=a.device, dtype=a.dtype)
        
        # 块大小
        BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 32
        
        # Grid 配置
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        
        matmul_kernel[grid](
            a, b, c,
            M, N, K,
            a.stride(0), a.stride(1),
            b.stride(0), b.stride(1),
            c.stride(0), c.stride(1),
            BLOCK_M, BLOCK_N, BLOCK_K,
        )
        
        return c
    
    # 测试
    if torch.cuda.is_available():
        print("\n运行 Triton 矩阵乘法测试:")
        
        M, N, K = 512, 512, 512
        a = torch.randn(M, K, device='cuda', dtype=torch.float32)
        b = torch.randn(K, N, device='cuda', dtype=torch.float32)
        
        # Triton 版本
        c_triton = matmul(a, b)
        
        # PyTorch 版本
        c_torch = torch.matmul(a, b)
        
        # 验证
        print(f"矩阵大小: ({M}, {K}) x ({K}, {N})")
        print(f"最大误差: {(c_triton - c_torch).abs().max():.2e}")
        print("✓ 结果正确!" if torch.allclose(c_triton, c_torch, atol=1e-2) else "✗ 结果错误!")
    else:
        print("\n⚠️ 需要 CUDA GPU 来运行 Triton kernel")


def main():
    """运行所有教程章节"""
    print("🚀 Triton 编程入门教程")
    print("=" * 60)
    print(f"Triton 可用: {TRITON_AVAILABLE}")
    print("=" * 60)
    
    section_1_introduction()
    section_2_programming_model()
    section_3_vector_add()
    section_4_memory_operations()
    section_5_matmul()
    
    print("\n" + "=" * 60)
    print("✅ 教程完成!")
    print("=" * 60)
    print("""
    📚 关键收获:
    
    1. Triton 是编写高效 GPU kernel 的简单方法
    2. 编程模型: Grid -> Program (类似 Block)
    3. 以块为单位操作数据
    4. 编译器自动处理很多优化
    5. 性能接近手写 CUDA
    
    📚 下一步学习:
    - 06_triton_paged_attention.py: 用 Triton 实现 PagedAttention
    """)


if __name__ == "__main__":
    main()
