"""
教程 4: CUDA/GPU 并行计算基础
============================

本教程涵盖:
1. GPU 架构概述
2. CUDA 执行模型 (Grid, Block, Thread)
3. GPU 内存层次
4. 并行计算模式
5. 在 PyTorch 中理解这些概念

注意: 这是概念性教程，帮助理解后续的 Triton 编程
"""

import torch
import time


def section_1_gpu_architecture():
    """第一节: GPU 架构概述"""
    print("=" * 60)
    print("第一节: GPU 架构概述")
    print("=" * 60)
    
    print("""
    GPU vs CPU 设计哲学:
    
    CPU: 少量强大的核心 (4-64 核)
    ┌─────────────────────────────────────┐
    │  Core1   Core2   Core3   Core4      │
    │  [强大]  [强大]  [强大]  [强大]      │
    │  大缓存, 复杂控制逻辑               │
    └─────────────────────────────────────┘
    适合: 串行任务, 分支复杂的任务
    
    GPU: 大量简单的核心 (数千个)
    ┌─────────────────────────────────────┐
    │ ▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪│
    │ ▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪│
    │ ▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪│
    │ 小缓存, 简单控制逻辑, SIMT 执行      │
    └─────────────────────────────────────┘
    适合: 大规模并行任务 (如矩阵运算)
    """)
    
    # 检查 GPU 信息
    print("\n当前系统 GPU 信息:")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"\nGPU {i}: {props.name}")
            print(f"  - SM 数量: {props.multi_processor_count}")
            print(f"  - 显存: {props.total_memory / 1024**3:.1f} GB")
            print(f"  - CUDA 核心 (估计): ~{props.multi_processor_count * 128}")
    else:
        print("未检测到 CUDA GPU")
        print("以下内容为概念性说明")


def section_2_cuda_execution_model():
    """第二节: CUDA 执行模型"""
    print("\n" + "=" * 60)
    print("第二节: CUDA 执行模型 (Grid, Block, Thread)")
    print("=" * 60)
    
    print("""
    CUDA 执行层次:
    
    ┌─────────────────────────────────────────────────┐
    │                    Grid (网格)                   │
    │  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐│
    │  │   Block 0   │ │   Block 1   │ │   Block 2   ││
    │  │ ┌───┬───┬───│ │             │ │             ││
    │  │ │T0 │T1 │T2 │ │    ...      │ │    ...      ││
    │  │ ├───┼───┼───│ │             │ │             ││
    │  │ │T3 │T4 │T5 │ │             │ │             ││
    │  │ └───┴───┴───│ │             │ │             ││
    │  └─────────────┘ └─────────────┘ └─────────────┘│
    │                      ...                         │
    └─────────────────────────────────────────────────┘
    
    概念说明:
    
    1. Thread (线程): 最小执行单位，执行相同代码但处理不同数据
    
    2. Block (线程块): 
       - 一组线程 (最多 1024 个)
       - 同一 block 内的线程可以同步和共享内存
       - 在同一个 SM (Streaming Multiprocessor) 上执行
    
    3. Grid (网格):
       - 所有 block 的集合
       - Block 之间相互独立，可以并行或串行执行
    
    4. Warp (线程束):
       - 32 个线程组成一个 warp
       - Warp 是实际的调度单位
       - Warp 内的线程执行相同指令 (SIMT)
    """)
    
    # 用 PyTorch 模拟理解并行
    print("\n模拟理解 - 向量加法的并行化:")
    print("""
    任务: C = A + B，其中 A, B 是长度为 1024 的向量
    
    串行思维 (CPU):
    for i in range(1024):
        C[i] = A[i] + B[i]
    
    并行思维 (GPU):
    # 启动 1024 个线程，每个线程处理一个元素
    # 配置: 1 个 block, 每 block 1024 个 threads
    # 或: 4 个 blocks, 每 block 256 个 threads
    
    def kernel(thread_id):
        C[thread_id] = A[thread_id] + B[thread_id]
    """)


def section_3_memory_hierarchy():
    """第三节: GPU 内存层次"""
    print("\n" + "=" * 60)
    print("第三节: GPU 内存层次")
    print("=" * 60)
    
    print("""
    GPU 内存层次 (从快到慢):
    
    ┌──────────────────────────────────────────────────────┐
    │ 1. 寄存器 (Registers)                                │
    │    - 最快, 每个线程私有                              │
    │    - 约 256KB per SM                                 │
    │    - 访问延迟: ~1 cycle                              │
    ├──────────────────────────────────────────────────────┤
    │ 2. 共享内存 (Shared Memory)                          │
    │    - 同一 block 内的线程共享                         │
    │    - 约 48-164KB per SM                              │
    │    - 访问延迟: ~5 cycles                             │
    │    - 用于线程间通信和数据复用                        │
    ├──────────────────────────────────────────────────────┤
    │ 3. L1/L2 缓存                                        │
    │    - L1: per SM, ~128KB                              │
    │    - L2: 全局共享, ~40MB                             │
    │    - 访问延迟: ~30-100 cycles                        │
    ├──────────────────────────────────────────────────────┤
    │ 4. 全局内存 (Global Memory / HBM)                    │
    │    - 最大, 所有线程可访问                            │
    │    - 16-80GB (显卡显存)                              │
    │    - 访问延迟: ~400-800 cycles                       │
    │    - 带宽: ~1-3 TB/s (HBM)                           │
    └──────────────────────────────────────────────────────┘
    
    ⚠️ 关键优化点:
    1. 减少全局内存访问
    2. 最大化数据复用
    3. 合并内存访问 (Coalesced Access)
    4. 利用共享内存减少重复读取
    """)
    
    # 演示内存带宽的重要性
    print("\n内存带宽 vs 计算能力:")
    print("""
    A100 GPU 规格:
    - 计算能力: 312 TFLOPS (FP16)
    - 内存带宽: 2 TB/s
    
    计算密度 = FLOPS / Bytes = 312T / 2T = 156 FLOPS/Byte
    
    这意味着: 每读取 1 字节数据，需要做 156 次浮点运算才能充分利用计算能力
    
    矩阵乘法 C = A @ B:
    - 读取: A(M×K) + B(K×N) 个元素
    - 计算: M×N×K 次乘加
    - 计算密度随 K 增大而增大，所以大矩阵乘法很高效
    
    Attention 的挑战:
    - 需要读写大量 KV Cache
    - 计算密度相对较低
    - 这就是为什么需要 Flash Attention / PagedAttention!
    """)


def section_4_parallel_patterns():
    """第四节: 并行计算模式"""
    print("\n" + "=" * 60)
    print("第四节: 常见并行计算模式")
    print("=" * 60)
    
    print("""
    4.1 Map (映射)
    ─────────────
    对每个元素独立应用相同操作
    
    示例: 向量逐元素操作
    C[i] = f(A[i], B[i])
    """)
    
    # Map 示例
    A = torch.randn(1000000, device='cuda' if torch.cuda.is_available() else 'cpu')
    B = torch.randn(1000000, device='cuda' if torch.cuda.is_available() else 'cpu')
    C = A + B  # Map 操作
    print(f"Map 示例: 向量加法，长度 = {len(A)}")
    
    print("""
    4.2 Reduce (规约)
    ─────────────────
    将多个值合并为一个值
    
    示例: 求和, 求最大值
    result = reduce(f, [a1, a2, a3, ...])
    
    并行规约:
    Step 1: [a1+a2, a3+a4, a5+a6, a7+a8]
    Step 2: [a1+a2+a3+a4, a5+a6+a7+a8]
    Step 3: [a1+a2+...+a8]
    """)
    
    # Reduce 示例
    total = A.sum()  # Reduce 操作
    max_val = A.max()
    print(f"Reduce 示例: sum = {total:.2f}, max = {max_val:.2f}")
    
    print("""
    4.3 Scan (扫描/前缀和)
    ─────────────────────
    计算累积结果
    
    示例: 前缀和
    输入:  [1, 2, 3, 4]
    输出:  [1, 3, 6, 10]
    """)
    
    # Scan 示例
    x = torch.tensor([1, 2, 3, 4])
    prefix_sum = torch.cumsum(x, dim=0)
    print(f"Scan 示例: {x.tolist()} -> {prefix_sum.tolist()}")
    
    print("""
    4.4 Scatter/Gather (分散/聚集)
    ─────────────────────────────
    按索引读写不连续数据 - PagedAttention 的核心!
    
    Gather: 从数据中按索引收集
    indices = [2, 0, 3]
    data = [a, b, c, d]
    result = [c, a, d]  # data[indices]
    
    Scatter: 按索引写入数据
    data[indices] = values
    """)
    
    # Gather 示例 (PagedAttention 核心操作!)
    data = torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]])  # 4 个 blocks
    indices = torch.tensor([2, 0])  # block table
    gathered = data[indices]
    print(f"Gather 示例:")
    print(f"  数据: {data.tolist()}")
    print(f"  索引: {indices.tolist()}")
    print(f"  结果: {gathered.tolist()}")


def section_5_pytorch_cuda():
    """第五节: 在 PyTorch 中理解 CUDA"""
    print("\n" + "=" * 60)
    print("第五节: 在 PyTorch 中理解 CUDA")
    print("=" * 60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"\n当前设备: {device}")
    
    if device == 'cuda':
        # 5.1 CUDA 流
        print("\n5.1 CUDA 流 (Streams):")
        print("""
        CUDA 流是一系列按顺序执行的操作
        - 默认流: 所有操作按顺序执行
        - 多流: 不同流可以并行执行
        """)
        
        # 演示流
        stream1 = torch.cuda.Stream()
        stream2 = torch.cuda.Stream()
        
        A = torch.randn(1000, 1000, device='cuda')
        B = torch.randn(1000, 1000, device='cuda')
        
        # 在不同流上并行执行
        with torch.cuda.stream(stream1):
            C = torch.matmul(A, A)
        
        with torch.cuda.stream(stream2):
            D = torch.matmul(B, B)
        
        # 同步
        torch.cuda.synchronize()
        print("多流并行执行完成")
        
        # 5.2 内存管理
        print("\n5.2 显存管理:")
        print(f"已分配显存: {torch.cuda.memory_allocated() / 1024**2:.1f} MB")
        print(f"显存缓存: {torch.cuda.memory_reserved() / 1024**2:.1f} MB")
        
        # 5.3 性能分析
        print("\n5.3 性能分析:")
        
        # 使用 CUDA Events 计时
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        M = torch.randn(2048, 2048, device='cuda')
        
        start_event.record()
        for _ in range(100):
            _ = torch.matmul(M, M)
        end_event.record()
        
        torch.cuda.synchronize()
        elapsed_time = start_event.elapsed_time(end_event)
        print(f"100 次 2048x2048 矩阵乘法: {elapsed_time:.2f} ms")
        print(f"每次: {elapsed_time / 100:.3f} ms")
        
        # 计算 FLOPS
        flops_per_matmul = 2 * 2048 * 2048 * 2048
        total_flops = flops_per_matmul * 100
        tflops = total_flops / (elapsed_time / 1000) / 1e12
        print(f"吞吐量: {tflops:.2f} TFLOPS")
    
    else:
        print("\n由于没有 GPU，以下为示例代码:")
        print("""
        # 创建 CUDA 流
        stream = torch.cuda.Stream()
        
        # 在流上执行操作
        with torch.cuda.stream(stream):
            result = torch.matmul(A, B)
        
        # 同步
        torch.cuda.synchronize()
        
        # 使用 Event 计时
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        
        start.record()
        # ... 操作 ...
        end.record()
        
        torch.cuda.synchronize()
        print(start.elapsed_time(end))  # 毫秒
        """)


def main():
    """运行所有教程章节"""
    print("🚀 CUDA/GPU 并行计算基础教程")
    print("=" * 60)
    
    section_1_gpu_architecture()
    section_2_cuda_execution_model()
    section_3_memory_hierarchy()
    section_4_parallel_patterns()
    section_5_pytorch_cuda()
    
    print("\n" + "=" * 60)
    print("✅ 教程完成!")
    print("=" * 60)
    print("""
    📚 关键收获:
    
    1. GPU 适合大规模并行任务，不适合分支复杂的任务
    2. CUDA 执行模型: Grid -> Block -> Thread -> Warp
    3. 内存层次: 寄存器 > 共享内存 > L1/L2 > 全局内存
    4. 优化关键: 最大化数据复用，减少内存访问
    5. Gather/Scatter 是 PagedAttention 的核心操作
    
    📚 下一步学习:
    - 05_triton_intro.py: Triton 编程入门
    - 06_triton_paged_attention.py: 用 Triton 实现 PagedAttention
    """)


if __name__ == "__main__":
    main()
