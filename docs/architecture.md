# vLLM Lite 架构设计

## 整体架构

vLLM Lite 采用模块化设计,主要包含以下几个核心模块:

```
┌─────────────────────────────────────────────────┐
│               用户接口 (LLM)                     │
└──────────────────┬──────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────┐
│            推理引擎 (LLMEngine)                  │
│  ┌───────────────┐  ┌─────────────────────┐    │
│  │  调度器        │  │   模型运行器         │    │
│  │  (Scheduler)  │  │  (ModelRunner)      │    │
│  └───────┬───────┘  └──────────┬──────────┘    │
│          │                     │                │
│          ▼                     ▼                │
│  ┌────────────────┐   ┌──────────────────┐     │
│  │ 块管理器        │   │   采样器          │     │
│  │ (BlockManager) │   │   (Sampler)       │     │
│  └────────────────┘   └──────────────────┘     │
└─────────────────────────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────┐
│          底层实现 (PyTorch + Triton)             │
│  ┌──────────────────┐  ┌─────────────────────┐ │
│  │  PagedAttention  │  │   模型推理           │ │
│  │  Kernel          │  │   (Transformers)    │ │
│  └──────────────────┘  └─────────────────────┘ │
└─────────────────────────────────────────────────┘
```

## 核心组件说明

### 1. LLM (用户接口)

**职责:**
- 提供简单易用的API
- 管理推理引擎的生命周期
- 处理用户输入和输出

**主要方法:**
```python
class LLM:
    def __init__(self, model: str, **kwargs)
    def generate(self, prompts, sampling_params) -> List[RequestOutput]
    def generate_stream(self, prompt, sampling_params) -> Iterator[RequestOutput]
```

### 2. LLMEngine (推理引擎)

**职责:**
- 协调各个组件
- 管理请求队列
- 执行生成循环

**工作流程:**
```python
while has_pending_requests():
    # 1. 调度:选择要执行的序列
    scheduler_outputs = scheduler.schedule()
    
    # 2. 执行:运行模型前向传播
    sampler_outputs = model_runner.execute_model(scheduler_outputs)
    
    # 3. 采样:生成下一个token
    next_tokens = sampler.sample(sampler_outputs)
    
    # 4. 更新:更新序列状态
    update_sequences(next_tokens)
```

### 3. Scheduler (调度器)

**职责:**
- 实现 Continuous Batching
- 决定哪些序列应该执行
- 管理内存资源

**关键算法:**
```python
def schedule():
    running_seqs = []
    
    # 1. 处理已运行的序列
    for seq in self.running:
        if can_append_slot(seq):
            running_seqs.append(seq)
    
    # 2. 从等待队列中添加新序列
    while self.waiting and can_allocate():
        seq = self.waiting.pop(0)
        allocate(seq)
        running_seqs.append(seq)
    
    return SchedulerOutput(
        scheduled_seqs=running_seqs,
        ignored_seqs=ignored_seqs
    )
```

**Continuous Batching 示例:**
```
时刻 T0:
  Batch = [Seq1(len=10), Seq2(len=10)]

时刻 T1:
  Seq1 生成完成,Seq2 继续
  添加 Seq3 到batch
  Batch = [Seq2(len=11), Seq3(len=5)]

时刻 T2:
  Batch = [Seq2(len=12), Seq3(len=6), Seq4(len=8)]
```

### 4. BlockManager (块管理器)

**职责:**
- 实现 PagedAttention 的内存管理
- 维护逻辑块到物理块的映射
- 分配和释放内存块

**核心数据结构:**
```python
# 物理块
class PhysicalBlock:
    block_id: int        # 块ID
    device: str          # "cuda" 或 "cpu"
    ref_count: int       # 引用计数

# 块表 (每个序列一个)
seq_id -> [physical_block_1, physical_block_2, ...]

# 示例:
{
    1: [0, 3, 7],    # 序列1使用物理块 0, 3, 7
    2: [1, 2],       # 序列2使用物理块 1, 2
}
```

**内存布局:**
```
序列长度 = 35, block_size = 16

逻辑视图:
[Token 0-15] [Token 16-31] [Token 32-34]

物理内存:
Block 0: [████████████████]  <- 序列2使用
Block 1: [████████████████]  <- 序列2使用
Block 2: [                ]  <- 空闲
Block 3: [████████████████]  <- 序列1使用
Block 4: [                ]  <- 空闲
Block 5: [████████████████]  <- 序列1使用
Block 6: [                ]  <- 空闲
Block 7: [███             ]  <- 序列1使用(部分)
```

### 5. ModelRunner (模型运行器)

**职责:**
- 准备模型输入
- 执行前向传播
- 返回 logits

**输入准备:**
```python
def prepare_inputs(seqs):
    # 1. 收集所有token IDs
    input_tokens = []
    for seq in seqs:
        input_tokens.append(seq.get_last_token_id())
    
    # 2. 构建 block tables
    block_tables = []
    for seq in seqs:
        block_tables.append(
            block_manager.get_block_table(seq)
        )
    
    # 3. 构建 context lengths
    context_lens = [len(seq) for seq in seqs]
    
    return {
        "input_ids": input_tokens,
        "block_tables": block_tables,
        "context_lens": context_lens,
    }
```

### 6. Sampler (采样器)

**职责:**
- 根据 logits 采样下一个 token
- 实现各种采样策略
- 应用惩罚和约束

**采样流程:**
```python
def sample(logits, sampling_params):
    # 1. 应用温度
    if temperature > 0:
        logits = logits / temperature
    
    # 2. 应用惩罚
    logits = apply_penalties(logits)
    
    # 3. Top-K filtering
    if top_k > 0:
        logits = top_k_filtering(logits, top_k)
    
    # 4. Top-P (nucleus) filtering
    if top_p < 1.0:
        logits = top_p_filtering(logits, top_p)
    
    # 5. 采样
    probs = softmax(logits)
    next_token = torch.multinomial(probs, num_samples=1)
    
    return next_token
```

## PagedAttention 实现

### 传统 Attention vs PagedAttention

**传统方法:**
```python
# 为每个序列预分配大块连续内存
kv_cache = torch.zeros(
    [num_seqs, max_len, num_heads, head_dim]
)

# 问题:
# 1. 大量内存浪费(max_len 通常很大)
# 2. 内存碎片
# 3. 无法共享内存
```

**PagedAttention:**
```python
# 分成固定大小的块
kv_cache = torch.zeros(
    [num_blocks, block_size, num_heads, head_dim]
)

# 通过 block_table 访问
def get_kv(seq_id, pos):
    logical_block_id = pos // block_size
    offset = pos % block_size
    physical_block_id = block_table[seq_id][logical_block_id]
    return kv_cache[physical_block_id, offset]
```

### Attention 计算

**Prefill 阶段 (处理输入):**
```python
# 传统的 attention,计算所有 token 之间的注意力
Q = input @ W_q
K = input @ W_k
V = input @ W_v
output = softmax(Q @ K.T / sqrt(d)) @ V
```

**Decode 阶段 (生成输出):**
```python
# 只计算新 token 与所有历史 token 的注意力
q = new_token @ W_q  # shape: [1, hidden_dim]

# K, V 从 paged KV cache 中读取
k_cache, v_cache = get_from_paged_cache(block_table)

output = paged_attention(q, k_cache, v_cache, block_table)
```

## 数据流

完整的生成流程:

```
用户输入 "Hello"
    ↓
[Tokenize] → [101, 2182]
    ↓
[创建 Sequence] → Sequence(id=1, tokens=[101, 2182])
    ↓
[Scheduler.schedule()] → 选中 Sequence(1)
    ↓
[BlockManager.allocate()] → 分配块 [0, 1]
    ↓
[ModelRunner.execute_model()]
    ├→ Prefill: 处理 [101, 2182]
    ├→ 存储 KV cache 到块 0, 1
    └→ 输出 logits
    ↓
[Sampler.sample()] → 采样 token 2003
    ↓
[Sequence.append(2003)] → Sequence(id=1, tokens=[101, 2182, 2003])
    ↓
[循环继续...]
```

## 性能优化要点

### 1. 内存优化
- 使用 PagedAttention 减少碎片
- 按需分配,避免预分配
- 支持内存共享 (如 prefix caching)

### 2. 计算优化
- Continuous batching 提高 GPU 利用率
- FlashAttention/FlashInfer 加速 attention
- CUDA graph 减少 kernel launch 开销

### 3. 调度优化
- FCFS (First-Come-First-Serve)
- 优先级调度
- 公平性保证

## 扩展方向

### Level 2
1. **Prefix Caching**: 共享相同前缀的 KV cache
2. **Speculative Decoding**: 使用小模型加速生成
3. **更多采样策略**: Beam search, Constrained decoding

### Level 3
1. **Tensor Parallelism**: 简单的 2-GPU 并行
2. **Quantization**: INT8 量化
3. **性能分析工具**: 详细的性能统计和可视化
