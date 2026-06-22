# Nano-vLLM 技术详解

> 本文档是 Nano-vLLM 的深度技术解析，面向 AI Infra 学习者，逐个模块讲解 vLLM 推理引擎的核心设计原理与实现细节。

---

## 目录

1. [项目概览](#1-项目概览)
2. [整体架构](#2-整体架构)
3. [PageAttention —— KV Cache 的分页管理](#3-pageattention--kv-cache-的分页管理)
4. [Prefix Caching —— 前缀缓存](#4-prefix-caching--前缀缓存)
5. [调度器 —— 两阶段调度与抢占](#5-调度器--两阶段调度与抢占)
6. [Chunked Prefill —— 分块预填充](#6-chunked-prefill--分块预填充)
7. [Continuous Batching —— 连续批处理](#7-continuous-batching--连续批处理)
8. [CUDA Graph 加速](#8-cuda-graph-加速)
9. [Tensor Parallelism —— 张量并行](#9-tensor-parallelism--张量并行)
10. [Flash Attention 集成](#10-flash-attention-集成)
11. [KV Cache 存储机制](#11-kv-cache-存储机制)
12. [采样策略 —— Gumbel-Max Trick](#12-采样策略--gumbel-max-trick)
13. [Ragged Batch —— 变长批处理](#13-ragged-batch--变长批处理)
14. [模型架构 —— Qwen3](#14-模型架构--qwen3)
15. [权重加载与 TP 适配](#15-权重加载与-tp-适配)
16. [代码导读](#16-代码导读)

---

## 1. 项目概览

Nano-vLLM 是 vLLM 推理引擎的精简教育实现，约 **1,200 行 Python 代码**，从头实现了 vLLM 的核心技术栈。

**技术栈：**
- **PyTorch 2.4+**：模型定义与 eager 执行
- **Triton 3.0+**：自定义 GPU kernel（KV Cache 存储）
- **Flash Attention**：高效注意力计算
- **NCCL**：GPU 间通信（Tensor Parallelism）
- **xxhash**：前缀缓存的快速哈希

**支持的模型：** Qwen3 系列（0.6B ~ 32B）

**核心特性：**
- ✅ PageAttention（KV Cache 分页管理）
- ✅ Prefix Caching（前缀缓存共享）
- ✅ Chunked Prefill（分块预填充）
- ✅ Continuous Batching（连续批处理）
- ✅ CUDA Graph 加速（decode 阶段）
- ✅ Tensor Parallelism（多卡推理）
- ✅ Flash Attention varlen + with_kvcache

---

## 2. 整体架构

```
                         ┌──────────────────────┐
   User Request ────────>│       LLMEngine      │
                         └──────────┬───────────┘
                                    │
          ┌─────────────────────────┼─────────────────────────┐
          ▼                         ▼                         ▼
   ┌─────────────┐          ┌──────────────┐          ┌──────────────┐
   │  Scheduler   │          │  ModelRunner │          │  Tokenizer   │
   │  (调度器)    │          │  (模型执行器) │          │  (编解码)    │
   └──────┬───────┘          └──────┬───────┘          └──────────────┘
          │                         │
          ▼                         ▼
   ┌──────────────┐          ┌──────────────┐
   │ BlockManager │          │  Qwen3Model  │
   │ (KV Cache)   │          │ (模型计算图) │
   └──────────────┘          └──────────────┘
```

### 核心数据流

```
Step 循环 (LLMEngine.step):
┌──────────────────────────────────────────────────────┐
│                                                      │
│  1. Scheduler.schedule()                             │
│     ├── Prefill 阶段：从 Waiting 队列选序列           │
│     │   ├── BlockManager.can_allocate() 检查空间      │
│     │   ├── BlockManager.allocate() 分配 block        │
│     │   └── 支持 Chunked Prefill + Prefix Caching     │
│     └── Decode 阶段：从 Running 队列选序列            │
│         ├── BlockManager.can_append() 检查 slot       │
│         └── 空间不足时 Preempt 其他序列               │
│                                                      │
│  2. ModelRunner.run()                                │
│     ├── prepare_prefill / prepare_decode 准备输入     │
│     ├── run_model 前向传播（Eager / CUDA Graph）      │
│     └── Sampler 采样下一个 token                      │
│                                                      │
│  3. Scheduler.postprocess()                          │
│     ├── hash_blocks() 更新 prefix cache               │
│     ├── append_token() 写入新 token                   │
│     └── 检查 EOS / max_tokens 完成条件               │
│                                                      │
└──────────────────────────────────────────────────────┘
```

### 序列生命周期

```
  WAITING ──(prefill 完成)──> RUNNING ──(EOS/max_tokens)──> FINISHED
      ^                          |
      └───(被抢占, Preempt)──────┘
```

---

## 3. PageAttention —— KV Cache 的分页管理

### 3.1 问题：传统 KV Cache 的缺陷

在自回归生成中，每个新 token 的 attention 计算需要所有历史 token 的 K/V 向量。传统做法为每个序列**预分配一块连续显存**：

```
传统方案：
Seq A: |════════════════════════════════| (预分配 2048 token)
Seq B: |═══════════|                      (预分配 2048 token, 实际只用 800)

问题：
├── 内部碎片：Seq B 浪费了 1248 token 的显存空间
├── 外部碎片：不同序列的预分配块之间存在空隙
└── 无法共享：两个序列有相同前缀时，K/V 不能复用
```

### 3.2 PageAttention 的核心思想

**借鉴操作系统的虚拟内存分页管理**，将 KV Cache 切分为固定大小的 **Block（页）**：

```
PageAttention 方案：

物理 KV Cache (block_size=256 tokens):
┌────────┬────────┬────────┬────────┬────────┬────────┐
│ Block0 │ Block1 │ Block2 │ Block3 │ Block4 │ Block5 │
└────────┴────────┴────────┴────────┴────────┴────────┘

Seq A ("Hello world, how are you?")
  block_table: [2, 0, 4]
  含义: Hello wo|rld, how | are you?
         Block2   Block0    Block4

Seq B ("Hello world, what is the weather like?")
  block_table: [2, 0, 1, 3]
  含义: Hello wo|rld, wha|t is the| weather like?
         Block2   Block0    Block1    Block3

注意: Block2 和 Block0 被两个序列共享！(prefix "Hello world")
```

### 3.3 关键数据结构

#### Block（物理缓存块）

```python
class Block:
    block_id: int       # 物理 block 编号（在 KV Cache 张量中的索引）
    ref_count: int      # 引用计数（0=空闲, 1+=被N个序列共享）
    hash: int           # token 内容的 xxhash（用于 prefix caching 查找）
    token_ids: list     # 该 block 存储的原始 token（用于 hash 碰撞验证）
```

#### BlockManager（块管理器）

```python
class BlockManager:
    blocks: list[Block]              # 所有 block 对象
    hash_to_block_id: dict[int,int]  # 哈希 → block ID 映射
    free_block_ids: deque[int]       # 空闲 block 队列（O(1)分配）
    used_block_ids: set[int]         # 已使用 block 集合（O(1)查询）
```

#### Sequence.block_table（序列页表）

```python
# 每个序列持有一张"页表"，将逻辑 token 位置映射到物理 block
seq.block_table = [3, 7, 12]
# token[0:256]    → Block 3
# token[256:512]  → Block 7
# token[512:...]  → Block 12
```

### 3.4 Block 分配与回收

#### 分配流程

```
can_allocate(seq):
  1. 从第一个 block 开始，逐 block 计算链式哈希
  2. 在 hash_to_block_id 中查找可复用的缓存 block
  3. 统计 num_cached_blocks（可复用）和 num_new_blocks（需新分配）
  4. 检查 free_block_ids 是否足够

allocate(seq, num_cached_blocks):
  1. 前 num_cached_blocks 个：复用缓存
     - 已被其他序列使用 → ref_count++
     - 空闲但 hash 匹配 → ref_count=1, 从 free 移出
  2. 剩余 block：从 free_block_ids 新分配 (_allocate_block)
  3. 更新 seq.block_table 和 seq.num_cached_tokens
```

#### 回收流程

```python
def deallocate(seq):
    for block_id in reversed(seq.block_table):  # 倒序释放
        block.ref_count -= 1
        if block.ref_count == 0:
            _deallocate_block(block_id)  # 回到 free_block_ids
    seq.block_table.clear()
```

**注意：** 释放时不清除 `hash_to_block_id` 中的索引！即使 block 已空闲，其哈希索引仍保留，使得后续的 prefix caching 查找仍能命中（在 `can_allocate` 阶段复用逻辑会判断 block 状态）。

### 3.5 为什么 Block Size = 256？

- **太小**（如 64）：频繁分配/回收 block，元数据开销大，碎片率高
- **太大**（如 1024）：内部碎片多（序列长度很少刚好是 1024 的倍数）
- **256 是经验最优**：平衡了碎片率和元数据开销
- **GPU 内存对齐**：256 tokens × head_dim × num_heads × dtype_size 通常是 128B 对齐的倍数

### 3.6 类比总结

| 操作系统概念 | PageAttention 对应 |
|-------------|-------------------|
| 物理内存页 (4KB) | KV Cache Block (256 tokens) |
| 虚拟地址空间 | 序列的逻辑 token 位置 |
| 页表 (Page Table) | Sequence.block_table |
| 页表项 (PTE) | block_table[i] → physical block ID |
| 共享内存 / mmap | Prefix Caching（多序列共享 block） |
| 页面置换 (Page Fault) | Preemption（抢占并释放 block） |
| 引用计数 | Block.ref_count |

---

## 4. Prefix Caching —— 前缀缓存

### 4.1 动机

在实际场景中，多个请求可能共享相同的前缀：
- 系统提示（System Prompt）："You are a helpful assistant..."
- Few-shot 示例：相同的示例文本
- 多轮对话：共享对话历史
- Beam Search：同一个 prompt 的不同续写

### 4.2 链式哈希（Chained Hashing）

Prefix Caching 的核心是**链式哈希**——每个 block 的哈希依赖于前一个 block 的哈希：

```python
def compute_hash(token_ids, prefix=-1):
    h = xxhash.xxh64()
    if prefix != -1:
        h.update(prefix.to_bytes(8, "little"))  # 将前一个 hash 作为 seed
    h.update(np.array(token_ids).tobytes())
    return h.intdigest()
```

**为什么需要链式哈希？**

因为 K/V 的计算依赖于前面的上下文：

```
Seq A: "The cat sat on the mat"     → K/V of "the mat" 编码了整个前缀
Seq B: "A dog sat on the mat"       → K/V of "the mat" 编码了不同的前缀

虽然 "the mat" 的 token 序列相同，但因为前面的 K/V 不同（注意力机制），
所以后续 token 的 K/V 也不同。链式哈希正确地处理了这一点：
  hash("the mat" with prefix hash("A dog sat on")) ≠ hash("the mat" with prefix hash("The cat sat on"))
```

### 4.3 缓存查找

```python
def can_allocate(seq):
    h = -1
    for i in range(seq.num_blocks - 1):  # 最后一个 block 不缓存（通常不完全填满）
        token_ids = seq.block(i)
        h = compute_hash(token_ids, h)    # 链式哈希
        block_id = hash_to_block_id.get(h, -1)
        # 精确比对 token_ids，防止哈希碰撞
        if block_id == -1 or blocks[block_id].token_ids != token_ids:
            break
        num_cached_blocks += 1
    return num_cached_blocks
```

### 4.4 缓存的生命周期

```
[新请求到达]
    │
    ▼
[can_allocate] ──→ 查找可复用的 prefix blocks
    │
    ▼
[allocate] ──→ 复用命中 blocks (ref_count++), 新分配剩余 blocks
    │
    ▼
[prefill 执行] ──→ 计算 K/V, 写入新 block
    │
    ▼
[hash_blocks] ──→ 将新 block 的 hash 注册到 hash_to_block_id
    │
    ▼
[decode 生成] ──→ 在 block 边界分配新 block, 计算 hash
    │
    ▼
[序列完成 / 被抢占]
    │
    ▼
[deallocate] ──→ ref_count--, 如果 ref_count==0 则回收
                  (注: hash 索引保留, 后续仍可命中)
```

---

## 5. 调度器 —— 两阶段调度与抢占

### 5.1 两阶段调度（Prefill-First）

```
schedule():
  ┌─────────────────────────────────────────┐
  │ Phase 1: PREFILL                        │
  │ 从 waiting 队列取出 WAITING 序列        │
  │ 条件检查：                              │
  │  - len(seqs) < max_num_seqs              │
  │  - num_tokens < max_num_batched_tokens   │
  │  - can_allocate() 返回 >= 0             │
  │  - chunked prefill 限制（至多 1 个）     │
  │                                         │
  │ 如果有 prefill 序列 → return (prefill)  │
  └─────────────────────────────────────────┘
      │ (无 prefill 序列则继续)
      ▼
  ┌─────────────────────────────────────────┐
  │ Phase 2: DECODE                         │
  │ 从 running 队列取出 RUNNING 序列        │
  │ 每个序列 decode 1 token                 │
  │ 条件检查：                              │
  │  - can_append() 返回 True               │
  │  - 空间不足 → preempt 其他序列          │
  │                                         │
  │ 必须至少返回 1 个序列（防止死锁）       │
  └─────────────────────────────────────────┘
```

**为什么 Prefill 优先？**
- Prefill 的计算量大（一次处理多 token），GPU 利用率高
- 如果先做 Decode（低利用率）再 Prefill（高利用率），总吞吐会下降
- Prefill-first 保证高优先级任务（计算密集）优先执行

### 5.2 抢占机制（Preemption）

当 decode 阶段某个序列需要新的 KV Cache block 但空闲 block 不足时：

```
Preemption 策略（Newest-First）:

Running Queue: [Seq1, Seq2, Seq3, Seq4]  (Seq1 最久, Seq4 最新)
                                         ↑ pop() 从这里取
需要空间 → preempt(SeqX): 优先抢占队尾（最新加入的）

为什么优先抢新的？
  ├── 类比 OS 页面置换的 "Belady 最优"：抢最远的
  │   (新序列还有很多 token 要生成，旧的快结束了)
  └── vLLM 的发现：最新加入 = 最少共享前缀，重跑代价最小
```

Preemption 的过程：
```python
def preempt(seq):
    seq.status = SequenceStatus.WAITING  # 回到等待状态
    seq.is_prefill = True                # 需要重新 prefill
    block_manager.deallocate(seq)        # 释放所有 KV Cache block
    waiting.appendleft(seq)              # 放到队首（优先处理）
```

### 5.3 Postprocess —— 执行后处理

```python
def postprocess(seqs, token_ids, is_prefill):
    for seq, token_id in zip(seqs, token_ids):
        # 1. 更新 hash 缓存（新完成的 block）
        hash_blocks(seq)

        # 2. 更新进度
        seq.num_cached_tokens += seq.num_scheduled_tokens

        # 3. Prefill 未完成（chunked prefill）→ 等待下一轮
        if is_prefill and seq.num_cached_tokens < seq.num_tokens:
            continue

        # 4. 追加新生成的 token
        seq.append_token(token_id)

        # 5. 检查完成条件
        if token_id == EOS or seq.num_completion_tokens == seq.max_tokens:
            seq.status = FINISHED
            deallocate(seq)
```

---

## 6. Chunked Prefill —— 分块预填充

### 6.1 动机

单个请求的 prompt 可能非常长（数万 token），如果一次性 prefill：

- **Token Budget 耗尽**：prefill 该序列会占用全部 `max_num_batched_tokens`，其他序列需要等待
- **延迟抖动**：短 prompt 的请求被长 prompt "饿死"
- **GPU 利用率不均衡**：一次超长 prefill 后长时间 decode

### 6.2 Chunked Prefill 策略

将长 prompt 切成多个 chunk，每次 prefill 一部分：

```
假设: max_num_batched_tokens = 4096, block_size = 256

序列 A: prompt 有 10000 tokens (需要 40 blocks)

Step 1: prefill tokens [0:4096]     → 16 blocks 完成
Step 2: prefill tokens [4096:8192]  → 16 blocks 完成
Step 3: prefill tokens [8192:10000] → 8 blocks 完成 → 进入 RUNNING

序列 B: prompt 有 100 tokens (1 block)
在 Step 2 时与序列 A 一起被调度（因为序列 A 还在 waiting）
```

**关键限制（简化实现）：** 一个 step 至多有一个序列做 chunked prefill。如果已经有序列在 scheduled_seqs 中，新的 chunked prefill 不启动。

### 6.3 代码逻辑

```python
# 在 scheduler.schedule() 的 prefill 阶段:
remaining = max_num_batched_tokens - num_batched_tokens
num_tokens = seq.num_tokens - seq.num_cached_tokens

# Chunked Prefill 限制
if remaining < num_tokens and scheduled_seqs:
    break  # 本轮不处理，等下一轮

seq.num_scheduled_tokens = min(num_tokens, remaining)
```

---

## 7. Continuous Batching —— 连续批处理

### 7.1 传统 Static Batching 的问题

传统推理框架将所有序列 padding 到相同长度，整个 batch 一起执行：

```
Static Batch:
  Step 1: Seq[A,B,C] 一起 prefill (Seq A 最长，B 和 C padding)
  Step 2: Seq[A,B,C] 一起 decode  (Seq C 已完成，但必须等 A 和 B)
  Step 3: Seq[A,B,C] 一起 decode  (Seq B 已完成，但必须等 A)

问题: 已完成的序列"霸占" batch slot，GPU 利用率低
```

### 7.2 Continuous Batching 的优势

vLLM 的 Continuous Batching 在每一步动态选择不同的序列组合：

```
Continuous Batch:
  Step 1: prefill Seq[A,B,C]   → A,B,C 进入 running
  Step 2: decode Seq[A,B,C]    → C 完成, 释放
  Step 3: decode Seq[A,B]      → D 到达, prefill D
  Step 4: decode Seq[A,B,D]    → B 完成
  Step 5: decode Seq[A,D]      → ...
  ...

每步的 batch 都不同，已完成序列立即释放资源，新序列即时加入
```

**实现方式：**
- Scheduler 每步重新选择序列（无固定 batch 概念）
- 序列完成后立即 `deallocate` + 从 running 移除
- 新序列在 prefill 完成后立即加入 running

---

## 8. CUDA Graph 加速

### 8.1 问题：CPU Launch Overhead

在 decode 阶段，每步只处理 1 个 token，GPU 计算量很小。此时 **CPU kernel launch overhead** 成为瓶颈：

```
每个 decode step:
  CPU: launch kernel → wait → launch kernel → wait → ...
  时间: [launch][compute][launch][compute][launch][compute]...
        ^^^^^^ 大量 CPU 时间花在 launch 上
```

### 8.2 CUDA Graph 原理

CUDA Graph 将一系列 GPU 操作**预录制**为一个图，后续只需一条指令重放（replay）：

```
录制阶段:
  with torch.cuda.graph(graph):
      output = model(input)     # 所有操作被记录，不实际执行

运行时:
  update_input_tensors()        # CPU 更新输入数据
  graph.replay()                # 1 条指令，GPU 执行全部操作
```

**效果：** 将数十/数百次 kernel launch 合并为 1 次 CPU→GPU 指令。

### 8.3 Nano-vLLM 的 CUDA Graph 实现

```python
# 录制阶段: 为不同 batch size 录制各自的图
graph_bs = [1, 2, 4, 8, 16, 32, 48, 64, ..., 512]

for bs in reversed(graph_bs):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, graph_pool):
        outputs[:bs] = model(input_ids[:bs], positions[:bs])
    graphs[bs] = graph

# 运行时: 选择匹配的图进行 replay
def run_model(input_ids, positions, is_prefill):
    if is_prefill or enforce_eager or bs > 512:
        return eager_forward(input_ids, positions)
    else:
        bs = input_ids.size(0)
        graph = graphs[next(x for x in graph_bs if x >= bs)]
        # 将输入"喂入"预分配的张量
        graph_vars["input_ids"][:bs] = input_ids
        graph_vars["positions"][:bs] = positions
        # ...
        graph.replay()
        return graph_vars["outputs"][:bs]
```

### 8.4 限制

- **只能用于 decode**：prefill 的 token 数变化太大，无法录制
- **batch_size <= 512**：更大 batch 走 eager（录制太多图浪费显存）
- **输入张量地址固定**：需要预分配张量，运行时只更新数据
- **无法处理动态控制流**：if/while 在录制时被"固化"
- **enforce_eager=True 可禁用**：用于调试

### 8.5 为什么从大到小录制？

```python
for bs in reversed(graph_bs):  # 从大到小
```

大 batch 先录制 → 创建更大的内存池 → 小 batch 复用大内存池的显存。这避免了碎片化和重复分配。

---

## 9. Tensor Parallelism —— 张量并行

### 9.1 切分策略

TP 将模型参数沿特定维度切分到多张 GPU：

#### Column Parallel（列并行，沿输出维度切分）

```
原始权重 W: [output_size, input_size]
切分后:
  GPU 0: W[:output_size/2, :]
  GPU 1: W[output_size/2:, :]

前向: 每张 GPU 计算一部分输出 → 不需要 all_reduce
适用: QKV 投影、Gate/Up 投影、Embedding
```

#### Row Parallel（行并行，沿输入维度切分）

```
原始权重 W: [output_size, input_size]
切分后:
  GPU 0: W[:, :input_size/2]
  GPU 1: W[:, input_size/2:]

前向: 每张 GPU 先独立计算，再 all_reduce 汇总
适用: O 投影、MLP Down 投影
```

### 9.2 跨进程通信（RPC）

```
Rank 0 (主进程):                     Rank 1..N (Worker):
  调度 → 准备输入 →                    loop:
  write_shm("run", seqs, ...)            read_shm() → 收到指令
  │                                      │
  ├─ call("run") ──────────────────────> call("run")
  │  (本地执行模型)                      (本地执行模型)
  │                                      │
  └─ NCCL all_reduce <────────────────> NCCL all_reduce
     (GPU 间同步)                        (GPU 间同步)
```

**通信协议（共享内存）：**
```
[4 bytes: n (小端序)] [n bytes: pickle 序列化的 (方法名, args)]
```

### 9.3 Qwen3 的 TP 分配

```
Qwen3Attention (总 heads: 16, tp_size: 4):
  GPU 0: Q heads [0:4],   KV heads [0:1]
  GPU 1: Q heads [4:8],   KV heads [1:2]
  GPU 2: Q heads [8:12],  KV heads [2:3]
  GPU 3: Q heads [12:16], KV heads [3:4]

Qwen3MLP (intermediate_size: 4096, tp_size: 4):
  GPU 0: gate/up weights [0:1024],   down weights [0:1024, :]
  GPU 1: gate/up weights [1024:2048], down weights [1024:2048, :]
  ...
```

---

## 10. Flash Attention 集成

### 10.1 两种模式

#### Prefill: `flash_attn_varlen_func`

```python
# 适用于变长序列（ragged batch），所有 token 的 Q/K/V 一起计算
o = flash_attn_varlen_func(
    q, k, v,
    max_seqlen_q=...,      # batch 中最长的 query 长度
    cu_seqlens_q=...,      # query 累积长度 [0, len1, len1+len2, ...]
    max_seqlen_k=...,
    cu_seqlens_k=...,
    softmax_scale=1/sqrt(d),
    causal=True,
    block_table=...,       # PageAttention 块表（prefix cache 时传入）
)
```

**block_table 的作用：** 当存在 prefix cache 时，varlen 的输入 K/V 来自 KV Cache（不是新计算的）。Flash Attention 通过 `block_table` 找到每个 K/V token 的物理缓存位置。

#### Decode: `flash_attn_with_kvcache`

```python
# 每个序列只有 1 个新 token 的 Q，K/V 从缓存中读取
o = flash_attn_with_kvcache(
    q.unsqueeze(1),        # (bs, 1, num_heads, head_dim)
    k_cache, v_cache,      # 全局 KV Cache 张量
    cache_seqlens=...,     # 每个序列的 K/V 有效长度
    block_table=...,       # 物理 block 映射
    softmax_scale=...,
    causal=True,
)
```

### 10.2 GQA（Grouped Query Attention）

Qwen3 使用 GQA：K/V heads 数 < Q heads 数。

```
Q heads: [H0, H1, H2, H3, H4, H5, H6, H7]  (8 heads)
KV heads: [K0, K1]                            (2 heads)

Q分组: H0,H1,H2,H3 共享 K0,V0; H4,H5,H6,H7 共享 K1,V1
```

Flash Attention 内部处理 GQA 的 head 扩展，不需要在代码中显式处理。但输入时 Q 和 K/V 的 head 数确实不同。

---

## 11. KV Cache 存储机制

### 11.1 预分配大张量

```python
# 一次性分配整个 KV Cache（避免碎片和运行时分配开销）
kv_cache = torch.empty(
    2,              # 0=K, 1=V
    num_layers,     # 每层独立缓存
    num_blocks,     # block 总数
    block_size,     # 每个 block 的 token 数
    num_kv_heads,   # (TP 后) 每个 rank 的 KV head 数
    head_dim,       # 每个 head 的维度
)

# 将切片引用绑定到各层 Attention 模块
for layer_id, attention_module in enumerate(all_attention_modules):
    attention_module.k_cache = kv_cache[0, layer_id]
    attention_module.v_cache = kv_cache[1, layer_id]
```

### 11.2 Triton store_kvcache Kernel

每次前向传播计算出新的 K/V 后，通过 Triton kernel 写入缓存：

```python
@triton.jit
def store_kvcache_kernel(key_ptr, ..., k_cache_ptr, ..., slot_mapping_ptr, D):
    idx = tl.program_id(0)               # token 索引
    slot = tl.load(slot_mapping_ptr + idx)  # 该 token 对应的物理 slot
    if slot == -1: return                # 无效 slot (CUDA Graph 填充)
    # 加载 K/V
    key = tl.load(key_ptr + idx*stride + tl.arange(0, D))
    value = tl.load(value_ptr + idx*stride + tl.arange(0, D))
    # 写入缓存
    tl.store(k_cache_ptr + slot*D + tl.arange(0, D), key)
    tl.store(v_cache_ptr + slot*D + tl.arange(0, D), value)
```

### 11.3 Slot Mapping

`slot_mapping` 将"逻辑 token 位置"映射为"物理缓存 slot"：

```
对于序列中第 i 个 block 的第 j 个 token:
  slot = block_table[i] * block_size + j

例如: block_table = [3, 7], block_size = 256
  token[0]   → slot = 3*256 + 0   = 768
  token[255] → slot = 3*256 + 255 = 1023
  token[256] → slot = 7*256 + 0   = 1792
  token[300] → slot = 7*256 + 44  = 1836
```

### 11.4 显存预算计算

```python
# 计算可分配给 KV Cache 的显存量
free, total = torch.cuda.mem_get_info()
used = total - free
peak = memory_stats["allocated_bytes.all.peak"]    # 模型+运行时 峰值
current = memory_stats["allocated_bytes.all.current"]  # 持久占用

# 可分配显存 = total * utilization - used - (peak - current)
# (peak - current) 是模型运行时的临时显存开销
available = int(total * gpu_memory_utilization - used - peak + current)

# block 数量 = 可用显存 / 每 block 字节数
num_blocks = available // block_bytes
```

---

## 12. 采样策略 —— Gumbel-Max Trick

### 12.1 Gumbel-Max Trick 原理

目标：从类别分布 `π = softmax(logits/T)` 中采样。

Gumbel-Max 定理：如果 `G_i ~ Gumbel(0,1)` i.i.d.，则：
```
argmax_i [log(π_i) + G_i] ~ Categorical(π)
```

实现上利用 `Exponential(1)` 与 `Gumbel(0,1)` 的关系：
```
G_i = -log(E_i),  E_i ~ Exponential(1)
argmax_i [log(π_i) - log(E_i)] = argmax_i [π_i / E_i]
```

### 12.2 代码实现

```python
# Step 1: 温度缩放
logits = logits / temperatures

# Step 2: softmax → 概率
probs = softmax(logits)

# Step 3: 除以 Exponential(1) 噪声 (等价于 Gumbel 扰动 + argmax)
sample_tokens = (probs / Exponential(1)).argmax(dim=-1)
```

### 12.3 为什么用 Gumbel-Max 而非 multinomial？

- `torch.compile` 可以编译 `softmax / exp / argmax` 的完整计算图
- `argmax` 在 GPU 上比 `multinomial` 更高效
- 避免了 `multinomial` 的 CPU-GPU 同步问题

---

## 13. Ragged Batch —— 变长批处理

### 13.1 概念

在 prefill 阶段，不同序列有不同的 prompt 长度。Ragged Batch 避免 padding：

```
Padding Batch:                    Ragged Batch:
Seq A: [A0, A1, A2, PAD]         input_ids = [A0,A1,A2, B0,B1, C0,C1,C2,C3]
Seq B: [B0, B1, PAD, PAD]        cu_seqlens = [0, 3, 5, 9]
Seq C: [C0, C1, C2, C3]
        ^^^^^^^^^^^^^^^^^
        浪费了 PAD token 的计算

Ragged: 所有 token 拼接为 1D，Flash Attention 通过 cu_seqlens 识别边界。
```

### 13.2 cu_seqlens（Cumulative Sequence Lengths）

```python
# 3 个序列，长度分别为 3, 2, 4
cu_seqlens = [0, 3, 5, 9]

# Flash Attention 内部:
# 序列 0: 处理 input_ids[0:3]
# 序列 1: 处理 input_ids[3:5]
# 序列 2: 处理 input_ids[5:9]
```

### 13.3 Prefill vs Decode 的输入差异

| 维度 | Prefill (Ragged) | Decode |
|------|-----------------|--------|
| input_ids 形状 | (total_tokens,) 1D | (batch_size,) 1D |
| positions 形状 | (total_tokens,) 1D | (batch_size,) 1D |
| 每序列 token 数 | 不等 (prompt 长度不同) | 1 (固定) |
| 需要 cu_seqlens | ✅ 是 | ❌ 否 |
| 需要 context_lens | ❌ 否 | ✅ 是 |
| Flash Attn 接口 | varlen_func | with_kvcache |

---

## 14. 模型架构 —— Qwen3

### 14.1 Decoder-Only Transformer

```
Qwen3ForCausalLM
  ├── Qwen3Model
  │   ├── VocabParallelEmbedding (词嵌入，TP 切分)
  │   ├── Qwen3DecoderLayer × N
  │   │   ├── input_layernorm: RMSNorm
  │   │   ├── self_attn: Qwen3Attention
  │   │   │   ├── qkv_proj: QKVParallelLinear (融合 QKV, 列并行)
  │   │   │   ├── q_norm / k_norm: RMSNorm (Qwen3 特有)
  │   │   │   ├── rotary_emb: RoPE
  │   │   │   ├── attn: Attention (Flash Attention + KV Cache)
  │   │   │   └── o_proj: RowParallelLinear (行并行)
  │   │   ├── post_attention_layernorm: RMSNorm
  │   │   └── mlp: Qwen3MLP
  │   │       ├── gate_up_proj: MergedColumnParallelLinear (融合, 列并行)
  │   │       ├── act_fn: SiluAndMul (SwiGLU)
  │   │       └── down_proj: RowParallelLinear (行并行)
  │   └── norm: RMSNorm (最终归一化)
  └── lm_head: ParallelLMHead (词表并行)
```

### 14.2 Qwen3 的关键设计

#### Q/K Normalization

```python
if not self.qkv_bias:
    q = self.q_norm(q)  # RMSNorm 对 Q 做归一化
    k = self.k_norm(k)  # RMSNorm 对 K 做归一化
```

这是 Qwen3 的特殊设计：当不使用 bias 时，在 attention 计算前对 Q 和 K 施加 RMSNorm。目的是防止 attention logits 过大（尤其在长序列时），提高数值稳定性。

#### Pre-Norm 残差流

```python
# 融合残差 + RMSNorm（Qwen3 DecoderLayer 风格）
def forward(positions, hidden_states, residual):
    # residual: 上一个 sublayer 的"原始输入"
    # 融合: hidden_states = hidden_states + residual, 然后 RMSNorm
    hidden_states, residual = input_layernorm(hidden_states, residual)
    hidden_states = self_attn(positions, hidden_states)
    hidden_states, residual = post_attention_layernorm(hidden_states, residual)
    hidden_states = mlp(hidden_states)
    return hidden_states, residual
```

**残差流的设计意图：** residual 始终保存"norm 之前的值"，每层做 "norm(residual + output)"。这种设计模拟了 Post-Norm 的稳定性，但保持了 Pre-Norm 的训练友好性。

#### GQA 配置（Qwen3-0.6B）

```
num_attention_heads = 16    (Q heads)
num_key_value_heads = 8     (KV heads)
→ 每 2 个 Q head 共享 1 组 KV（压缩比 2:1）
→ KV Cache 大小减少 50%（与 MHA 相比）
```

#### 高 RoPE Base

Qwen3 使用 `rope_theta = 1,000,000`（Llama 为 10,000）。更高的 base 意味着：
- 频率范围更广（涵盖更多波长）
- 对长序列的外推能力更强
- 支持 `rope_scaling` 动态调整 base（NTK-aware scaling）

---

## 15. 权重加载与 TP 适配

### 15.1 Safetensors 加载

```python
for file in glob("*.safetensors"):
    with safe_open(file, "pt", "cpu") as f:
        for weight_name in f.keys():
            # 1. 检查是否需要名称映射（融合参数）
            for k in packed_modules_mapping:
                if k in weight_name:
                    new_name, shard_id = packed_modules_mapping[k]
                    # 2. 调用自定义 weight_loader
                    param.weight_loader(param, tensor, shard_id)
                    break
            else:
                # 3. 默认直接复制
                param.data.copy_(tensor)
```

### 15.2 Packed Modules Mapping

```python
packed_modules_mapping = {
    "q_proj":    ("qkv_proj",    "q"),   # Q → QKV 融合的 Q 部分
    "k_proj":    ("qkv_proj",    "k"),   # K → QKV 融合的 K 部分
    "v_proj":    ("qkv_proj",    "v"),   # V → QKV 融合的 V 部分
    "gate_proj": ("gate_up_proj", 0),    # Gate → Gate/Up 融合的 gate 部分
    "up_proj":   ("gate_up_proj", 1),    # Up → Gate/Up 融合的 up 部分
}
```

### 15.3 自定义 Weight Loader

每种线性层有自己专属的 `weight_loader`：

```python
# QKVParallelLinear: 按 head 分配
def weight_loader(param, loaded_weight, shard_id):
    if shard_id == "q":
        offset = 0
        size = num_heads * head_size
    elif shard_id == "k":
        offset = num_heads * head_size
        size = num_kv_heads * head_size
    else:  # "v"
        offset = num_heads * head_size + num_kv_heads * head_size
        size = num_kv_heads * head_size
    # 加载当前 rank 的分片
    param[offset:offset+size] = loaded_weight.chunk(tp_size)[tp_rank]
```

---

## 16. 代码导读

### 阅读顺序建议

如果你想深入理解 vLLM 的实现，建议按以下顺序阅读源码：

1. **[config.py](nanovllm/config.py)** — 理解所有可配置参数的含义
2. **[sampling_params.py](nanovllm/sampling_params.py)** — 采样参数
3. **[sequence.py](nanovllm/engine/sequence.py)** — 核心数据结构（序列、页表）
4. **[block_manager.py](nanovllm/engine/block_manager.py)** — PageAttention + Prefix Caching 实现
5. **[scheduler.py](nanovllm/engine/scheduler.py)** — 两阶段调度 + 抢占
6. **[model_runner.py](nanovllm/engine/model_runner.py)** — 模型执行、KV Cache 分配、CUDA Graph
7. **[llm_engine.py](nanovllm/engine/llm_engine.py)** — 顶层编排（step 循环）
8. **[attention.py](nanovllm/layers/attention.py)** — Flash Attention + KV Cache 存储
9. **[linear.py](nanovllm/layers/linear.py)** — TP 切分的线性层
10. **[embed_head.py](nanovllm/layers/embed_head.py)** — 词表并行 Embedding/LM Head
11. **[qwen3.py](nanovllm/models/qwen3.py)** — Qwen3 模型结构
12. **[context.py](nanovllm/utils/context.py)** — 全局上下文传递
13. **[loader.py](nanovllm/utils/loader.py)** — 权重加载

### 核心概念速查

| 概念 | 文件 | 一句话解释 |
|------|------|-----------|
| PageAttention | `block_manager.py` | KV Cache 分页管理，类比 OS 虚拟内存 |
| Block Table | `sequence.py` | 序列的"页表"，逻辑位置 → 物理 block |
| Prefix Caching | `block_manager.py:compute_hash` | 链式哈希复用相同前缀的 KV Cache |
| Chunked Prefill | `scheduler.py:schedule` | 长 prompt 分多次 prefill，避免"饿死"短请求 |
| Preemption | `scheduler.py:preempt` | 显存不足时抢占序列，类似页面置换 |
| CUDA Graph | `model_runner.py:capture_cudagraph` | 录制 GPU 操作序列，decode 加速 |
| Tensor Parallelism | `linear.py` | 权重按维度切分到多 GPU |
| Ragged Batch | `model_runner.py:prepare_prefill` | 变长序列拼接为 1D，避免 padding |
| Slot Mapping | `model_runner.py` | 逻辑 token 位置 → 物理缓存 slot |
| Gumbel-Max | `sampler.py` | 可微分的类别采样技巧 |
| Fused QKV | `linear.py:QKVParallelLinear` | Q/K/V 三次矩阵乘法融合为一次 |
| Q/K Norm | `qwen3.py:Qwen3Attention` | Qwen3 特有的 Q/K 归一化 |
| RMSNorm | `layernorm.py` | 去均值化的 LayerNorm（Llama/Qwen 风格）|
| RoPE | `rotary_embedding.py` | 旋转位置编码，相对位置建模 |
| GQA | `qwen3.py:Qwen3Attention` | 多个 Q head 共享 KV head |

---

## 附录：关键性能数据

基于 Nano-vLLM README 的 benchmark（RTX 4070 Laptop, Qwen3-0.6B）：

- 256 条随机序列（100~1024 tokens 输入输出）
- Nano-vLLM: ~3,300 tok/s
- vLLM: ~2,700 tok/s

Nano-vLLM 性能优于 vLLM 的原因（推测）：
1. 更精简的代码路径（无 vLLM 的多模型兼容层）
2. 融合 QKV + Gate/Up 投影减少了 kernel launch
3. Triton store_kvcache 替代了 PyTorch 的 scatter 操作
4. 更激进的 `@torch.compile` 使用

---

> **参考资源**
> - [vLLM 论文: Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
> - [Flash Attention 论文](https://arxiv.org/abs/2205.14135)
> - [RoPE 论文](https://arxiv.org/abs/2104.09864)
> - [GQA 论文](https://arxiv.org/abs/2305.13245)
