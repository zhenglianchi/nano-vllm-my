"""
模型执行器（ModelRunner）—— 负责模型加载、前向传播、KV Cache 管理、CUDA Graph 加速。

============================================================
ModelRunner 的核心职责
============================================================

1. 模型加载与权重分片（TP 支持）
2. KV Cache 显存分配（根据 GPU 显存动态计算 block 数）
3. 输入准备（prefill: ragged batch, decode: padded batch）
4. 模型前向传播（eager / CUDA Graph 两种路径）
5. 采样（从 logits 采样下一个 token）
6. 跨进程通信（Tensor Parallelism 的 rank 0 → worker RPC）

============================================================
Ragged Batch（参差不齐的批次）— Prefill 阶段
============================================================

在 prefill 阶段，不同序列有不同的 prompt 长度。vLLM 使用"ragged batch"格式：
  - 将所有序列的 token 拼接成一个 1D 张量（input_ids）
  - 用 cu_seqlens（cumulative sequence lengths）记录每个序列的边界

例如：Seq A 有 5 个 token，Seq B 有 3 个 token
  input_ids  = [A0, A1, A2, A3, A4, B0, B1, B2]   # 拼接成 1D
  cu_seqlens = [0, 5, 8]                            # 累积长度

Flash Attention 的 varlen 接口原生支持这种格式，可以直接计算
变长序列的 attention，无需 padding 到相同长度。

============================================================
CUDA Graph 加速 — Decode 阶段
============================================================

在 decode 阶段，每步只处理 1 个 token，batch 内的计算模式高度重复。
CUDA Graph 将整个前向传播的 GPU 操作序列录制下来，后续只需
"重放"（replay）而无需逐个 kernel launch，大幅降低 CPU overhead。

限制：
- 只用于 batch_size <= 512 的 decode（更大的 batch 走 eager）
- enforce_eager=True 时禁用
- 图捕获后输入张量尺寸固定（需要动态填充 slot_mapping 等）
"""

import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        """
        初始化 ModelRunner。

        参数:
        - config: 全局配置
        - rank: 当前进程的 TP rank（0 = 主进程）
        - event: 跨进程同步事件（rank 0 用列表给所有 worker 发信号，worker 用单个 event 等待）
        """
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event

        # ---- 初始化分布式环境 ----
        # NCCL（NVIDIA Collective Communications Library）：GPU 间高效通信
        # 使用 TCP 协议在 localhost:2333 建立连接（单机多卡场景）
        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
        torch.cuda.set_device(rank)

        # ---- 构建模型 ----
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)
        torch.set_default_device("cuda")
        self.model = Qwen3ForCausalLM(hf_config)
        load_model(self.model, config.model)  # 从 safetensors 加载权重
        self.sampler = Sampler()

        # ---- 预热和 KV Cache 分配 ----
        self.warmup_model()         # 一次 dry-run 预热 CUDA kernel
        self.allocate_kv_cache()    # 计算并分配 KV Cache 张量
        if not self.enforce_eager:
            self.capture_cudagraph()  # 录制 CUDA Graph（decode 加速）

        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        # ---- Tensor Parallelism: 跨进程通信初始化 ----
        if self.world_size > 1:
            if rank == 0:
                # Rank 0（主进程）：创建共享内存，等待所有 worker 就绪
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)  # 1MB
                dist.barrier()  # 同步屏障：确保所有进程都到达此处
            else:
                # Worker 进程：等待 rank 0 创建共享内存后连接
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()  # 进入事件循环，等待主进程的 RPC 调用

    # ===== 生命周期 =====

    def exit(self):
        """清理资源，退出分布式环境"""
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()  # 删除共享内存
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()

    # ===== 跨进程 RPC（Tensor Parallelism） =====

    def loop(self):
        """
        Worker 进程的事件循环。

        TP worker 的工作模式（主从架构）：
        1. rank 0（主进程）执行调度、输入准备、采样等逻辑
        2. rank > 0（worker）只负责模型的前向传播
        3. 主进程通过共享内存将"方法名 + 参数"序列化发给 worker
        4. worker 反序列化后执行对应方法，结果也在 GPU 上（通过 NCCL 共享）

        这种设计避免了每个 worker 都重新实现调度逻辑，
        但代价是每次调用都需要 pickle 序列化 + 跨进程同步。
        """
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        """
        从共享内存读取 RPC 请求（worker 端）。

        协议格式：
        - 前 4 字节：数据长度 n（小端序 int32）
        - 接下来 n 字节：pickle 序列化的 (方法名, 参数列表)
        """
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()  # 等待主进程的信号
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        """
        向共享内存写入 RPC 请求（rank 0 端）。

        将方法调用序列化后写入共享内存，然后通知所有 worker。
        """
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()  # 唤醒所有等待的 worker

    def call(self, method_name, *args):
        """
        统一的 RPC 调用入口。

        - rank 0：通过 write_shm 发送 RPC 给所有 worker
        - 所有 rank（含 rank 0）：执行本地方法

        这意味着 rank 0 既做"调度者"也做"执行者"。
        """
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    # ===== 模型预热 =====

    def warmup_model(self):
        """
        用模拟输入执行一次 dry-run，预热所有 CUDA kernel。

        为什么需要预热？
        - CUDA kernel 首次调用需要 JIT 编译（torch.compile / Triton）
        - 预热确保后续的 benchmark 数据准确
        - 预热也帮助 CUDA Graph 捕获（图捕获时所有 kernel 路径必须已被编译）
        """
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        # 创建假的序列用于预热
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        self.run(seqs, True)
        torch.cuda.empty_cache()

    # ===== KV Cache 显存分配 =====

    def allocate_kv_cache(self):
        """
        根据 GPU 显存动态计算 KV Cache 大小并分配。

        计算逻辑（vLLM 的显存预算模型）：
        1. 获取 GPU 总显存和已用显存
        2. 峰值已分配 = 模型权重 + 优化器状态 + 其他
        3. 当前已分配 = 持久占用的显存
        4. 可分配给 KV Cache 的显存 = total * gpu_memory_utilization - used - (peak - current)

        其中 (peak - current) 是模型运行时的临时显存开销。
        gpu_memory_utilization 控制"保守程度"：0.9 表示为 KV Cache 保留 90% 的可用显存。

        KV Cache 张量形状：
        (2, num_layers, num_blocks, block_size, num_kv_heads, head_dim)
         ^
         |-- 0: K, 1: V

        每个 attention 层通过指针引用这个大张量的切片，无需复制。
        """
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]

        # 计算每个 block 的字节数
        # 2 (K+V) * num_layers * block_size * num_kv_heads * head_dim * dtype_size
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        block_bytes = (2 * hf_config.num_hidden_layers * self.block_size *
                       num_kv_heads * head_dim * hf_config.dtype.itemsize)

        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        assert config.num_kvcache_blocks > 0

        # 分配 KV Cache 大张量（所有层共享同一块显存区域）
        self.kv_cache = torch.empty(
            2, hf_config.num_hidden_layers, config.num_kvcache_blocks,
            self.block_size, num_kv_heads, head_dim
        )

        # 将 KV Cache 切片的引用绑定到每个 attention 层
        # 例如 layer 0 的 attention: k_cache = kv_cache[0, 0], v_cache = kv_cache[1, 0]
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1

    # ===== 输入准备 =====

    def prepare_block_tables(self, seqs: list[Sequence]):
        """
        构建 block_tables 张量（二维 int32 张量）。

        block_tables 是 PageAttention 的核心输入之一：
        - 形状：(batch_size, max_blocks_per_seq)
        - 每个序列的 block_table 被右填充 -1 到相同长度
        - Flash Attention 通过 block_table 找到每个 KV block 的物理位置

        例如：
        Seq A block_table = [2, 0, 4]  (3 blocks)
        Seq B block_table = [1, 3]     (2 blocks)
        → block_tables = [[2, 0, 4], [1, 3, -1]]
        """
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        """
        构建 Prefill 阶段的所有输入张量。

        使用"ragged batch"格式（详见文件头注释）：
        - input_ids: 1D 张量，所有序列的 token 拼接在一起
        - positions: 1D 张量，每个 token 在各自序列中的位置
        - cu_seqlens_q/k: 累积序列长度（flash attention varlen 接口需要）
        - slot_mapping: 1D 张量，每个 token 在 KV Cache 中的写入位置

        slot_mapping 的计算（PageAttention 的关键）：
        对于序列中第 i 个 block 的第 j 个 token：
          slot = block_table[i] * block_size + j
        这建立了"逻辑 token 位置"到"物理缓存位置"的映射。
        """
        input_ids = []
        positions = []
        cu_seqlens_q = [0]   # Query 的累积序列长度
        cu_seqlens_k = [0]   # Key 的累积序列长度（含 prefix cache）
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None

        for seq in seqs:
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            seqlen_k = end  # Key 的长度包括已缓存的 token

            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))

            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)

            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)

            # 预热阶段：没有 block_table（纯 dry-run）
            if not seq.block_table:
                continue

            # 计算 slot_mapping：将逻辑位置映射到物理 KV Cache slot
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                # block i 的起始 slot
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += start % self.block_size  # 第一个 block 可能不是从头开始

                # block i 的结束 slot
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size

                slot_mapping.extend(range(slot_start, slot_end))

        # 如果存在 prefix cache（K 长度 > Q 长度），需要 block_table
        # Flash Attention 用 block_table 来查找 prefix cache 中的 K/V
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:
            block_tables = self.prepare_block_tables(seqs)

        # 创建 GPU 张量（使用 pin_memory=True 加速 CPU→GPU 传输）
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)

        # 设置全局上下文（供 attention、lm_head、sampler 等模块使用）
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                    slot_mapping, None, block_tables)
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        """
        构建 Decode 阶段的输入张量。

        Decode 阶段的特点（与 prefill 不同）：
        - 每个序列只处理 1 个 token（last_token）
        - 不需要 cu_seqlens（不是 ragged batch）
        - 需要 context_lens（每个序列的当前总长度）用于 flash_attn_with_kvcache
        - slot_mapping 直接指向最后一个 block 的具体 slot
        """
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []

        for seq in seqs:
            input_ids.append(seq.last_token)       # 只输入最后一个 token
            positions.append(len(seq) - 1)          # 最后一个 token 的位置
            context_lens.append(len(seq))            # 序列的当前总长度
            # 最后一个 token 写入的物理 slot 位置
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1)

        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)

        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        """构建采样的温度张量（只在 rank 0 需要，因为采样只在 rank 0 执行）"""
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    # ===== 模型执行 =====

    @torch.inference_mode()  # 禁用 autograd，节省显存和计算
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        """
        执行模型前向传播。

        两种执行路径：
        1. Eager 路径（prefill / enforce_eager / bs > 512）：
           直接调用 model.forward() → compute_logits()

        2. CUDA Graph 路径（decode / !enforce_eager / bs <= 512）：
           将输入写入预分配的图变量 → replay CUDA Graph → 读取输出
           （避免了 CPU 逐个 launch kernel 的开销）
        """
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            # Eager 路径：正常的前向传播
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            # CUDA Graph 路径
            bs = input_ids.size(0)
            context = get_context()
            # 找到 >= bs 的最小可用 batch size 图
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]

            # 将输入写入预分配的图张量（"喂"给录制的图）
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)          # 填充无效值
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables

            graph.replay()  # 重放图：一次性执行所有录制的 GPU 操作
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        """
        完整的推理步骤：准备输入 → 执行模型 → 采样 → 返回 token IDs。

        在 TP 场景下：
        - 所有 rank 都执行 prepare_prefill/prepare_decode 和 run_model
        - 只有 rank 0 执行采样（因为 logits 被 gather 到 rank 0）
        """
        # 准备输入（所有 rank）
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        # 准备采样参数（仅 rank 0）
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        # 模型前向（所有 rank）
        logits = self.run_model(input_ids, positions, is_prefill)
        # 采样（仅 rank 0）
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        reset_context()
        return token_ids

    # ===== CUDA Graph 捕获 =====

    @torch.inference_mode()
    def capture_cudagraph(self):
        """
        为 decode 阶段捕获 CUDA Graph。

        捕获的 batch sizes: [1, 2, 4, 8, 16, 32, 48, 64, ..., 512]
        （小 batch 密度高，因为小 batch 时 kernel launch 开销占比大）

        CUDA Graph 的工作原理：
        1. 用 torch.cuda.graph() 上下文管理器包裹一次完整的前向传播
        2. CUDA 记录所有 GPU 操作（kernel launches, memcpy 等）到图中
        3. 后续调用 graph.replay() 一次性提交所有操作，无 CPU 参与

        限制：
        - 输入张量的形状和数据地址必须固定（因此需要预分配）
        - 图中的动态控制流（if/while）会被"固化"为录制时的路径
        - 不能处理变长输入（所以只用于 decode，不用于 prefill）
        """
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size

        # 预分配固定大小的张量（CUDA Graph 要求地址不变）
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)

        # 要捕获的 batch size 列表
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None  # CUDA Graph 内存池（复用显存）

        # 从大到小捕获（大的先捕获，小的可以复用大的内存池）
        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs],
                       context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            # 第 1 次：warmup（需要在图捕获前先运行一次，确保所有 kernel 已编译）
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])
            with torch.cuda.graph(graph, self.graph_pool):
                # 第 2 次：在图捕获环境中运行，CUDA 记录所有操作
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])
            if self.graph_pool is None:
                self.graph_pool = graph.pool()  # 所有图共享同一内存池
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        # 保存图变量的引用（用于运行时"喂"数据给图）
        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
