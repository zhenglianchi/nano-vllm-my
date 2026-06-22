from copy import copy
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams


class SequenceStatus(Enum):
    """
    序列的生命周期状态机：

    WAITING ──(prefill 完成)──> RUNNING ──(EOS/达到max_tokens)──> FINISHED
       ^                            |
       └────(被抢占, preempt)───────┘

    - WAITING: 等待被调度（新到达或被抢占的序列）
    - RUNNING: 正在被处理（每步 decode 生成一个 token）
    - FINISHED: 已完成生成
    """
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    """
    序列（Sequence）—— vLLM 中数据流的基本单元。

    每个 Sequence 代表一个用户请求，包含：
    - 完整的 token 序列（prompt + 已生成的 completion）
    - KV Cache 的块表（block_table）：记录该序列占用了哪些缓存块
    - 调度状态跟踪（缓存了多少 token、本轮计划处理多少 token 等）

    关键设计：
    1. block_size 是类级别常量，所有序列共享同一块大小
    2. counter 是类级别自增计数器，给每个序列分配全局唯一 ID
    3. __getstate__/__setstate__ 实现自定义序列化，用于跨进程 TP 通信
       （pickle 序列化时只传必要数据，不传完整的 token_ids）
    """

    # ---- 类级别属性 ----
    block_size = 256
    """KV Cache 块大小（token 数），由 Config.kvcache_block_size 设置"""

    counter = count()
    """全局序列 ID 计数器，使用 itertools.count 实现线程安全的自增"""

    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        # ---- 标识和状态 ----
        self.seq_id = next(Sequence.counter)
        """全局唯一的序列 ID"""

        self.status = SequenceStatus.WAITING
        """序列当前所处的状态（WAITING / RUNNING / FINISHED）"""

        # ---- Token 数据 ----
        self.token_ids = copy(token_ids)
        """完整的 token 序列（prompt + completion），会随着生成不断增长"""

        self.last_token = token_ids[-1]
        """
        序列的最后一个 token。
        在 decode 阶段，每步只需要输入 last_token（单 token 自回归），
        这是一个重要的优化——decode 的输入是 [batch_size] 而非 [batch_size * seq_len]。
        在序列化时，如果 is_prefill=True 则传完整的 token_ids（worker 需要前缀），
        否则只传 last_token（节省跨进程通信开销）。
        """

        self.num_tokens = len(self.token_ids)
        """当前 token 总数（会随着生成不断增长）"""

        self.num_prompt_tokens = len(token_ids)
        """原始 prompt 的 token 数（不变），用于区分 prompt 和 completion"""

        # ---- 调度状态 ----
        self.num_cached_tokens = 0
        """
        已处理并缓存到 KV Cache 中的 token 数。
        初始为 0，每步执行后增加 num_scheduled_tokens。

        在 prefix caching 场景下，初始值可能是缓存命中的 token 数（>0）。
        用于确定下一次 prefill 的起始位置。
        """

        self.num_scheduled_tokens = 0
        """
        本轮调度中计划处理的 token 数。
        - prefill 阶段：要处理的 prompt token 数量
        - decode 阶段：固定为 1（每次只生成一个 token）
        """

        self.is_prefill = True
        """
        是否处于 prefill 模式。
        - True: 序列还有未处理的 prompt token，需要 prefill
        - False: 所有 prompt token 已处理完毕，进入 decode 阶段
        """

        # ---- KV Cache 块表 ----
        self.block_table = []
        """
        KV Cache 块表的 block ID 列表。
        例如 [3, 7, 12] 表示该序列的 K/V 数据存储在 block 3、7、12 中。

        这是 PageAttention 的核心数据结构——类似于操作系统的页表，
        将逻辑序列位置映射到物理 KV Cache block：
        - 第 0 个 block 的 K/V 存储在 block_table[0] 对应的物理 block 中
        - 第 1 个 block 的 K/V 存储在 block_table[1] 对应的物理 block 中
        - ...

        多个序列的 block_table 可以指向同一个物理 block（prefix caching 共享），
        通过 ref_count 引用计数管理 block 的生命周期。
        """

        # ---- 采样参数（从 SamplingParams 复制） ----
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    # ===== 便捷属性和方法 =====

    def __len__(self):
        """序列的 token 总数"""
        return self.num_tokens

    def __getitem__(self, key):
        """按索引获取 token"""
        return self.token_ids[key]

    @property
    def is_finished(self):
        """序列是否已完成"""
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        """已生成的 completion token 数"""
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        """原始 prompt 的 token IDs"""
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        """已生成的 completion token IDs"""
        return self.token_ids[self.num_prompt_tokens:]

    # ===== KV Cache block 相关计算 =====

    @property
    def num_blocks(self):
        """
        该序列需要的 KV Cache block 总数。
        计算公式：ceil(num_tokens / block_size)

        例如：num_tokens=600, block_size=256 → num_blocks=3
        （block 0: tokens [0:256], block 1: tokens [256:512], block 2: tokens [512:600]）
        """
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        """
        最后一个 block 中已占用的 token 数。
        例如：num_tokens=600, block_size=256 → last_block_num_tokens=600-2*256=88

        用于在 decode 阶段计算新 token 应该写入 block 内的哪个 slot 位置。
        """
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        """
        获取第 i 个 block 对应的 token 序列。
        例如：block(1) 返回 token_ids[256:512]（当 block_size=256 时）

        主要用于 prefix caching 的 hash 计算：对整个 block 的 token 做 hash。
        """
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    def append_token(self, token_id: int):
        """
        将新生成的 token 追加到序列末尾。
        每次 decode 步骤后调用。
        """
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    # ===== 跨进程序列化（用于 Tensor Parallelism 的 RPC 通信） =====

    def __getstate__(self):
        """
        自定义 pickle 序列化。

        优化思路：
        - 在 prefill 阶段，worker 需要完整的 token_ids 来计算 KV Cache
        - 在 decode 阶段，worker 只需要 last_token
        - 因此根据 is_prefill 选择性发送数据，减少跨进程通信开销

        注意：seq_id、status 等属性不在序列化中传递（worker 不需要）。
        """
        last_state = self.last_token if not self.is_prefill else self.token_ids
        return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens,
                self.num_scheduled_tokens, self.block_table, last_state)

    def __setstate__(self, state):
        """
        自定义 pickle 反序列化。

        恢复规则：
        - 如果 last_state 是 list → prefill 模式，恢复完整 token_ids
        - 如果 last_state 是 int → decode 模式，只恢复 last_token
        """
        self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, \
            self.num_scheduled_tokens, self.block_table, last_state = state
        if isinstance(last_state, list):
            self.token_ids = last_state
            self.last_token = self.token_ids[-1]
        else:
            self.token_ids = []
            self.last_token = last_state
