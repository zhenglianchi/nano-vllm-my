"""
调度器（Scheduler）—— vLLM 的"大脑"，负责决定每一步处理哪些序列。

============================================================
调度策略概述
============================================================

vLLM 采用两阶段调度（Prefill + Decode），每步循环执行：

  Step 1:  先尝试 Prefill（等待队列 → 运行队列）
           ↓  如果没有任何序列可以 prefill
  Step 2:  执行 Decode（运行队列中每个序列生成一个 token）

这种"prefill-first"策略的优势：
- Prefill 通常计算量大（一次处理多个 token），优先执行可以最大化 GPU 利用率
- 当所有序列都在 decode 时，GPU 利用率天然较低（batch 中每个序列只处理 1 token）

============================================================
Chunked Prefill（分块预填充）
============================================================

当单个序列的 prompt 过长（超过 max_num_batched_tokens）时：
  传统做法：整个序列等待，直到有足够的资源一次性 prefill 完
  Chunked Prefill：将长 prompt 切成多个 chunk，每次 prefill 一部分

这样做的优势：
  - 避免长 prompt "饿死"（一直等不到足够的 token budget）
  - 让短 prompt 可以与长 prompt 交替执行，降低延迟

但限制是：一个 step 只能有 1 个序列做 chunked prefill（如果有其他已开始的序列也要 prefill，
则新序列的 chunked prefill 不启动，保持调度简单）。

============================================================
Preemption（抢占）
============================================================

当 decode 阶段某个序列需要新的 KV Cache block 但没有空闲 block 时：
  - 从运行队列中"抢占"一个序列（优先抢占队尾的，即最后一个运行的）
  - 释放被抢占序列的所有 KV Cache block
  - 将被抢占序列放回等待队列头部（下次 prefill 优先处理）

这是 vLLM 处理显存不足的优雅方式，类似于操作系统的虚拟内存页面置换。
"""

from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        """单次最多并发序列数"""

        self.max_num_batched_tokens = config.max_num_batched_tokens
        """
        单次 prefill 最多处理的 token 总数。
        这是 prefill 阶段的"token budget"——所有被 prefill 的序列的
        num_scheduled_tokens 之和不能超过此值。
        """

        self.eos = config.eos
        """EOS token ID，用于判断序列是否结束"""

        self.block_size = config.kvcache_block_size
        """KV Cache block 大小"""

        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        """KV Cache 块管理器"""

        self.waiting: deque[Sequence] = deque()
        """
        等待队列：存放 WAITING 状态的序列。
        - 新到达的请求
        - 被抢占后重新等待的请求
        """

        self.running: deque[Sequence] = deque()
        """
        运行队列：存放 RUNNING 状态的序列。
        所有在 decode 阶段的序列都在此队列中。
        使用 deque 支持高效的左右两端操作。
        """

    def is_finished(self):
        """所有序列（包括等待和运行）是否都已完成"""
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        """将新序列加入等待队列"""
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        """
        调度主函数——决定本轮 step 处理哪些序列。

        返回:
        - scheduled_seqs: 本轮被调度的序列列表
        - is_prefill: True=prefill 阶段, False=decode 阶段

        === Prefill 阶段 ===
        从等待队列头部取出序列，尝试 prefill。
        条件：
        1. 序列数未达到 max_num_seqs
        2. token budget 还有剩余
        3. 有足够的 KV Cache block（can_allocate 返回 >= 0）
        4. 如果剩余 token budget 不够且已有序列被调度，则 skip（chunked prefill 限制）

        === Decode 阶段 ===
        从运行队列取出序列，每个序列 decode 一个 token。
        条件：
        1. 序列数未达到 max_num_seqs
        2. 序列有足够的 KV Cache slot（can_append 成功）
        3. 如果不够 → 抢占其他序列释放 block

        注意：decode 阶段至少保证调度 1 个序列（否则会死锁）。
        """
        scheduled_seqs = []
        num_batched_tokens = 0

        # ======================================================
        # 第 1 阶段：Prefill（优先执行）
        # ======================================================
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]  # 查看队首（不弹出）
            remaining = self.max_num_batched_tokens - num_batched_tokens

            # token budget 已用完，停止 prefill
            if remaining == 0:
                break

            if not seq.block_table:
                # 首次 prefill 该序列：先检查是否有足够的 KV Cache block
                # can_allocate 同时返回可复用的 prefix cache block 数
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:  # 空闲 block 不足
                    break
                # 需要 prefill 的 token 数 = 总 token 数 - 已缓存的 token 数
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                # 续 prefill（chunked prefill）：之前已经 prefill 了一部分
                num_tokens = seq.num_tokens - seq.num_cached_tokens

            # Chunked Prefill 限制：
            # 如果当前 prefill 的 token 数超过 budget 且已有其他序列在 scheduled_seqs 中，
            # 则推迟该序列的 prefill（下一轮再处理）。
            # 这保证了"一个 step 最多只有一个序列做 chunked prefill"的语义。
            if remaining < num_tokens and scheduled_seqs:
                break

            # 首次 prefill：正式分配 block（建立 block_table）
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)

            # 设置本轮要处理的 token 数（考虑 token budget 限制）
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens

            # 如果该序列的 prefill 本轮可以完成 → 转入运行队列
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)

            scheduled_seqs.append(seq)

        # 如果有 prefill 序列，直接返回（本轮不做 decode）
        if scheduled_seqs:
            return scheduled_seqs, True

        # ======================================================
        # 第 2 阶段：Decode
        # ======================================================
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()  # 从左侧弹出

            # 检查是否可以追加新 token 的 K/V 到缓存
            while not self.block_manager.can_append(seq):
                # 空间不足，需要抢占其他序列
                if self.running:
                    # 优先抢占队尾（最后加入的）序列
                    self.preempt(self.running.pop())
                else:
                    # 没有其他序列可抢占，只能抢占自己
                    self.preempt(seq)
                    break
            else:
                # can_append 成功：调度该序列
                seq.num_scheduled_tokens = 1  # decode 每次只处理 1 个 token
                seq.is_prefill = False        # 进入 decode 模式
                self.block_manager.may_append(seq)  # 如果需要，分配新 block
                scheduled_seqs.append(seq)

        # 必须至少调度一个序列（否则死锁 —— 没有序列在处理但也没完成）
        assert scheduled_seqs

        # 恢复运行队列的顺序：将本轮调度的序列逆序放回队首
        # 使用 reversed + extendleft 保持公平的 round-robin 顺序
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def preempt(self, seq: Sequence):
        """
        抢占一个序列：释放其 KV Cache block，放回等待队列。

        被抢占的序列需要重新 prefill（从 prompt 开始），
        因为其 KV Cache 数据已被释放。

        抢占策略：优先抢占队尾的序列（最后运行的），
        即"newest-first"策略，类似于 LRU 的反面。
        """
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True           # 需要重新 prefill
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)    # 放到等待队列队首，优先重新处理

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        """
        模型执行后的后处理：将生成的 token 写入序列，更新状态。

        步骤：
        1. 更新完成 block 的哈希缓存（用于 prefix caching）
        2. 更新 num_cached_tokens（增加本轮已处理的 token）
        3. 如果 prefill 未完成（chunked prefill）→ 等待下一轮
        4. 追加生成的 token 到序列
        5. 检查是否完成（EOS 或达到 max_tokens）

        参数:
        - seqs: 本轮被调度的序列
        - token_ids: 模型为每个序列生成的 token ID
        - is_prefill: 本轮是 prefill 还是 decode
        """
        for seq, token_id in zip(seqs, token_ids):
            # 对新完成的 block 计算 hash 并记录到缓存
            self.block_manager.hash_blocks(seq)

            # 更新缓存进度
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0

            # 如果 prefill 还没有完成（chunked prefill），不生成 token
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue

            # 追加生成的 token
            seq.append_token(token_id)

            # 检查完成条件
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
