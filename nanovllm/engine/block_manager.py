"""
KV Cache 块管理器 —— PageAttention 的核心实现。

============================================================
PageAttention 设计原理（类比分页内存管理）
============================================================

传统 KV Cache 方案：
  为每个序列预留一整块连续的显存来存 K/V，类似于操作系统的连续内存分配。
  问题：
  1. 内部碎片（Internal Fragmentation）：序列实际长度 < 预留长度，浪费显存
  2. 外部碎片（External Fragmentation）：不同序列的预留空间之间有空隙
  3. 无法共享：两个序列有相同前缀时，K/V 无法复用

PageAttention 方案（vLLM 的核心创新）：
  - 将 KV Cache 切分成固定大小的 block（类比内存页，如 4KB）
  - 每个序列持有一个 block table（类比页表），记录该序列占用了哪些 block
  - block 之间不需要物理连续，消除了外部碎片
  - 多个序列可以共享同一个 prefix block（Prefix Caching）
  - 通过引用计数（ref_count）管理 block 生命周期

内存布局示例（block_size=256）：

  物理 KV Cache: [Block0] [Block1] [Block2] [Block3] [Block4] ...

  Seq A ("Hello world, how are you?")                 → block_table: [2, 0, 4]
  Seq B ("Hello world, what is the weather like?")    → block_table: [2, 0, 1, 3]
                                                          ^^^^ prefix 共享!

  Seq A 和 Seq B 共享前缀 "Hello world" 的 block 2 和 block 0，
  各自的 block_table 持有对同一物理 block 的引用。

============================================================
Prefix Caching（前缀缓存）实现
============================================================

使用 xxhash 对每个 block 的 token 内容做哈希，得到 block 级别的"指纹"。
哈希采用链式增量计算：
  hash(block_i) = xxhash(token_ids_of_block_i, prefix=hash(block_{i-1}))

这样保证了：
1. 相同内容的 block 必然有相同的 hash
2. 不同前缀下的相同 block 内容也会有不同的 hash（因为前缀不同，语义不同）

查找缓存时，从序列的第一个 block 开始，逐个检查 hash 是否命中：
  - 命中 → 复用该 block（ref_count++，加入序列的 block_table）
  - 未命中 → 停止搜索，后续 block 需要新分配
"""

from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence


class Block:
    """
    单个 KV Cache 块的元数据。

    每个 Block 对应 KV Cache 张量中的一个"槽位"（slot），
    存储固定数量（block_size）token 的 K/V 向量。

    关键字段：
    - ref_count: 引用计数。一个 block 可以被多个序列共享（prefix caching），
                 只有当 ref_count 降为 0 时才能被回收。
    - hash: token 内容的 xxhash 指纹，用于 prefix caching 查找。
    - token_ids: 该 block 存储的原始 token（用于 hash 冲突时的精确比对）。
    """

    def __init__(self, block_id):
        self.block_id = block_id
        """物理 block ID（在 KV Cache 张量中的索引）"""

        self.ref_count = 0
        """
        引用计数。
        - 0: 空闲（在 free_block_ids 中）
        - 1: 被一个序列引用
        - 2+: 被多个序列共享（prefix caching）
        """

        self.hash = -1
        """
        xxhash 哈希值。
        -1 表示未计算（block 空闲或刚分配还未写入数据）。
        """

        self.token_ids = []
        """
        该 block 存储的原始 token IDs。
        用于在 hash 命中后进行精确比对（防止 hash 碰撞导致的错误复用）。
        """

    def update(self, hash: int, token_ids: list[int]):
        """更新 block 的哈希和 token 内容（在写入新数据后调用）"""
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        """
        重置 block 到刚分配的状态。
        ref_count 设为 1（被一个序列引用），hash 和 token_ids 清空。
        """
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:
    """
    KV Cache 的块管理器，负责 block 的分配、回收和 prefix caching。

    核心数据结构：
    - blocks: 所有 block 对象的列表（索引即物理 block ID）
    - hash_to_block_id: 哈希值 → block ID 的映射表（prefix caching 的索引）
    - free_block_ids: 空闲 block ID 的双端队列
    - used_block_ids: 已使用 block ID 的集合
    """

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        """
        所有 block 的列表。
        索引 i 对应 KV Cache 张量中 [i*block_size : (i+1)*block_size] 的 K/V 数据。
        """

        self.hash_to_block_id: dict[int, int] = dict()
        """
        链式哈希 → block ID 的映射。

        关键：由于采用了链式哈希（前缀作为 seed），两个不同序列但有相同前缀的 block
        会有相同的哈希值，从而可以实现前缀共享。
        """

        self.free_block_ids: deque[int] = deque(range(num_blocks))
        """空闲 block ID 队列，O(1) 分配"""

        self.used_block_ids: set[int] = set()
        """已使用 block ID 集合，O(1) 查询"""

    # ===== 哈希计算 =====

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        """
        计算一个 token 序列的 xxhash 哈希值。

        参数:
        - token_ids: 要哈希的 token 序列
        - prefix: 前一个 block 的哈希值（-1 表示没有前缀）

        链式哈希的关键：
        通过把 prefix 作为 xxhash 的 seed 的一部分，使得 hash(block_i) 不仅依赖
        block_i 的内容，还依赖前缀的哈希。这样确保了：
        - 相同前缀下的相同内容 → 相同哈希（可以共享）
        - 不同前缀下的相同内容 → 不同哈希（不能共享，因为 K/V 计算依赖前面的上下文）
        """
        h = xxhash.xxh64()
        if prefix != -1:
            # 将前一个 block 的哈希作为输入的一部分，实现链式哈希
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    # ===== Block 分配和回收 =====

    def _allocate_block(self) -> int:
        """
        分配一个物理 block。

        过程：
        1. 从 free_block_ids 弹出一个空闲 block
        2. 如果该 block 之前有缓存数据，从 hash_to_block_id 中清除
        3. 重置 block（ref_count=1, hash=-1, token_ids=[]）
        4. 加入 used_block_ids

        返回新分配的物理 block ID。
        """
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        assert block.ref_count == 0
        # 清除旧的缓存索引（防止 hash 碰撞导致错误命中）
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]
        block.reset()
        self.used_block_ids.add(block_id)
        return block_id

    def _deallocate_block(self, block_id: int):
        """
        回收一个物理 block 到空闲队列。

        前提条件：block.ref_count == 0（没有任何序列引用它）。
        注意：此时不删除 hash_to_block_id 中的索引！
             保留哈希索引使得后续的 prefix caching 查找仍能命中该 block，
             即使 block 当前是空闲的（它在 hash_to_block_id 中的条目可能
             在 can_allocate 中帮助计算可复用的 block 数量）。
        """
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    # ===== Prefix Caching 核心方法 =====

    def can_allocate(self, seq: Sequence) -> int:
        """
        检查是否能为序列分配所需的全部 KV Cache block，
        并计算可以通过 prefix caching 复用的 block 数量。

        工作流程：
        1. 从序列的第一个 block 开始，逐个计算链式哈希
        2. 在 hash_to_block_id 中查找是否有相同哈希的 block
        3. 如果有，再精确比对 token_ids（防止 hash 碰撞）
        4. 统计可以复用的 block 数和需要新分配的 block 数
        5. 检查空闲 block 是否足够

        返回值：
        - >= 0: 可以分配，返回值 = 可缓存的 block 数
        - -1: 空闲 block 不足，无法分配
        """
        h = -1
        num_cached_blocks = 0
        num_new_blocks = seq.num_blocks
        for i in range(seq.num_blocks - 1):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id.get(h, -1)
            # 需要精确比对 token_ids，防止 hash 碰撞
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                break
            num_cached_blocks += 1
            if block_id in self.used_block_ids:
                num_new_blocks -= 1
        # 注意：最后一个 block 不参与 prefix caching
        # 因为最后一个 block 通常是不完整的（未满 block_size 个 token）
        if len(self.free_block_ids) < num_new_blocks:
            return -1
        return num_cached_blocks

    def allocate(self, seq: Sequence, num_cached_blocks: int):
        """
        为序列分配 KV Cache block 并建立 block_table。

        参数:
        - seq: 要分配 block 的序列
        - num_cached_blocks: 可以通过 prefix caching 复用的 block 数（由 can_allocate 返回）

        分配过程：
        1. 前 num_cached_blocks 个 block：复用缓存
           - 如果已被其他序列使用 → ref_count++
           - 如果空闲但 hash 匹配 → ref_count=1，从 free_block_ids 移出
        2. 剩余 block：新分配（调用 _allocate_block）

        完成后：
        - seq.block_table 被填充
        - seq.num_cached_tokens 被更新
        """
        assert not seq.block_table
        h = -1

        # 第 1 部分：复用 prefix caching 命中的 block
        for i in range(num_cached_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id[h]
            block = self.blocks[block_id]
            if block_id in self.used_block_ids:
                # 被其他序列引用中 → 增加引用计数
                block.ref_count += 1
            else:
                # 空闲但 hash 匹配 → 重新激活
                block.ref_count = 1
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            seq.block_table.append(block_id)

        # 第 2 部分：新分配剩余 block
        for i in range(num_cached_blocks, seq.num_blocks):
            seq.block_table.append(self._allocate_block())

        seq.num_cached_tokens = num_cached_blocks * self.block_size

    def deallocate(self, seq: Sequence):
        """
        释放序列占用的所有 KV Cache block。

        过程：
        1. 倒序遍历 block_table（从最后一个 block 开始）
        2. 对每个 block：ref_count--
        3. 如果 ref_count == 0 → 回收 block 到空闲池

        倒序释放避免了先释放共享前缀 block 导致的中间状态问题。
        """
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    # ===== Decode 阶段的 Block 追加 =====

    def can_append(self, seq: Sequence) -> bool:
        """
        检查序列是否能为下一个 decode token 分配 slot。

        条件：如果序列在 block 边界上（上一个 block 已满），
        则需要一个空闲 block 来存储新的 K/V 数据。
        即：len(seq) % block_size == 1 时（上一个 block 满了，新 token 需要新 block），
        需要有空闲 block。

        如果不是在 block 边界上，则不需要新 block（直接写到当前 block 的下一个 slot）。
        """
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    def may_append(self, seq: Sequence):
        """
        如果序列处于 block 边界，分配一个新 block 用于存储后续的 K/V。

        例如：block_size=256, len(seq)=257（block 0 满了，第 257 个 token 需要 block 1）
        → 分配一个新 block 并追加到 block_table。
        """
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self._allocate_block())

    # ===== 哈希缓存更新 =====

    def hash_blocks(self, seq: Sequence):
        """
        在新调度步骤执行完毕后，更新已完成 block 的哈希缓存。

        只更新"本轮新完成的"block：
        - start: 本轮之前已缓存的最后一个 block 的索引
        - end: 本轮结束后已缓存的最后一个 block 的索引

        这样设计避免了重复哈希已缓存 block 的开销。
        """
        start = seq.num_cached_tokens // self.block_size
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        if start == end:
            return  # 没有新完成的 block
        # 获取 start-1 位置的哈希作为链式哈希的起点
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1
        for i in range(start, end):
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block.block_id
