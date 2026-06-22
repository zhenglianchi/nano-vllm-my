"""
嵌入层和 LM Head —— 支持词表并行的 Embedding 和 Logits 计算。

============================================================
VocabParallelEmbedding（词表并行嵌入）
============================================================

在 TP 场景下，词表被平均切分到各 GPU：
- GPU 0: token [0, vocab_size/tp_size)
- GPU 1: token [vocab_size/tp_size, 2*vocab_size/tp_size)
- ...

每张 GPU 只存储自己负责的那部分词嵌入向量。

前向传播：
1. 输入 token ID 可能落在任意 GPU 的范围
2. 每个 GPU 检查自己的范围，对范围内的 token 查 embedding，范围外的设为 0
3. all_reduce 汇总所有 GPU 的结果

例如：tp_size=2, vocab_size=32000
  GPU 0 存储 token [0, 16000) 的嵌入
  GPU 1 存储 token [16000, 32000) 的嵌入
  token_id = 5000 → GPU 0 有有效输出，GPU 1 输出全零 → all_reduce 后正常

============================================================
ParallelLMHead（并行语言模型头）
============================================================

LM Head 将最后一层 hidden states 映射为 logits（词表大小）。

在 Prefill 阶段的重要优化：
- 只对每个序列的 LAST token 计算 logits（其他位置的 hidden states 不需要）
- 通过 cu_seqlens_q[1:] - 1 定位每序列的最后一个 token

在 Decode 阶段：
- 每个序列只有 1 个 hidden state（当前 token），直接计算
- 使用 dist.gather 将所有 GPU 的部分 logits 汇总到 rank 0 进行采样
"""

import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from nanovllm.utils.context import get_context


class VocabParallelEmbedding(nn.Module):

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.tp_rank = dist.get_rank()
        self.tp_size = dist.get_world_size()
        assert num_embeddings % self.tp_size == 0

        self.num_embeddings = num_embeddings
        self.num_embeddings_per_partition = self.num_embeddings // self.tp_size

        # 当前 GPU 负责的词表范围 [vocab_start_idx, vocab_end_idx)
        self.vocab_start_idx = self.num_embeddings_per_partition * self.tp_rank
        self.vocab_end_idx = self.vocab_start_idx + self.num_embeddings_per_partition

        self.weight = nn.Parameter(torch.empty(self.num_embeddings_per_partition, embedding_dim))
        self.weight.weight_loader = self.weight_loader

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        """沿第 0 维切分加载词嵌入权重"""
        param_data = param.data
        shard_size = param_data.size(0)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(0, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor):
        """
        词嵌入前向传播。

        参数:
        - x: token IDs, 形状 (num_tokens,)

        返回:
        - embedding 结果, 形状 (num_tokens, embedding_dim)

        TP 处理逻辑：
        1. 为 tokens 在当前 GPU 范围内的创建 mask
        2. 将 token ID 重映射到本地索引（减去 vocab_start_idx）
        3. F.embedding 查表
        4. 对范围内外的 token 做 mask
        5. all_reduce 汇总（范围外的全零 + 范围内的有效值 = 完整结果）
        """
        if self.tp_size > 1:
            # 标记哪些 token 在当前 GPU 的词表范围内
            mask = (x >= self.vocab_start_idx) & (x < self.vocab_end_idx)
            # 将 token ID 映射到本地索引（0 ~ num_embeddings_per_partition）
            x = mask * (x - self.vocab_start_idx)

        y = F.embedding(x, self.weight)

        if self.tp_size > 1:
            # mask 范围内外的 token：范围内的保留，范围外的置零
            y = mask.unsqueeze(1) * y
            # 汇总所有 GPU 的结果（全零 + 有效值 = 最终结果）
            dist.all_reduce(y)

        return y


class ParallelLMHead(VocabParallelEmbedding):
    """
    并行语言模型头（Logits 计算层）。

    继承 VocabParallelEmbedding，复用权重切分逻辑。
    LM Head 的权重通常与 embedding 权重共享（tie_word_embeddings）。

    关键区别：
    - Prefill 模式：只对每个序列的最后一个 token 计算 logits
    - Decode 模式：对所有输入 token 计算 logits
    """

    def __init__(self, num_embeddings: int, embedding_dim: int, bias: bool = False):
        assert not bias  # LM Head 通常不需要 bias
        super().__init__(num_embeddings, embedding_dim)

    def forward(self, x: torch.Tensor):
        """
        计算 logits。

        参数:
        - x: hidden states, 形状 (num_tokens, hidden_size)

        返回:
        - logits（仅 rank 0 可见）, 形状 (batch_size, vocab_size)

        Prefill 优化：
        只需每个序列最后一个位置的 hidden state 来计算 logits。
        其他位置不需要（因为 prefill 不逐个生成 token）。

        通过 context.cu_seqlens_q[1:] - 1 定位每个序列的最后一个 token：
        - cu_seqlens_q = [0, 5, 8]（两个序列，分别有 5 和 3 个 token）
        - last_indices = [4, 7]（索引 4 = 第一个序列的最后，索引 7 = 第二个的最后）
        """
        context = get_context()
        if context.is_prefill:
            # 仅取每个序列的最后一个位置
            last_indices = context.cu_seqlens_q[1:] - 1
            x = x[last_indices].contiguous()

        # 计算局部 logits（每张 GPU 只有部分词表的结果）
        logits = F.linear(x, self.weight)

        if self.tp_size > 1:
            # 将所有 GPU 的部分 logits gather 到 rank 0 进行拼接
            # dist.gather: 收集所有 rank 的张量到 rank 0
            all_logits = [torch.empty_like(logits) for _ in range(self.tp_size)] if self.tp_rank == 0 else None
            dist.gather(logits, all_logits, 0)
            # 沿最后一维（词表维）拼接：rank0_part + rank1_part + ... = 完整词表
            logits = torch.cat(all_logits, -1) if self.tp_rank == 0 else None

        return logits
