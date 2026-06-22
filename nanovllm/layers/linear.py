"""
线性层 —— 支持 Tensor Parallelism 的 Linear 层实现。

============================================================
Tensor Parallelism（张量并行）的切分策略
============================================================

在 TP 中，模型参数被切分到多个 GPU，每张 GPU 只持有参数的 1/N。
按切分维度分为三类：

1. ColumnParallel（列并行）：
   - 沿输出维度切分：每张 GPU 持有 [output_size/tp_size, input_size] 的权重
   - 每张 GPU 独立计算，输出是该维度的子集（不需要 all_reduce）
   - 示例：QKV 投影（每张 GPU 处理一部分 head）

2. RowParallel（行并行）：
   - 沿输入维度切分：每张 GPU 持有 [output_size, input_size/tp_size] 的权重
   - 每张 GPU 独立计算后需要 all_reduce 汇总结果
   - 示例：Attention 输出投影、MLP 下投影

3. Replicated（复制）：
   - 不切分，每张 GPU 持有完整副本
   - 无通信开销
   - 示例：小参数层、Embedding（通过 mask+all_reduce 处理）

============================================================
QKV 融合投影（QKVParallelLinear）
============================================================

传统实现：三个独立的 Linear(Q), Linear(K), Linear(V)
融合实现：一个大的 Linear，输出 Q+K+V 拼接在一起

优势：
- 减少 kernel launch 次数（1 次 vs 3 次）
- 提高 GPU 计算效率（更大的矩阵乘法）
- 减少内存访问（输入 hidden_states 只读一次）

Qwen3 的 QKV 融合输出结构（按 head 排列）：
  [Q_head0, ..., Q_headN, K_head0, ..., K_headM, V_head0, ..., V_headM]
  |<── Q heads ──>|<────── KV heads ────────>|<────── KV heads ────────>|

============================================================
Merged Gate/Up 融合投影（MergedColumnParallelLinear）
============================================================

SwiGLU MLP 需要两个投影矩阵（gate_proj 和 up_proj），
融合为一个大的 ColumnParallel 层，一次前向传播同时得到 gate 和 up 的结果。
"""

import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist


def divide(numerator, denominator):
    """整数除法，断言可整除（用于参数切分）"""
    assert numerator % denominator == 0
    return numerator // denominator


class LinearBase(nn.Module):
    """
    线性层基类。

    关键设计：
    - tp_dim: 切分的维度（0=输出维度, 1=输入维度, None=不切分）
    - weight.weight_loader = self.weight_loader: 自定义权重加载方法
      使得 load_model() 可以通过 param.weight_loader() 动态分发
    """

    def __init__(self, input_size: int, output_size: int,
                 bias: bool = False, tp_dim: int | None = None):
        super().__init__()
        self.tp_dim = tp_dim
        self.tp_rank = dist.get_rank()       # 当前 rank（0 ~ tp_size-1）
        self.tp_size = dist.get_world_size()  # TP 总进程数
        self.weight = nn.Parameter(torch.empty(output_size, input_size))
        self.weight.weight_loader = self.weight_loader  # 绑定自定义加载器
        if bias:
            self.bias = nn.Parameter(torch.empty(output_size))
            self.bias.weight_loader = self.weight_loader
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class ReplicatedLinear(LinearBase):
    """
    复制线性层：权重在每张 GPU 上完整复制。

    用于不需要切分的小参数层（如 LayerNorm 的 affine 参数不是 Linear，
    这里是标准的全复制层）。
    """

    def __init__(self, input_size: int, output_size: int, bias: bool = False):
        super().__init__(input_size, output_size, bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        """直接复制完整权重（不切分）"""
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class ColumnParallelLinear(LinearBase):
    """
    列并行线性层：沿输出维度（dim=0）切分。

    切分方式：每张 GPU 持有权重矩阵的前 output_size/tp_size 行。
    所有权重行被平均分配给 tp_size 张 GPU。

    例如：output_size=4096, tp_size=4
    - GPU 0: rows [0:1024]
    - GPU 1: rows [1024:2048]
    - GPU 2: rows [2048:3072]
    - GPU 3: rows [3072:4096]

    不需要 all_reduce（每张 GPU 的输出是总输出的一部分）。
    """

    def __init__(self, input_size: int, output_size: int, bias: bool = False):
        tp_size = dist.get_world_size()
        super().__init__(input_size, divide(output_size, tp_size), bias, 0)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        """只加载当前 rank 对应的权重分片"""
        param_data = param.data
        shard_size = param_data.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class MergedColumnParallelLinear(ColumnParallelLinear):
    """
    合并列并行线性层：将多个相同输入大小的 ColumnParallel 层融合。

    用于 Qwen3 MLP 的 gate_proj + up_proj 融合：
    两个 projection 的输入相同（hidden_states），可以合并为一次矩阵乘法，
    输出后再 split 成 gate 和 up。

    权重布局：[gate_proj_shard, up_proj_shard]（纵向拼接）
    """

    def __init__(self, input_size: int, output_sizes: list[int], bias: bool = False):
        self.output_sizes = output_sizes
        super().__init__(input_size, sum(output_sizes), bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor,
                      loaded_shard_id: int):
        """
        加载合并权重的某个子分量。

        loaded_shard_id: 0=gate_proj, 1=up_proj
        例如 gate_proj 的权重只占用输出维度的前半部分。
        """
        param_data = param.data
        # 找到该子分量在合并权重中的偏移
        shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size
        shard_size = self.output_sizes[loaded_shard_id] // self.tp_size
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        param_data.copy_(loaded_weight)


class QKVParallelLinear(ColumnParallelLinear):
    """
    QKV 融合并行线性层：将 Q、K、V 三个投影合并为一个大的 ColumnParallel。

    权重布局（按 head 排列）：
    [Q_head_0, ..., Q_head_{N-1}, K_head_0, ..., K_head_{M-1}, V_head_0, ..., V_head_{M-1}]
    |<────── N 个 Q head ─────>|<───── M 个 KV head ────>|<───── M 个 KV head ────>|

    其中 N = total_num_heads / tp_size, M = total_num_kv_heads / tp_size。

    对于 GQA（Grouped Query Attention），K/V 的 head 数少于 Q，但布局仍然如上。
    """

    def __init__(self, hidden_size: int, head_size: int,
                 total_num_heads: int, total_num_kv_heads: int | None = None,
                 bias: bool = False):
        tp_size = dist.get_world_size()
        total_num_kv_heads = total_num_kv_heads or total_num_heads
        self.head_size = head_size
        self.num_heads = divide(total_num_heads, tp_size)
        self.num_kv_heads = divide(total_num_kv_heads, tp_size)
        # 总输出 = Q heads * head_size + K heads * head_size + V heads * head_size
        output_size = (total_num_heads + 2 * total_num_kv_heads) * self.head_size
        super().__init__(hidden_size, output_size, bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor,
                      loaded_shard_id: str):
        """
        加载 QKV 融合权重中的某个子分量。

        loaded_shard_id: "q" / "k" / "v"
        shard_offset 计算每个分量在融合权重中的起始位置。
        """
        param_data = param.data
        assert loaded_shard_id in ["q", "k", "v"]
        if loaded_shard_id == "q":
            shard_size = self.num_heads * self.head_size
            shard_offset = 0
        elif loaded_shard_id == "k":
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size
        else:  # "v"
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = (self.num_heads * self.head_size +
                           self.num_kv_heads * self.head_size)
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        param_data.copy_(loaded_weight)


class RowParallelLinear(LinearBase):
    """
    行并行线性层：沿输入维度（dim=1）切分。

    切分方式：每张 GPU 持有权重矩阵的前 input_size/tp_size 列。
    因为输入也是被切分的，每张 GPU 独立做部分内积后需要 all_reduce 汇总。

    例如：input_size=4096, tp_size=4
    - GPU 0: columns [0:1024]     ← 输入也是 [0:1024]
    - GPU 1: columns [1024:2048]  ← 输入也是 [1024:2048]
    - GPU 2: columns [2048:3072]  ← 输入也是 [2048:3072]
    - GPU 3: columns [3072:4096]  ← 输入也是 [3072:4096]

    每张 GPU 输出 [batch, output_size]，all_reduce 后得到完整结果。
    """

    def __init__(self, input_size: int, output_size: int, bias: bool = False):
        tp_size = dist.get_world_size()
        super().__init__(divide(input_size, tp_size), output_size, bias, 1)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        """沿输入维度（dim=1）切分加载权重"""
        param_data = param.data
        if param_data.ndim == 1:  # bias
            param_data.copy_(loaded_weight)
            return
        shard_size = param_data.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播（含 all_reduce）。

        注意 bias 只在 rank 0 上添加（避免重复）。
        """
        y = F.linear(x, self.weight, self.bias if self.tp_rank == 0 else None)
        if self.tp_size > 1:
            dist.all_reduce(y)  # 汇总所有 rank 的部分结果
        return y
