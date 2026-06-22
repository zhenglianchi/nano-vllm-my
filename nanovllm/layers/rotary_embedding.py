"""
RoPE（Rotary Position Embedding）—— 旋转位置编码。

============================================================
RoPE 的核心原理
============================================================

RoPE 通过旋转变换将位置信息编码到 Q/K 向量中，而不使用
可学习的位置嵌入或绝对位置编码。

数学原理（简化版）：

对于位置 pos 和维度对 (2i, 2i+1)，RoPE 施加一个旋转矩阵：
  θ_i = base^(-2i/d)                     # 频率（高频→低频）

  [x_2i']   [cos(pos*θ_i)  -sin(pos*θ_i)]   [x_2i]
  [x_2i+1'] = [sin(pos*θ_i)   cos(pos*θ_i)] * [x_2i+1]

即：将每个 2D 对 (x_2i, x_2i+1) 视为一个复数，乘以 e^(i*pos*θ_i)。

实现上等价于（针对整个向量）：
  x1, x2 = x.chunk(2)  # 前半和后半各一半
  y1 = x1*cos(pos) - x2*sin(pos)
  y2 = x2*cos(pos) + x1*sin(pos)
  return cat(y1, y2)

============================================================
RoPE 的优势
============================================================

1. 相对位置建模：两个位置之间的 attention score 仅依赖于相对距离
2. 长度外推：可以通过调整 base 值支持更长的序列（如 NTK-aware scaling）
3. 计算高效：只对 Q 和 K 施加（不对 V），额外计算量小
4. 不需要额外参数（无嵌入表）

============================================================
Qwen3 的 RoPE 配置
============================================================

- head_dim = rotary_dim（全维度旋转，无 partial RoPE）
- base = 1000000（高频 base，适配长序列）
- 支持 rope_scaling（通过配置中的 rope_theta 覆盖 base）
"""

from functools import lru_cache
import torch
from torch import nn


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    对输入张量施加旋转位置编码。

    输入:
    - x: 形状 (num_tokens, num_heads, head_dim)
    - cos, sin: 预计算的旋转矩阵分量，形状 (num_tokens, head_dim)

    步骤：
    1. 将 head_dim 维对半切分（x1=前半, x2=后半）
    2. 施加 2D 旋转：y1 = x1*cos - x2*sin, y2 = x2*cos + x1*sin
    3. 拼接 y1 和 y2
    """
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.cat((y1, y2), dim=-1).to(x.dtype)


class RotaryEmbedding(nn.Module):

    def __init__(self, head_size: int, rotary_dim: int,
                 max_position_embeddings: int, base: float) -> None:
        """
        初始化 RoPE 并预计算 cos/sin 缓存。

        参数:
        - head_size: 每个 attention head 的维度
        - rotary_dim: 应用旋转的维度（通常 = head_size，全维度旋转）
        - max_position_embeddings: 预计算的最大序列长度
        - base: RoPE 的 base 参数（控制频率范围，Qwen3 使用 1000000）

        预计算：
        1. inv_freq = 1 / (base^(2i/d))  每个维度对的倒数频率
        2. freqs = outer(pos, inv_freq)  所有位置 × 所有频率
        3. cos/sin 缓存：形状 (max_position, 2*head_dim)
           前 head_dim 列是 cos（对 head_dim/2 对重复），后 head_dim 列是 sin
        """
        super().__init__()
        self.head_size = head_size
        assert rotary_dim == head_size  # Qwen3 使用全维度旋转

        # 计算每个维度对的频率（高频→低频）
        inv_freq = 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))

        # 所有位置的频率矩阵
        t = torch.arange(max_position_embeddings, dtype=torch.float)
        freqs = torch.einsum("i,j -> ij", t, inv_freq)  # (max_pos, head_dim/2)

        # cos 和 sin，并扩展为 (max_pos, head_dim) 大小
        cos = freqs.cos()
        sin = freqs.sin()
        # 拼接为 (max_pos, 2*head_dim)，其中前后对半分别为 cos 和 sin
        cache = torch.cat((cos, sin), dim=-1).unsqueeze_(1)

        # 注册为 buffer（不参与梯度，随模型移动到 GPU）
        self.register_buffer("cos_sin_cache", cache, persistent=False)

    @torch.compile
    def forward(self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor):
        """
        对 Q 和 K 施加 RoPE。

        参数:
        - positions: 每个 token 的位置索引 (num_tokens,)
        - query: Q 张量 (num_tokens, num_heads, head_dim)
        - key: K 张量 (num_tokens, num_kv_heads, head_dim)

        RoPE 只施加在 Q 和 K 上，不施加在 V 上（V 不需要位置信息）。
        """
        # 从缓存中查表获取对应位置的 cos/sin
        cos_sin = self.cos_sin_cache[positions]  # (num_tokens, 1, 2*head_dim)
        cos, sin = cos_sin.chunk(2, dim=-1)       # 各 (num_tokens, 1, head_dim)

        query = apply_rotary_emb(query, cos, sin)
        key = apply_rotary_emb(key, cos, sin)
        return query, key


@lru_cache(1)
def get_rope(head_size: int, rotary_dim: int, max_position: int, base: float):
    """
    RoPE 单例工厂函数。

    使用 @lru_cache(1) 缓存最近一次的创建结果，
    避免为每个 attention 层创建重复的 RoPE 实例。
    """
    return RotaryEmbedding(head_size, rotary_dim, max_position, base)
