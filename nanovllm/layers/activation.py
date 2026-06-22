"""
激活函数层 —— SiLU 门控乘法（SwiGLU 激活）。

============================================================
SwiGLU (Swish-Gated Linear Unit)
============================================================

SwiGLU 是现代 LLM（Llama、Qwen、Mistral 等）的标准激活函数，
替代了传统 Transformer 中的 ReLU/GELU：

  SwiGLU(x) = SiLU(gate(x)) * up(x)

其中：
- gate(x) 和 up(x) 是两个独立的线性投影（本实现中融合为一个）
- SiLU(x) = x * sigmoid(x)（也称为 Swish 激活函数）

融合为一次前向传播的方式：
  fused = Linear_fused(x)       # 输出 [hidden, 2*intermediate_size]
  gate, up = fused.chunk(2)     # 沿最后一维对半分
  output = SiLU(gate) * up      # 门控乘法

优势：
- 减少 kernel launch 次数
- SiLU(x) * y 比 SiLU(x) * x 更灵活（门控机制）
"""

import torch
from torch import nn
import torch.nn.functional as F


class SiluAndMul(nn.Module):
    """
    SiLU 门控乘法：SiLU(x) * y

    输入 x 的形状为 [..., 2*intermediate_size]，沿最后一维 split：
    - 前半部分（gate）：走 SiLU 激活
    - 后半部分（up）：直接保留作为乘数

    @torch.compile 编译优化：纯数学运算，无状态，编译后性能提升显著。
    """

    @torch.compile
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 沿最后一维（dim=-1）对半切分
        x, y = x.chunk(2, -1)
        # SiLU(x) = x * sigmoid(x)
        return F.silu(x) * y
