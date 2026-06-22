"""
RMSNorm（Root Mean Square Normalization）—— Qwen3/Llama 使用的归一化层。

============================================================
RMSNorm vs LayerNorm
============================================================

LayerNorm:
  y = (x - mean) / sqrt(var + eps) * γ + β

RMSNorm:
  y = x / sqrt(mean(x^2) + eps) * γ

核心区别：
1. RMSNorm 不做均值中心化（不减去 mean），只做缩放
2. RMSNorm 计算量更小（少了 mean 计算和减法）
3. 实验表明 RMSNorm 在 LLM 中效果与 LayerNorm 相当甚至更好

============================================================
Fused Residual + RMSNorm（add_rms_forward）
============================================================

传统写法（两次 kernel launch）：
  x = x + residual          # residual add
  x = RMSNorm(x)            # normalization

融合写法（一个 kernel）：
  x = RMSNorm(x + residual) # fused add + norm

优势：
- 减少一次显存读写（避免存储中间结果）
- 减少 kernel launch 开销
- 使用 @torch.compile 进一步优化
"""

import torch
from torch import nn


class RMSNorm(nn.Module):

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        # 可学习的缩放参数 γ（初始化为全 1）
        self.weight = nn.Parameter(torch.ones(hidden_size))

    @torch.compile
    def rms_forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        标准 RMSNorm（不带残差融合）。

        计算: y = x / sqrt(mean(x^2) + eps) * weight

        步骤：
        1. 转 float32（避免 fp16/bf16 精度问题）
        2. 计算 x^2 的均值
        3. x * rsqrt(var + eps)（使用 rsqrt 代替 1/sqrt，性能更好）
        4. 转回原始 dtype，乘以 weight
        """
        orig_dtype = x.dtype
        x = x.float()
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x.mul_(torch.rsqrt(var + self.eps))  # 原地乘法（x *= rsqrt）
        x = x.to(orig_dtype).mul_(self.weight)
        return x

    @torch.compile
    def add_rms_forward(self, x: torch.Tensor, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        融合残差 + RMSNorm（Pre-Norm 架构优化）。

        输入:
        - x: 当前层的输入（经过 attention/mlp 后的结果）
        - residual: 上一层的残差

        过程:
        1. x = x + residual（融合加法）
        2. residual = x（保存为下一层的残差）
        3. x = RMSNorm(x)

        返回: (normalized_x, new_residual)

        这是 Qwen3/Llama Pre-Norm 架构的核心：
        - 每个 sublayer 都先 normalize 再做计算
        - residual 从输入流向输出（跳过 normalize）
        """
        orig_dtype = x.dtype
        # 步骤 1: x = x + residual（转 float32 保证精度）
        x = x.float().add_(residual.float())
        # 步骤 2: 保存新的 residual（转回原始 dtype）
        residual = x.to(orig_dtype)
        # 步骤 3: RMSNorm
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x.mul_(torch.rsqrt(var + self.eps))
        x = x.to(orig_dtype).mul_(self.weight)
        return x, residual

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        """
        统一的前向接口。

        - residual=None: 纯 RMSNorm（用于 embedding 后的第一个 norm）
        - residual!=None: 融合残差 RMSNorm（用于 decoder layer 内部的 norm）
        """
        if residual is None:
            return self.rms_forward(x)
        else:
            return self.add_rms_forward(x, residual)
