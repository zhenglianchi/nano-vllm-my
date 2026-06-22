"""
采样器（Sampler）—— 从 logits 中采样下一个 token。

============================================================
Gumbel-Max Trick 采样
============================================================

本实现使用 Gumbel-Max trick 进行随机采样（而非简单的 argmax）。

标准做法：
  probs = softmax(logits / temperature)
  token = categorical_sample(probs)     # 按概率采样

Gumbel-Max trick：
  g = -log(-log(U))                     # Gumbel 噪声（U ~ Uniform(0,1)）
  token = argmax(log(logits/temperature) + g)
       = argmax(probs / exp(1))         # exp(1) = Exponential(1) 的采样结果

等价性证明（简略）：
  P(argmax(log(π_i) + G_i) = k) = π_k
  即 Gumbel 噪声扰动后 argmax 的结果恰好服从给定的类别分布。

为什么使用 Gumbel-Max？
- 相比 torch.multinomial，可以通过 torch.compile 编译优化
- 利用 exp() 将除法转为对数空间的加法（数值更稳定）
- argmax 比 multinomial 在 GPU 上更高效

============================================================
Temperature（温度）的作用
============================================================

temperature 控制输出的随机性：
- T → 0: softmax 趋近于 one-hot（argmax），输出确定性
- T = 1.0: 保持原始概率分布
- T → ∞: 输出趋近于均匀分布

实现：logits / temperature，然后 softmax。
T 越低，高概率 token 的优势越明显。
"""

import torch
from torch import nn


class Sampler(nn.Module):

    @torch.compile  # 编译优化（纯数学运算，非常适合 compile）
    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):
        """
        使用 Gumbel-Max trick 从 logits 中采样。

        参数:
        - logits: 模型输出的 logits，形状 (batch_size, vocab_size)
        - temperatures: 每个序列的温度参数，形状 (batch_size,)

        返回:
        - sample_tokens: 采样的 token ID，形状 (batch_size,)

        步骤分解：
        1. logits / temperature → 温度缩放
        2. softmax → 概率分布
        3. probs / Exponential(1) → Gumbel-Max trick（等价于 Gumbel 扰动后 argmax）
        4. argmax → 选择概率最高的 token
        """
        # 步骤 1: 温度缩放
        logits = logits.float().div_(temperatures.unsqueeze(dim=1))

        # 步骤 2: softmax 转为概率
        probs = torch.softmax(logits, dim=-1)

        # 步骤 3 + 4: Gumbel-Max trick
        # Exponential(1) 噪声：对均匀分布取 -log 得到指数分布
        # clamp_min 防止除零（虽然理论上 exp(0) = 1 不会为 0）
        # probs / exp(1) 等价于 argmax(log(probs) + Gumbel_noise)
        # 即 argmax(logits/temperature + Gumbel_noise)
        sample_tokens = probs.div_(
            torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)
        ).argmax(dim=-1)

        return sample_tokens
