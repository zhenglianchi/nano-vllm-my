from dataclasses import dataclass


@dataclass(slots=True)
class SamplingParams:
    """
    采样参数，控制 LLM 生成文本时的随机性和长度。

    每个请求可以有不同的采样参数，实现 per-request 的精细化控制。
    """

    temperature: float = 1.0
    """
    温度参数，控制输出分布的平滑度。
    - temperature → 0：分布趋近于 one-hot（确定性输出）
    - temperature = 1.0：保持原始概率分布
    - temperature > 1.0：分布更平滑，增加随机性

    注意：本实现不允许 temperature <= 1e-10（即禁止贪心解码），
    始终使用基于 Gumbel-max trick 的随机采样。
    """

    max_tokens: int = 64
    """
    最大生成 token 数（不含 prompt token）。
    当生成的 token 数达到此值或遇到 EOS token 时，序列完成。
    """

    ignore_eos: bool = False
    """
    是否忽略 EOS token。
    如果为 True，即使模型输出 EOS token 也不会停止生成，
    将继续生成直到达到 max_tokens。
    """

    def __post_init__(self):
        assert self.temperature > 1e-10, "greedy sampling is not permitted"
