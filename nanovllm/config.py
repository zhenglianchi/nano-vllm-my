import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    """
    Nano-vLLM 全局配置类，统一管理所有可配置参数。

    使用 @dataclass(slots=True) 减少内存开销，提高属性访问速度。
    """

    # ---- 模型路径 ----
    model: str
    """HuggingFace 格式模型的本地路径（必须是目录）"""

    # ---- 批处理调度相关 ----
    max_num_batched_tokens: int = 16384
    """
    单次 prefill 步骤中最多可处理的 token 总数。
    这是 vLLM 的核心调度约束之一：
    - prefill 阶段：限制一次前向传播能处理的 token 总数（含所有序列）
    - 当序列过长时，会触发 chunked prefill（分块预填充），将长序列拆成多步
    - 值越大，单次 prefill 吞吐越高，但 GPU 显存压力也越大
    """

    max_num_seqs: int = 512
    """
    单次调度中最多可并发的序列数量。
    影响 decode 阶段的吞吐：batch_size 越大，GPU 利用率越高，
    但每个序列的可用 KV Cache 块数量会减少。
    """

    max_model_len: int = 4096
    """
    模型支持的最大序列长度（含 prompt + completion）。
    会被自动限制为不超过 HF config 中的 max_position_embeddings。
    这个值决定了 KV Cache 中每个序列最多需要多少 block。
    """

    # ---- 显存相关 ----
    gpu_memory_utilization: float = 0.9
    """
    GPU 显存利用率，取值范围 (0, 1]。
    用于计算可分配给 KV Cache 的显存总量：
    kv_cache_bytes = total_gpu_mem * gpu_memory_utilization - model_params - other
    值越大，KV Cache 越大，能同时服务的序列越多，但 OOM 风险也越高。
    """

    # ---- 并行相关 ----
    tensor_parallel_size: int = 1
    """
    张量并行（Tensor Parallelism, TP）的 GPU 数量。
    - TP=1：单卡推理
    - TP>1：将模型权重切分到多张 GPU，每张 GPU 负责部分计算
      支持的切分维度包括：注意力头、MLP 中间层、词表等
    - 需要 NCCL 通信库支持
    """

    # ---- 执行模式 ----
    enforce_eager: bool = False
    """
    是否强制使用 eager 模式（禁用 CUDA Graph）。
    默认 False：decode 阶段自动使用 CUDA Graph 加速。
    设为 True：所有步骤走 PyTorch eager 路径，用于调试或兼容性。
    CUDA Graph 通过预录制 GPU 操作序列来减少 kernel launch overhead。
    """

    # ---- HuggingFace 配置（运行时填充） ----
    hf_config: AutoConfig | None = None
    """从 model 路径加载的 HuggingFace 模型配置，在 __post_init__ 中自动填充"""

    # ---- Tokenizer 相关 ----
    eos: int = -1
    """EOS（句子结束）token 的 ID，在 LLMEngine 初始化时从 tokenizer 获取"""

    # ---- KV Cache 相关 ----
    kvcache_block_size: int = 256
    """
    KV Cache 的块大小（token 数）。

    这是 PageAttention 的核心参数：
    - KV Cache 被切分为固定大小的 "block"（页面），每个 block 存储 block_size 个 token 的 K/V
    - block 是 KV Cache 分配和回收的最小单位
    - 256 是一个经验较好的值：既能减少碎片，又不会让 block 过大
    - 必须是 256 的倍数（与 GPU 内存对齐有关）
    """

    num_kvcache_blocks: int = -1
    """
    可用的 KV Cache block 总数。
    在 ModelRunner.allocate_kv_cache() 中根据 GPU 显存动态计算。
    -1 表示尚未初始化。
    """

    def __post_init__(self):
        """初始化后的验证和自动填充"""
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        # 限制最大序列长度不超过模型的设计上限
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
