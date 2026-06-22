"""
全局上下文（Context）—— 在模型各层之间传递批次信息的单例数据结构。

============================================================
为什么需要 Context？
============================================================

在 vLLM 的推理流程中，attention、lm_head、sampler 等多个模块
都需要访问批次的元信息（如序列长度、slot_mapping、block_tables 等）。

传统做法是将这些信息作为模型 forward 的参数一路传递下来，
但这样会污染整个模型调用栈的接口。

Context 设计提供了一个"旁路通道"：
- ModelRunner.prepare_*() 在模型执行前设置 Context
- 各模块在执行时从 Context 读取所需的信息
- 执行完毕后 reset_context() 清空

类似隐式参数传递，类似于 JAX 的 host_callback 或
React 的 Context API。

============================================================
Prefill vs Decode 的区别
============================================================

                  Prefill                  Decode
─────────────────────────────────────────────────────
is_prefill        True                     False
cu_seqlens_q      累积查询序列长度         不需要（每个序列固定 1 token）
cu_seqlens_k      累积键序列长度           不需要
max_seqlen_q      最长查询长度             不需要
max_seqlen_k      最长键长度               不需要
slot_mapping      所有新 token 的 slot     每个序列最后一个 token 的 slot
context_lens      None                     每个序列的当前总长度
block_tables      有 prefix cache 时设置   总是设置
"""

from dataclasses import dataclass
import torch


@dataclass(slots=True)
class Context:
    """
    存储单次前向传播的批次元信息。

    字段随 is_prefill 变化：
    - Prefill 模式：填充 cu_seqlens_q/k, max_seqlen_q/k
    - Decode 模式：填充 context_lens
    """

    is_prefill: bool = False
    """是否为 prefill 步骤"""

    # ---- Prefill 专用字段 ----
    cu_seqlens_q: torch.Tensor | None = None
    """Query 的累积序列长度（1D int32, 长度=batch_size+1）"""

    cu_seqlens_k: torch.Tensor | None = None
    """Key/Value 的累积序列长度（含 prefix cache 的 token）"""

    max_seqlen_q: int = 0
    """batch 中最长的 query 序列长度"""

    max_seqlen_k: int = 0
    """batch 中最长的 key/value 序列长度"""

    # ---- 通用字段 ----
    slot_mapping: torch.Tensor | None = None
    """
    每个新 token 映射到 KV Cache 的物理 slot 位置（1D int32）。
    长度为 batch 中所有新 token 总数（prefill）或 batch_size（decode）。
    """

    # ---- Decode 专用字段 ----
    context_lens: torch.Tensor | None = None
    """
    每个序列的当前总长度（1D int32, 长度=batch_size）。
    用于 flash_attn_with_kvcache 确定每个序列的有效 K/V 范围。
    """

    # ---- PageAttention 核心字段 ----
    block_tables: torch.Tensor | None = None
    """
    块表（2D int32, 形状=[batch_size, max_blocks_per_seq]）。
    每个序列的 block table，短序列用 -1 填充。
    这是 PageAttention 的核心数据结构，将逻辑位置映射到物理 block。
    """


# 全局单例
_CONTEXT = Context()


def get_context():
    """获取当前步骤的 Context"""
    return _CONTEXT


def set_context(is_prefill, cu_seqlens_q=None, cu_seqlens_k=None,
                max_seqlen_q=0, max_seqlen_k=0, slot_mapping=None,
                context_lens=None, block_tables=None):
    """
    设置当前步骤的 Context（在 prepare_prefill / prepare_decode 中调用）。

    创建一个新的 Context 对象并替换全局单例。
    使用替换而非原地修改，避免跨步骤的状态泄漏。
    """
    global _CONTEXT
    _CONTEXT = Context(is_prefill, cu_seqlens_q, cu_seqlens_k,
                       max_seqlen_q, max_seqlen_k, slot_mapping,
                       context_lens, block_tables)


def reset_context():
    """重置 Context 为空（在每次 run() 结束时调用，防止跨步骤污染）"""
    global _CONTEXT
    _CONTEXT = Context()
