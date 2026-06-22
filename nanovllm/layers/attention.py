"""
Attention 层 —— 包含 KV Cache 存储（Triton kernel）和 Flash Attention 调用。

============================================================
KV Cache 的核心原理
============================================================

在自回归生成中，每个 token 的 attention 计算需要所有之前 token 的 K/V。
如果每次都重新计算所有历史的 K/V，计算量会随序列长度平方增长。

KV Cache 将此优化为：
- Prefill 阶段：一次计算 prompt 所有 token 的 K/V，存入缓存
- Decode 阶段：只计算新 token 的 K/V，从缓存读取历史的 K/V
  计算量从 O(n^2) 降为 O(n)

============================================================
Triton store_kvcache 的作用
============================================================

在计算完 Q/K/V 后，需要将新的 K/V 存储到预分配的 KV Cache 张量中。
store_kvcache_kernel 是一个简单的 Triton kernel，根据 slot_mapping
将每个 token 的 K/V 写入到对应的物理 slot。

为什么用 Triton 而非 PyTorch 操作？
- PyTorch 的 index_put_ / scatter 操作在某些形状下效率不高
- Triton 提供更精细的内存访问模式控制
- 这里是很简单的 element-wise 写入，Triton kernel 非常轻量

============================================================
Flash Attention varlen vs with_kvcache
============================================================

- flash_attn_varlen_func: 用于 prefill 阶段
  输入是"ragged"（拼接的变长序列），通过 cu_seqlens 标识序列边界
  - 支持 block_table 参数：当有 prefix cache 时，从 KV Cache 读历史 K/V

- flash_attn_with_kvcache: 用于 decode 阶段
  输入是新 token 的 Q（batch_size 个），K/V 从 cache 中读取
  - 通过 cache_seqlens 知道每个序列的有效 K/V 范围
  - 通过 block_table 找到物理 cache 位置
"""

import torch
from torch import nn
import triton
import triton.language as tl

from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from nanovllm.utils.context import get_context


@triton.jit
def store_kvcache_kernel(
    key_ptr,           # 指向新计算出的 K 张量的指针
    key_stride,         # K 张量的第 0 维 stride（行间距）
    value_ptr,          # 指向新计算出的 V 张量的指针
    value_stride,       # V 张量的第 0 维 stride
    k_cache_ptr,        # K 缓存的基地址指针
    v_cache_ptr,        # V 缓存的基地址指针
    slot_mapping_ptr,   # slot 映射数组指针（第 i 个 token 要写入哪个 slot）
    D: tl.constexpr,    # 每个 token 的 K/V 元素数（num_heads * head_dim）
):
    """
    Triton kernel: 将新计算的 K/V 存入预分配的 KV Cache。

    每个 Triton program（线程块）处理 1 个 token 的 K/V 写入。
    总共启动 N 个 program（N = 本轮 token 总数）。

    如果 slot == -1，说明该位置不需要写入（CUDA Graph 中用于填充）。
    """
    idx = tl.program_id(0)                      # 当前 program 的 ID (= token 索引)
    slot = tl.load(slot_mapping_ptr + idx)       # 该 token 对应的物理 slot
    if slot == -1:
        return  # 无效 slot（CUDA Graph 填充位）

    # 计算该 token 的 K/V 在输入张量中的起始偏移
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)

    # 加载 K/V
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)

    # 计算该 token 的 K/V 在缓存张量中的起始偏移
    cache_offsets = slot * D + tl.arange(0, D)

    # 写入缓存
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(key: torch.Tensor, value: torch.Tensor,
                  k_cache: torch.Tensor, v_cache: torch.Tensor,
                  slot_mapping: torch.Tensor):
    """
    启动 store_kvcache_kernel，将新 token 的 K/V 写入缓存。

    参数:
    - key: 新计算的 K，形状 (N, num_heads, head_dim)
    - value: 新计算的 V，形状 (N, num_heads, head_dim)
    - k_cache: 全局 K 缓存，形状 (num_blocks, block_size, num_heads, head_dim)
    - v_cache: 全局 V 缓存，形状 (num_blocks, block_size, num_heads, head_dim)
    - slot_mapping: 每个 token 的写入 slot，形状 (N,)

    N = batch 中所有新处理 token 的数量：
    - prefill: 所有新 prefill token 的总数
    - decode: batch_size（每个序列 1 个 token）
    """
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim

    # 验证 stride 假设（Triton kernel 的正确性依赖这些假设）
    assert key.stride(-1) == 1 and value.stride(-1) == 1        # head_dim 维连续
    assert key.stride(1) == head_dim and value.stride(1) == head_dim  # num_heads 维
    assert k_cache.stride(1) == D and v_cache.stride(1) == D    # block_size 维
    assert slot_mapping.numel() == N

    # 启动 N 个 Triton program，每个 program 处理 1 个 token
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0),
                                k_cache, v_cache, slot_mapping, D)


class Attention(nn.Module):

    def __init__(self, num_heads, head_dim, scale, num_kv_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale  # attention 缩放因子，通常 = 1/sqrt(head_dim)
        self.num_kv_heads = num_kv_heads

        # K/V 缓存的引用（在 allocate_kv_cache 时被设置为全局缓存的切片）
        # 初始化为空张量（在预热阶段不触发 store_kvcache）
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        """
        Attention 前向传播。

        输入:
        - q: Query，形状 (num_tokens, num_heads, head_dim)
        - k: Key（新计算的），形状 (num_tokens, num_kv_heads, head_dim)
        - v: Value（新计算的），形状 (num_tokens, num_kv_heads, head_dim)

        注意：num_heads 可能 != num_kv_heads（GQA/MQA）
        Flash Attention 内部处理 GQA 的 head 扩展。

        流程：
        1. 将新的 K/V 写入 KV Cache（通过 Triton kernel）
        2. 根据 is_prefill 选择不同的 Flash Attention 路径
        """
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache

        # 步骤 1：将新计算的 K/V 写入缓存
        # 条件：缓存非空（预热阶段不写缓存，因为预热用的是假序列）
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)

        # 步骤 2：Flash Attention
        if context.is_prefill:
            # === Prefill 路径 ===
            # 使用 varlen（变长）接口，cu_seqlens 标识序列边界
            if context.block_tables is not None:
                # 有 prefix cache：K/V 从 cache 读取而非用新计算的
                # 因为 prefix cache 中包含了本条序列之前的 K/V 数据
                k, v = k_cache, v_cache
            o = flash_attn_varlen_func(
                q, k, v,
                max_seqlen_q=context.max_seqlen_q,
                cu_seqlens_q=context.cu_seqlens_q,
                max_seqlen_k=context.max_seqlen_k,
                cu_seqlens_k=context.cu_seqlens_k,
                softmax_scale=self.scale,
                causal=True,                    # causal mask（因果注意力）
                block_table=context.block_tables  # PageAttention 块表
            )
        else:
            # === Decode 路径 ===
            # 每个序列只有一个新 token 的 Q，但 K/V 在 cache 中有整个序列的长度
            o = flash_attn_with_kvcache(
                q.unsqueeze(1),                 # 增加 seqlen 维度：(bs) → (bs, 1)
                k_cache, v_cache,               # 从全局缓存读取历史 K/V
                cache_seqlens=context.context_lens,  # 每个序列的有效 K/V 长度
                block_table=context.block_tables,
                softmax_scale=self.scale,
                causal=True
            )
        return o
