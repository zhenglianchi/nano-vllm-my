"""
Qwen3 模型架构 —— 基于 HuggingFace Qwen3Config 的完整实现。

============================================================
Qwen3 架构概览
============================================================

Qwen3 是一个 decoder-only Transformer，采用 Pre-Norm 架构：

  Embedding → [DecoderLayer × N] → RMSNorm → LM Head

每个 DecoderLayer 包含两个 sublayer：
  1. Self-Attention（with Q/K-Norm + RoPE + GQA）
  2. SwiGLU MLP

残差连接采用 Pre-Norm 结构（先 Norm 再计算，再加残差）：
  输入 x + residual
    → input_layernorm(x, residual) → (x_norm, new_residual)
    → attention(x_norm) → x
    → post_attention_layernorm(x, residual) → (x_norm, new_residual)
    → mlp(x_norm) → x
    → (x, new_residual) 传递给下一层

============================================================
Qwen3 的关键特点
============================================================

1. Q/K-Norm（Q/K 归一化）：
   当 attention 没有 bias 时，对 Q 和 K 施加 RMSNorm。
   这稳定了训练（防止 attention logits 过大），在推理时也被使用。

2. GQA（Grouped Query Attention）：
   K/V 的 head 数少于 Q 的 head 数，多个 Q head 共享一组 K/V。
   大幅减少 KV Cache 大小，对推理性能友好。

3. 高 RoPE base（1,000,000）：
   相比 Llama 的 10,000，Qwen3 使用极高的 base 值，
   使得模型天然支持更长的序列。

4. SwiGLU MLP：
   Gate + Up 融合投影 → SiLU activation  → Down 投影。

============================================================
TP 适配
============================================================

每层都支持 Tensor Parallelism：
- QKV 投影：列并行（attention heads 按 rank 分配）
- O 投影：行并行（输出汇总需 all_reduce）
- Gate/Up 投影：列并行（MLP 中间维度按 rank 分配）
- Down 投影：行并行（输出汇总需 all_reduce）
- Embedding/LM Head：词表并行
"""

import torch
from torch import nn
import torch.distributed as dist
from transformers import Qwen3Config

from nanovllm.layers.activation import SiluAndMul
from nanovllm.layers.attention import Attention
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.linear import QKVParallelLinear, MergedColumnParallelLinear, RowParallelLinear
from nanovllm.layers.rotary_embedding import get_rope
from nanovllm.layers.embed_head import VocabParallelEmbedding, ParallelLMHead


class Qwen3Attention(nn.Module):
    """
    Qwen3 的 Multi-Head Attention 模块。

    架构细节：
    1. 融合 QKV 投影（一次矩阵乘法得到 Q、K、V）
    2. 可选的 Q/K 归一化（当 qkv_bias=False 时）
    3. RoPE 旋转位置编码
    4. Flash Attention（含 KV Cache 管理）
    5. O 投影

    TP 适配：Q/K/V heads 按 rank 均分。
    """

    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int,
                 max_position: int = 4096 * 32, head_dim: int | None = None,
                 rms_norm_eps: float = 1e-06, qkv_bias: bool = False,
                 rope_theta: float = 10000, rope_scaling: dict | None = None) -> None:
        super().__init__()
        tp_size = dist.get_world_size()

        # ---- 每个 TP rank 的 head 数 ----
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size  # 当前 rank 的 Q head 数

        self.total_num_kv_heads = num_kv_heads
        assert self.total_num_kv_heads % tp_size == 0
        self.num_kv_heads = self.total_num_kv_heads // tp_size  # 当前 rank 的 KV head 数

        self.head_dim = head_dim or hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim    # Q 投影的局部输出大小
        self.kv_size = self.num_kv_heads * self.head_dim  # K/V 投影的局部输出大小
        self.scaling = self.head_dim ** -0.5  # attention 缩放因子 = 1/sqrt(d_k)
        self.qkv_bias = qkv_bias

        # ---- QKV 融合投影（列并行） ----
        self.qkv_proj = QKVParallelLinear(
            hidden_size, self.head_dim,
            self.total_num_heads, self.total_num_kv_heads, bias=qkv_bias,
        )

        # ---- O 投影（行并行，需要 all_reduce） ----
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim, hidden_size, bias=False,
        )

        # ---- RoPE ----
        if isinstance(rope_scaling, dict):
            rope_theta = rope_scaling.get("rope_theta", rope_theta)
        self.rotary_emb = get_rope(
            self.head_dim, rotary_dim=self.head_dim,
            max_position=max_position, base=rope_theta,
        )

        # ---- Flash Attention ----
        self.attn = Attention(self.num_heads, self.head_dim, self.scaling, self.num_kv_heads)

        # ---- Q/K 归一化（Qwen3 核心设计） ----
        # 当没有 bias 时，用 RMSNorm 对 Q 和 K 做归一化（稳定训练）
        if not self.qkv_bias:
            self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Attention 前向传播。

        参数:
        - positions: 每个 token 的位置索引 (num_tokens,)
        - hidden_states: 输入隐藏状态 (num_tokens, hidden_size)
        """
        # 1. QKV 融合投影
        qkv = self.qkv_proj(hidden_states)

        # 2. 分离 Q、K、V
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        # 3. Reshape 为多头格式
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)

        # 4. Q/K 归一化（Qwen3 的特殊设计）
        if not self.qkv_bias:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # 5. RoPE 旋转位置编码
        q, k = self.rotary_emb(positions, q, k)

        # 6. Flash Attention（含 KV Cache 读写）
        o = self.attn(q, k, v)

        # 7. O 投影（行并行，内部含 all_reduce）
        output = self.o_proj(o.flatten(1, -1))
        return output


class Qwen3MLP(nn.Module):
    """
    Qwen3 的 SwiGLU MLP 模块。

    结构：
    hidden_states → [gate_up_proj] → [split gate/up] → [SiLU(gate)*up] → [down_proj] → output

    融合优化：
    - gate_proj 和 up_proj 融合为一个 MergedColumnParallelLinear
    - SiluAndMul 直接对融合输出执行切分和激活
    """

    def __init__(self, hidden_size: int, intermediate_size: int, hidden_act: str) -> None:
        super().__init__()
        # 融合 Gate + Up 投影（列并行）
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size, [intermediate_size] * 2, bias=False,
        )
        # Down 投影（行并行）
        self.down_proj = RowParallelLinear(intermediate_size, hidden_size, bias=False)
        assert hidden_act == "silu"
        self.act_fn = SiluAndMul()

    def forward(self, x):
        gate_up = self.gate_up_proj(x)    # 融合投影
        x = self.act_fn(gate_up)           # SiLU(gate) * up
        x = self.down_proj(x)              # Down 投影
        return x


class Qwen3DecoderLayer(nn.Module):
    """
    Qwen3 的一层 Decoder Layer。

    Pre-Norm 架构（含残差融合）：
    1. input_layernorm(x, residual) → (x_norm, residual)  # 融合残差 + RMSNorm
    2. self_attn(x_norm) → x
    3. post_attention_layernorm(x, residual) → (x_norm, residual)
    4. mlp(x_norm) → x
    5. 返回 (x, residual)
    """

    def __init__(self, config: Qwen3Config) -> None:
        super().__init__()
        self.self_attn = Qwen3Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            max_position=config.max_position_embeddings,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config, 'attention_bias', True),
            head_dim=getattr(config, 'head_dim', None),
            rope_theta=getattr(config, "rope_theta", 1000000),
            rope_scaling=getattr(config, "rope_scaling", None),
        )
        self.mlp = Qwen3MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor,
                residual: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Decoder Layer 前向传播。

        参数:
        - positions: 位置编码（RoPE 需要）
        - hidden_states: 上一层的输出
        - residual: 残差（第一层时为 None）

        返回: (hidden_states, residual) 传递给下一层

        残差流的设计（Qwen3/Llama 风格）：
        - residual 始终是"norm 之前的原始值"
        - 融合的 add_rms_forward 同时完成 residual add 和 normalization
        """
        # Sublayer 1: Self-Attention
        if residual is None:
            # 第一层：没有之前的残差，做纯 RMSNorm
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
        else:
            # 融合残差 + RMSNorm
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states = self.self_attn(positions, hidden_states)

        # Sublayer 2: MLP
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)

        return hidden_states, residual


class Qwen3Model(nn.Module):
    """
    Qwen3 的 Transformer 主干（不含 LM Head）。
    """

    def __init__(self, config: Qwen3Config) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([
            Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)
        ])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """
        Transformer 主干前向传播。

        参数:
        - input_ids: token ID (num_tokens,)
        - positions: 位置索引 (num_tokens,)

        残差流从 None 开始，在每一层之间传递。
        """
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)

        # 最后的 RMSNorm（融合最后的残差）
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class Qwen3ForCausalLM(nn.Module):
    """
    Qwen3 因果语言模型的完整封装。

    继承关系：nn.Module（不继承 HuggingFace 的 PreTrainedModel），
    从头实现了 load_model 的加载逻辑。

    关键设计：
    - packed_modules_mapping：将 HuggingFace 的权重名称映射到本项目的融合参数名
      例如 HF 的 q_proj/k_proj/v_proj → 本项目的 qkv_proj（融合）
    - compute_logits 和 forward 分离：方便 CUDA Graph 复用（图捕获 forward，运行时 compute_logits）
    """

    # 权重名称映射表（HF 名称 → (本项目参数名, 分片标识)）
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),           # Q 投影 → QKV 融合投影的 Q 部分
        "k_proj": ("qkv_proj", "k"),           # K 投影 → QKV 融合投影的 K 部分
        "v_proj": ("qkv_proj", "v"),           # V 投影 → QKV 融合投影的 V 部分
        "gate_proj": ("gate_up_proj", 0),      # Gate 投影 → Gate/Up 融合投影的 gate 部分
        "up_proj": ("gate_up_proj", 1),        # Up 投影 → Gate/Up 融合投影的 up 部分
    }

    def __init__(self, config: Qwen3Config) -> None:
        super().__init__()
        self.model = Qwen3Model(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)

        # 权重绑定（tie_word_embeddings）：embedding 和 lm_head 共享权重
        if config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.embed_tokens.weight.data

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """
        模型前向传播（返回 hidden states，不含 logits 计算）。

        与 compute_logits 分离的原因：
        - CUDA Graph 捕获需要 forward 的输出是固定形状
        - 将 logits 计算（LM Head）放在图外，可以灵活处理 different vocab sizes
        """
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """从 hidden states 计算 logits（通过 LM Head）"""
        return self.lm_head(hidden_states)
