"""
模型权重加载器 —— 从 safetensors 文件加载预训练权重到模型。

============================================================
Safetensors 格式
============================================================

Safetensors 是 HuggingFace 推出的安全张量格式，相比 pickle：
- 安全的：不含可执行代码（无 pickle 注入风险）
- 快速的：支持零拷贝加载和延迟加载
- 跨框架：PyTorch、TensorFlow、JAX 通用

文件结构：
- 每个 .safetensors 文件包含一个字典 {weight_name: tensor}
- 大模型通常分片为多个 .safetensors 文件（model-00001-of-00002.safetensors）

============================================================
权重名称映射（packed_modules_mapping）
============================================================

Nano-vLLM 将 HuggingFace 的独立参数融合为复合参数：

HF 格式（分离的 Q/K/V 投影）：
  model.layers.0.self_attn.q_proj.weight  →  Q 投影权重
  model.layers.0.self_attn.k_proj.weight  →  K 投影权重
  model.layers.0.self_attn.v_proj.weight  →  V 投影权重

Nano-vLLM 格式（融合的 QKV 投影）：
  model.layers.0.self_attn.qkv_proj.weight  →  合并的 Q+K+V 投影权重

packed_modules_mapping 描述了如何映射：
  {"q_proj": ("qkv_proj", "q"), "k_proj": ("qkv_proj", "k"), ...}
  含义：包含 "q_proj" 的 w_n → 改为参数 "qkv_proj"，加载标识 "q"

============================================================
自定义 weight_loader
============================================================

每个参数可以有自己的 weight_loader 方法，处理：
1. TP 切分：只加载当前 rank 负责的权重分片
2. 融合参数：确定在融合张量中的偏移位置
3. 特殊处理：如 QKV 按 head 分配、MLP 按中间维度分配
"""

import os
from glob import glob
import torch
from torch import nn
from safetensors import safe_open


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    """默认权重加载器：直接复制"""
    param.data.copy_(loaded_weight)


def load_model(model: nn.Module, path: str):
    """
    从指定目录加载所有 safetensors 权重文件到模型。

    参数:
    - model: 目标模型（已初始化，参数已随机）
    - path: 包含 .safetensors 文件的目录路径

    加载流程：
    1. 获取模型的 packed_modules_mapping（如果有）
    2. 遍历所有 .safetensors 文件
    3. 对每个权重名称：
       a. 检查是否需要映射（packed → 融合参数）
       b. 获取目标参数对象（model.get_parameter）
       c. 调用参数的 weight_loader 方法进行加载
       d. 如果没有自定义 loader，使用默认的复制逻辑

    映射匹配逻辑：
    遍历 packed_modules_mapping 的 key，检查是否包含在权重名称中。
    例如：weight_name = "model.layers.0.self_attn.q_proj.weight"
          key = "q_proj" → 匹配！→ 映射为 "qkv_proj" + shard_id="q"
    """
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})

    for file in glob(os.path.join(path, "*.safetensors")):
        with safe_open(file, "pt", "cpu") as f:
            for weight_name in f.keys():
                # 尝试 packed_modules_mapping 中的每个模式
                for k in packed_modules_mapping:
                    if k in weight_name:
                        # 例如：q_proj → ("qkv_proj", "q")
                        v, shard_id = packed_modules_mapping[k]
                        param_name = weight_name.replace(k, v)
                        param = model.get_parameter(param_name)
                        weight_loader = getattr(param, "weight_loader")
                        weight_loader(param, f.get_tensor(weight_name), shard_id)
                        break  # 已匹配，跳出内层循环
                else:
                    # 不需要映射的普通参数（如 layernorm、embedding 等）
                    param = model.get_parameter(weight_name)
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, f.get_tensor(weight_name))
