"""
Nano-vLLM 基础使用示例。

运行前请确保：
1. 已安装依赖：pip install nanovllm
2. 模型已下载到本地目录
3. 有充足的 GPU 显存（Qwen3-0.6B 约需 2GB+）
"""

import os
from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer


def main():
    # ===== 1. 加载模型 =====
    # 模型路径：指向 HuggingFace 格式的模型目录
    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    tokenizer = AutoTokenizer.from_pretrained(path)

    # enforce_eager=True: 禁用 CUDA Graph（适合调试，生产环境可设为 False）
    # tensor_parallel_size=1: 单卡推理
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)

    # ===== 2. 设置采样参数 =====
    # temperature=0.6: 适度随机性（<1 减少随机性，>1 增加随机性）
    # max_tokens=256: 每个回复最多生成 256 个 token
    sampling_params = SamplingParams(temperature=0.6, max_tokens=256)

    # ===== 3. 准备 Prompt =====
    prompts = [
        "introduce yourself",
        "list all prime numbers within 100",
    ]
    # 应用 Qwen3 的 chat template（将原始 prompt 格式化为模型期望的格式）
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,             # 返回字符串格式（而非 token IDs）
            add_generation_prompt=True,  # 添加 assistant 前缀（告诉模型开始生成）
        )
        for prompt in prompts
    ]

    # ===== 4. 批量生成 =====
    # llm.generate() 内部处理调度、前缀缓存、KV Cache 管理等所有细节
    outputs = llm.generate(prompts, sampling_params)

    # ===== 5. 输出结果 =====
    for prompt, output in zip(prompts, outputs):
        print("\n")
        print(f"Prompt: {prompt!r}")
        print(f"Completion: {output['text']!r}")
        # output 是一个 dict，包含：
        #   'text': 解码后的文本
        #   'token_ids': 生成的 token ID 列表


if __name__ == "__main__":
    main()
