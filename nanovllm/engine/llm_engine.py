"""
LLM 引擎 —— vLLM 推理引擎的顶层编排器。

============================================================
LLMEngine 的架构定位
============================================================

LLMEngine 是整个推理系统的"指挥中心"，不直接参与模型计算，
而是协调以下组件完成推理：

                        ┌──────────────┐
    用户请求 ──────────>│  LLMEngine   │
                        └──────┬───────┘
                               │
          ┌────────────────────┼────────────────────┐
          ▼                    ▼                    ▼
    ┌──────────┐      ┌──────────────┐      ┌─────────────┐
    │ Scheduler │      │ ModelRunner  │      │  Tokenizer  │
    │(调度决策) │      │(模型执行+TP) │      │  (编解码)   │
    └──────────┘      └──────────────┘      └─────────────┘
          │                    │
          ▼                    ▼
    ┌──────────────┐   ┌──────────────┐
    │ BlockManager │   │  Qwen3Model  │
    │(KV Cache管理)│   │ (模型计算图) │
    └──────────────┘   └──────────────┘

============================================================
Step 循环
============================================================

  while not is_finished():
      output = step()
      ┌─────────────────────────────────────────┐
      │ step():                                 │
      │   1. scheduler.schedule() → 选择序列    │
      │   2. model_runner.run() → 执行模型      │
      │   3. scheduler.postprocess() → 更新状态 │
      │   4. 返回完成的序列                     │
      └─────────────────────────────────────────┘

============================================================
Tensor Parallelism 进程模型
============================================================

当 tensor_parallel_size > 1 时：
- LLMEngine.__init__ spawn N-1 个子进程（worker）
- 每个 worker 创建自己的 ModelRunner（rank > 0）
- Rank 0（主进程）的 ModelRunner 负责调度和 RPC
- 子进程进入 loop() 等待 RPC 调用
- 退出时 join 所有子进程
"""

import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:

    def __init__(self, model, **kwargs):
        """
        初始化 LLMEngine。

        参数:
        - model: HuggingFace 模型的本地路径
        - **kwargs: 传递给 Config 的额外配置（如 tensor_parallel_size, max_num_seqs 等）

        初始化步骤：
        1. 解析配置（kwargs 过滤出 Config 的有效字段）
        2. 设置 Sequence.block_size（类级别常量）
        3. Spawn TP worker 进程（如果 world_size > 1）
        4. 创建 rank 0 的 ModelRunner
        5. 加载 tokenizer
        6. 创建 Scheduler
        """
        # 将 kwargs 中与 Config 字段匹配的过滤出来
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)

        # 设置类级别的块大小（所有 Sequence 实例共享）
        Sequence.block_size = config.kvcache_block_size

        # ===== 启动 TP Worker 进程 =====
        self.ps = []       # 子进程列表
        self.events = []   # 同步事件列表（rank 0 通过 event 通知 worker）
        ctx = mp.get_context("spawn")  # 使用 spawn 方式（避免 CUDA fork 问题）
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)

        # 创建 rank 0 的 ModelRunner（主进程）
        # rank 0 将 events 列表传入，用于通知所有 worker
        self.model_runner = ModelRunner(config, 0, self.events)

        # 加载 tokenizer（用于将文本编码/解码为 token ID）
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id

        # 创建调度器
        self.scheduler = Scheduler(config)

        # 注册退出时的清理回调
        atexit.register(self.exit)

    def exit(self):
        """清理所有资源：通知 worker 退出，join 所有子进程"""
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        """
        添加一个生成请求。

        - prompt 可以是字符串（自动 tokenize）或 token ID 列表
        - 每个请求被包装为一个 Sequence，加入调度器的等待队列
        """
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    def step(self):
        """
        执行一步推理。

        返回值:
        - outputs: [(seq_id, completion_token_ids), ...] 本轮已完成的序列
        - num_tokens:
            >0 → prefill 处理的 token 数（用于吞吐计算）
            <0 → -(decode 处理的序列数)，用于吞吐计算

        这是 vLLM 增量推理的核心循环单元。
        """
        # 1. 调度：选择本轮处理的序列
        seqs, is_prefill = self.scheduler.schedule()

        # 2. 计算 tokens 数量（用于吞吐统计）
        # prefill: token 总数; decode: 序列数（每个序列 1 token），用负数表示
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)

        # 3. 模型执行（通过 RPC 调用所有 TP rank）
        token_ids = self.model_runner.call("run", seqs, is_prefill)

        # 4. 后处理：更新序列状态
        self.scheduler.postprocess(seqs, token_ids, is_prefill)

        # 5. 收集本轮已完成的序列
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens

    def is_finished(self):
        """所有序列是否都已完成"""
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        """
        主入口函数：批量生成文本。

        参数:
        - prompts: 输入提示列表（字符串或 token ID 列表）
        - sampling_params: 采样参数（单个或为每个 prompt 指定一个）
        - use_tqdm: 是否显示进度条

        返回:
        - list[dict]: 每个 prompt 的生成结果，包含 text 和 token_ids

        工作流程：
        1. 将所有请求添加到调度器
        2. 循环 step() 直到所有序列完成
        3. 实时显示 prefill/decode 吞吐量
        4. 按请求顺序返回结果
        """
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)

        # 统一采样参数格式
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)

        # 添加所有请求
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)

        outputs = {}
        prefill_throughput = decode_throughput = 0.

        # 主循环：逐步推理直到所有序列完成
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()

            # 计算和显示吞吐量
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)

            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })

            # 收集已完成的序列
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)

        pbar.close()

        # 按序列 ID 排序（保持请求的顺序），解码为文本
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
