"""
LLM 类 —— Nano-vLLM 的顶层用户接口。

设计意图：
  LLM 直接继承 LLMEngine，作为"空壳子类"存在。
  这种设计让用户可以用更直观的 API：
    from nanovllm import LLM
    llm = LLM("path/to/model")
    outputs = llm.generate(["Hello, world!"])

  而非：
    from nanovllm.engine.llm_engine import LLMEngine
    engine = LLMEngine("path/to/model")
    outputs = engine.generate(["Hello, world!"])

虽然 LLM 目前不添加任何额外方法，但这种分离为未来扩展留下了空间：
- 可以在 LLM 层添加更多用户友好的接口
- LLMEngine 保持为内部实现细节
- 用户不需要知道 "Engine" 的概念
"""

from nanovllm.engine.llm_engine import LLMEngine


class LLM(LLMEngine):
    """Nano-vLLM 的用户入口类，直接继承 LLMEngine 的全部功能。"""
    pass
