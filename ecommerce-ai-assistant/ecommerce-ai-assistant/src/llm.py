"""
LLM 客户端 (DeepSeek / OpenAI 兼容)
==================================

统一封装对话接口。默认走 DeepSeek 官方 OpenAI 兼容端点,
只需在环境变量里配置 DEEPSEEK_API_KEY 即可。

未配置 key 时降级为 EchoLLM,让整条 RAG / Prompt 链路在离线环境下
也能跑通并演示"给了什么上下文、拼了什么 Prompt"。
"""

from __future__ import annotations

import os
from typing import Optional


# ========================================================================== #
# 抽象基类:所有 LLM 后端只需实现 chat(system, user) -> str
# 这样上层(RAG / Prompt)不关心背后是 DeepSeek 还是离线桩,便于替换。
# ========================================================================== #
class BaseLLM:
    def chat(self, system: str, user: str, temperature: float = 0.2) -> str:
        raise NotImplementedError


# ========================================================================== #
# 真实后端:DeepSeek(OpenAI 兼容协议)
# ========================================================================== #
class DeepSeekLLM(BaseLLM):
    """DeepSeek Chat,OpenAI 兼容。需要 `pip install openai`。"""

    def __init__(self, model: str = "deepseek-chat", api_key: Optional[str] = None):
        # 延迟导入:离线环境没装 openai 也不会在导入本模块时报错
        from openai import OpenAI

        self.model = model
        # DeepSeek 走 OpenAI SDK,只需换 base_url;key 优先用传入的,否则读环境变量
        self.client = OpenAI(
            api_key=api_key or os.getenv("DEEPSEEK_API_KEY"),
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        )

    def chat(self, system: str, user: str, temperature: float = 0.2) -> str:
        # 标准 messages 结构:system 放角色/约束,user 放本轮输入
        # temperature 默认较低(0.2),知识库问答要稳定、少发挥
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return resp.choices[0].message.content


# ========================================================================== #
# 离线桩:不真正调模型,只回显 Prompt,用于无 key 时演示与调试
# ========================================================================== #
class EchoLLM(BaseLLM):
    """离线桩:不真正生成,只回显收到的 Prompt,方便调试与演示。"""

    def chat(self, system: str, user: str, temperature: float = 0.2) -> str:
        # 把最终拼好的 system + user 原样打印出来,让人看清"喂给模型的到底是什么"
        return (
            "【离线模式 EchoLLM · 未配置 DEEPSEEK_API_KEY】\n"
            "以下是本应发送给大模型的完整指令,配置 key 后即为真实回答:\n"
            f"\n--- SYSTEM ---\n{system}\n\n--- USER ---\n{user}\n"
        )


# ========================================================================== #
# 工厂函数:有 key 用 DeepSeek,无 key / 初始化失败自动降级
# ========================================================================== #
def get_llm() -> BaseLLM:
    """有 key 用 DeepSeek,无 key 自动降级,保证 demo 永远能跑。"""
    if os.getenv("DEEPSEEK_API_KEY"):
        try:
            return DeepSeekLLM()
        except Exception as e:  # 例如 openai 未安装
            print(f"[warn] DeepSeek 初始化失败({e}),降级为 EchoLLM")
    return EchoLLM()
