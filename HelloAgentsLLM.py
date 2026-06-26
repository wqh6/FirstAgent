"""HelloAgent LLM 客户端 —— 多提供商支持，遵循开闭原则。

通过 LLMProvider 抽象层，添加新提供商只需继承并注册，无需修改本文件。
"""

import json
import os
from typing import Dict, List, Optional

from openai import OpenAI

from LLMProvider import (
    LLMProvider,
    _build_default_providers,
    get_provider_by_name,
)


class HelloAgentLlm:
    """LLM 客户端 — 支持多提供商自动检测与切换。

    内置支持：OpenAI / ModelScope / Zhipu / Gemini / Anthropic / Kim /
             Ollama / vLLM / Local

    扩展方式（不修改本类）::

        class MyProvider(LLMProvider):
            name = "my_provider"
            default_base_url = "https://api.example.com/v1"
            env_key_name = "MY_API_KEY"
            url_patterns = ["api.example.com"]

        HelloAgentLlm.add_provider(MyProvider())
    """

    # ---- 类级提供商注册表 ----
    _providers: List[LLMProvider] = _build_default_providers()

    @classmethod
    def add_provider(cls, provider: LLMProvider, position: int = None) -> None:
        """注册自定义提供商（无需修改 HelloAgentLlm 源码）。

        Args:
            provider: LLMProvider 子类实例
            position: 插入位置（None=末尾），越小检测优先级越高

        Usage::

            HelloAgentLlm.add_provider(MyProvider())          # 末尾追加
            HelloAgentLlm.add_provider(MyProvider(), 0)       # 最高优先级
        """
        if position is None:
            cls._providers.append(provider)
        else:
            cls._providers.insert(position, provider)
        print(f"✅ 提供商 '{provider.name}' 已注册")

    @classmethod
    def get_provider(cls, name: str) -> Optional[LLMProvider]:
        """根据名称获取已注册的提供商实例。"""
        for p in cls._providers:
            if p.name == name:
                return p
        return None

    @classmethod
    def list_providers(cls) -> List[str]:
        """列出所有已注册的提供商名称。"""
        return [p.name for p in cls._providers]

    # ========================================================================
    # 实例
    # ========================================================================

    def __init__(
        self,
        model_name: str = None,
        api_key: str = None,
        base_url: str = None,
        time_out: int = None,
        provider: str = None,
    ):
        self.model_name = model_name or os.getenv("MODEL_NAME")
        self.provider = (
            provider if provider is not None
            else self._auto_detect_provider(api_key, base_url)
        )
        resolved_api_key, resolved_base_url = self._resolve_credentials(api_key, base_url)
        time_out = int(time_out) if time_out else int(os.getenv("TIMEOUT", "60"))
        if not all([self.model_name, resolved_api_key, resolved_base_url]):
            raise ValueError("模型ID、API密钥和服务地址必须被提供或在.env文件中定义。")
        self.client = OpenAI(
            api_key=resolved_api_key,
            base_url=resolved_base_url,
            timeout=time_out,
        )

    # ========================================================================
    # 提供商检测 & 凭证解析（委托给 LLMProvider 子类）
    # ========================================================================

    def _auto_detect_provider(
        self, api_key: Optional[str], base_url: Optional[str]
    ) -> str:
        """遍历已注册提供商，返回首个匹配的名称。

        检测顺序由 _providers 列表顺序决定。
        """
        actual_api_key = api_key or os.getenv("API_KEY")
        actual_base_url = base_url or os.getenv("BASE_URL")

        for p in self._providers:
            if p.detect(actual_api_key, actual_base_url):
                return p.name

        return "auto"  # 无匹配时使用通用环境变量

    def _resolve_credentials(
        self, api_key: Optional[str], base_url: Optional[str]
    ) -> tuple:
        """委托给匹配的提供商实例解析凭证。

        若 provider 为 'auto' 或未注册，回退到通用环境变量。
        """
        provider = self.get_provider(self.provider)
        if provider is not None:
            return (
                provider.resolve_api_key(api_key),
                provider.resolve_base_url(base_url),
            )

        # "auto" 或未知 provider —— 纯环境变量回退
        resolved_api_key = api_key or os.getenv("API_KEY")
        resolved_base_url = base_url or os.getenv("BASE_URL")
        return resolved_api_key, resolved_base_url

    # ========================================================================
    # LLM 调用
    # ========================================================================

    def think(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[dict]] = None,
        temperature: float = 0,
    ) -> Optional[dict]:
        """调用LLM，支持 OpenAI function calling。

        Args:
            messages: 对话消息列表
            tools: OpenAI 格式的工具定义列表（function calling），为 None 时不启用
            temperature: 采样温度

        Returns:
            dict: {"content": str|None, "tool_calls": list|None}
                  解析失败时返回 None
        """
        print(f"{self.model_name} 正在处理...")

        kwargs = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
        }

        # ========== function calling 模式 ==========
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
            try:
                response = self.client.chat.completions.create(**kwargs)
            except Exception as e:
                print(f"[ERROR] 调用LLM API时发生错误: {e}")
                return None

            message = response.choices[0].message
            if message.content:
                print(f"[模型输出] {message.content}")
            if message.tool_calls:
                print("[工具调用]")
                for tc in message.tool_calls:
                    print(f"  → {tc.function.name}({tc.function.arguments})")
            return {"content": message.content, "tool_calls": message.tool_calls or None}

        # ========== 纯文本模式（流式输出） ==========
        try:
            kwargs["stream"] = True
            response = self.client.chat.completions.create(**kwargs)
            print("[OK] 大语言模型响应成功:")
            collected_content = []
            for chunk in response:
                if chunk.choices is None:
                    continue
                content = chunk.choices[0].delta.content or ""
                print(content, flush=True, end="")
                collected_content.append(content)
            print()  # 流式输出结束后换行
            return {"content": "".join(collected_content), "tool_calls": None}

        except Exception as e:
            print(f"[ERROR] 调用LLM API时发生错误: {e}")
            return None
