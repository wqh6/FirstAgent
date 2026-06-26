"""LLM 提供商抽象层 —— 通过继承添加新提供商，遵循开闭原则。

每个 LLMProvider 子类封装了：
  - 名称标识、默认 Base URL
  - 自动检测规则（环境变量 / URL 特征 / Key 前缀）
  - 凭证解析逻辑

添加新提供商只需定义子类并注册，无需修改 HelloAgentLlm 源码。::

    class MyProvider(LLMProvider):
        name = "my_provider"
        default_base_url = "https://api.example.com/v1"
        env_key_name = "MY_API_KEY"
        url_patterns = ["api.example.com"]

    HelloAgentLlm.add_provider(MyProvider())
"""

import os
from abc import ABC, abstractmethod
from typing import List, Optional


# ============================================================================
# LLMProvider — 抽象基类
# ============================================================================

class LLMProvider(ABC):
    """LLM 提供商抽象基类。

    子类必须覆写 name / default_base_url，可按需覆写检测规则。
    检测优先级：专有环境变量 > URL 特征 > Key 前缀。三个维度的值均从类属
    性读取，无需覆写 detect() 本身（除非有特殊逻辑如 LocalProvider）。
    """

    # ======== 子类必须覆写 ========

    @property
    @abstractmethod
    def name(self) -> str:
        """提供商唯一标识名（如 'openai'、'gemini'）"""
        ...

    @property
    @abstractmethod
    def default_base_url(self) -> str:
        """默认 API Base URL"""
        ...

    # ======== 子类可选覆写（检测规则） ========

    @property
    def env_key_name(self) -> Optional[str]:
        """专用 API Key 环境变量名 — 用于检测 + 凭证解析"""
        return None

    @property
    def url_patterns(self) -> List[str]:
        """base_url 匹配特征 — 命中任一即判定为该提供商"""
        return []

    @property
    def key_prefix(self) -> Optional[str]:
        """API Key 前缀特征（如 OpenAI 的 'sk-proj-'、Anthropic 的 'sk-ant-'）"""
        return None

    # ======== 检测逻辑（模板方法） ========

    def detect(self, api_key: Optional[str] = None, base_url: Optional[str] = None) -> bool:
        """判断当前环境是否匹配此提供商。

        按优先级依次检查：专有环境变量 → URL 特征 → Key 前缀。
        绝大多数子类无需覆写此方法。
        """
        # P1: 专有环境变量已设置
        if self.env_key_name and os.getenv(self.env_key_name):
            return True

        # P2: base_url 域名匹配
        if base_url:
            base_url_lower = base_url.lower()
            if any(p in base_url_lower for p in self.url_patterns):
                return True

        # P3: API Key 前缀匹配
        if api_key and self.key_prefix and api_key.startswith(self.key_prefix):
            return True

        return False

    # ======== 凭证解析 ========

    def resolve_api_key(self, api_key: Optional[str]) -> str:
        """解析 API Key：传入值 > 专有环境变量 > 通用 API_KEY。

        子类可覆写以支持多环境变量回退。
        """
        if api_key:
            return api_key
        if self.env_key_name:
            key = os.getenv(self.env_key_name)
            if key:
                return key
        return os.getenv("API_KEY", "")

    def resolve_base_url(self, base_url: Optional[str]) -> str:
        """解析 Base URL：传入值 > 通用 BASE_URL > 默认地址。"""
        return base_url or os.getenv("BASE_URL") or self.default_base_url

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name})"


# ============================================================================
# 内置提供商
# ============================================================================

class OpenAIProvider(LLMProvider):
    name = "openai"
    default_base_url = "https://api.openai.com/v1"
    env_key_name = "OPENAI_API_KEY"
    url_patterns = ["api.openai.com"]
    key_prefix = "sk-proj-"


class ModelScopeProvider(LLMProvider):
    name = "modelscope"
    default_base_url = "https://api-inference.modelscope.cn/v1/"
    env_key_name = "MODELSCOPE_API_KEY"
    url_patterns = ["api-inference.modelscope.cn"]
    key_prefix = "ms-"


class ZhipuProvider(LLMProvider):
    name = "zhipu"
    default_base_url = "https://open.bigmodel.cn/api/paas/v4/"
    env_key_name = "ZHIPU_API_KEY"
    url_patterns = ["open.bigmodel.cn", "bigmodel.cn"]


class OllamaProvider(LLMProvider):
    name = "ollama"
    default_base_url = "http://localhost:11434/v1"
    url_patterns = [":11434"]


class VllmProvider(LLMProvider):
    name = "vllm"
    default_base_url = "http://localhost:8000/v1"
    url_patterns = [":8000"]


class LocalProvider(LLMProvider):
    """通用本地提供商 — 匹配未被子端口识别的 localhost 地址。"""

    name = "local"
    default_base_url = "http://localhost:11434/v1"

    def detect(self, api_key=None, base_url=None):
        if not base_url:
            return False
        b = base_url.lower()
        if not ("localhost" in b or "127.0.0.1" in b):
            return False
        # 排除已被 Ollama / vLLM 识别的端口
        if ":11434" in b or ":8000" in b:
            return False
        return True


# ============================================================================
# 新增提供商：Gemini / Anthropic / Kim
# ============================================================================

class GeminiProvider(LLMProvider):
    """Google Gemini — 通过 OpenAI 兼容接口访问。

    API Key 获取: https://aistudio.google.com/apikey
    环境变量: GEMINI_API_KEY
    """

    name = "gemini"
    default_base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
    env_key_name = "GEMINI_API_KEY"
    url_patterns = ["generativelanguage.googleapis.com", "gemini"]

    def resolve_api_key(self, api_key=None):
        """Gemini 额外支持 GOOGLE_API_KEY 环境变量回退。"""
        if api_key:
            return api_key
        return (
            os.getenv("GEMINI_API_KEY") or
            os.getenv("GOOGLE_API_KEY") or
            os.getenv("API_KEY", "")
        )


class AnthropicProvider(LLMProvider):
    """Anthropic Claude — 通过 OpenAI 兼容接口访问。

    API Key 获取: https://console.anthropic.com/
    环境变量: ANTHROPIC_API_KEY
    """

    name = "anthropic"
    default_base_url = "https://api.anthropic.com/v1/"
    env_key_name = "ANTHROPIC_API_KEY"
    url_patterns = ["api.anthropic.com"]
    key_prefix = "sk-ant-"


class KimProvider(LLMProvider):
    """月之暗面 Kimi / Moonshot — OpenAI 兼容接口。

    API Key 获取: https://platform.moonshot.cn/
    环境变量: MOONSHOT_API_KEY
    """

    name = "kim"
    default_base_url = "https://api.moonshot.cn/v1"
    env_key_name = "MOONSHOT_API_KEY"
    url_patterns = ["api.moonshot.cn", "moonshot"]

    def resolve_api_key(self, api_key=None):
        """Kim 额外支持 KIMI_API_KEY 环境变量回退。"""
        if api_key:
            return api_key
        return (
            os.getenv("MOONSHOT_API_KEY") or
            os.getenv("KIMI_API_KEY") or
            os.getenv("API_KEY", "")
        )


# ============================================================================
# 全局提供商注册表
# ============================================================================

def _build_default_providers() -> List[LLMProvider]:
    """按检测优先级顺序构建内置提供商列表。

    顺序决定检测优先级 — 越靠前越优先匹配：
    1) 专有环境变量明确的云服务商（OpenAI / ModelScope / Zhipu）
    2) 新增服务商（Gemini / Anthropic / Kim）
    3) 本地服务（Ollama / vLLM / Local）
    """
    return [
        OpenAIProvider(),
        ModelScopeProvider(),
        ZhipuProvider(),
        GeminiProvider(),
        AnthropicProvider(),
        KimProvider(),
        OllamaProvider(),
        VllmProvider(),
        LocalProvider(),
    ]


def get_provider_by_name(name: str) -> Optional[LLMProvider]:
    """根据名称查找已注册的提供商。"""
    for p in _build_default_providers():
        if p.name == name:
            return p
    return None
