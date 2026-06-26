"""工具抽象基类。"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List

from .ToolParameter import ToolParameter


class Tool(ABC):
    """工具基类 — 所有工具必须实现此接口。

    通过统一的 run() 方法执行，通过 get_parameters() 自描述参数，
    通过 to_openai_schema() 自动生成 OpenAI function calling schema。

    Usage::

        class MyTool(Tool):
            def __init__(self):
                super().__init__("my_tool", "工具描述")

            def get_parameters(self):
                return [
                    ToolParameter(name="input", type="string", description="输入文本"),
                ]

            def run(self, parameters: Dict[str, Any]) -> str:
                return f"处理结果: {parameters['input']}"
    """

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description

    # ---- 子类必须实现 ----

    @abstractmethod
    def run(self, parameters: Dict[str, Any]) -> str:
        """执行工具，接受参数字典，返回字符串结果。

        Args:
            parameters: 参数字典，键为参数名，值为参数值

        Returns:
            工具执行结果字符串
        """
        ...

    @abstractmethod
    def get_parameters(self) -> List[ToolParameter]:
        """获取工具参数定义列表。

        Returns:
            ToolParameter 对象列表，用于自动生成 schema 和文档
        """
        ...

    # ---- 自动生成 OpenAI Schema ----

    def to_openai_schema(self) -> Dict[str, Any]:
        """从 ToolParameter 列表自动生成 OpenAI function calling schema。

        避免了手动编写 JSON schema 的繁琐和错误。

        Returns:
            符合 OpenAI function calling 标准的 schema dict
        """
        properties: Dict[str, Dict[str, Any]] = {}
        required: List[str] = []

        for param in self.get_parameters():
            prop: Dict[str, Any] = {
                "type": param.type,
                "description": param.description,
            }
            if param.enum:
                prop["enum"] = param.enum
            if param.default is not None:
                prop["description"] = f"{param.description} (默认: {param.default})"
            properties[param.name] = prop
            if param.required:
                required.append(param.name)

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }
