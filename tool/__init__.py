"""工具系统包。

提供完整的工具抽象与注册机制：

    from tool import Tool, ToolParameter, ToolRegistry, ToolError

    # Tool 子类方式（推荐）
    class MyTool(Tool):
        ...

    # 函数注册方式（简便）
    registry = ToolRegistry()
    registry.register_function("echo", "回显", echo, parameters={...})
"""

from .ToolError import ToolError
from .ToolParameter import ToolParameter
from .Tool import Tool
from .ToolRegistry import ToolRegistry

__all__ = ["ToolError", "ToolParameter", "Tool", "ToolRegistry"]
