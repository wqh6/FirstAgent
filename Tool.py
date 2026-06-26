"""工具系统 — [兼容重导出层]

本模块保留用于向后兼容，所有实现已拆分到 tool/ 包中：

    tool/ToolError.py        — ToolError 枚举
    tool/ToolParameter.py    — ToolParameter 参数模型
    tool/Tool.py             — Tool 抽象基类
    tool/ToolRegistry.py     — ToolRegistry 注册表
    tool/__init__.py         — 统一导出

原有 import 语句无需修改，此文件会自动重导出所有符号。
推荐新代码使用: from tool import Tool, ToolParameter, ToolRegistry, ToolError
"""

# 从 tool 包重导出所有公共符号，保持向后兼容
from tool import ToolError, ToolParameter, Tool, ToolRegistry  # noqa: F401 — re-export

__all__ = ["ToolError", "ToolParameter", "Tool", "ToolRegistry"]
