"""工具错误枚举。"""

from enum import Enum


class ToolError(Enum):
    """工具执行错误类型。

    Attributes:
        TOOL_NOT_FOUND: 工具未注册
        INVALID_PARAMS: 参数校验失败
        EXECUTION_ERR: 工具执行时内部异常
    """
    TOOL_NOT_FOUND = "tool_not_found"
    INVALID_PARAMS = "invalid_parameters"
    EXECUTION_ERR = "execution_error"
