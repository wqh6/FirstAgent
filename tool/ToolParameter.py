"""工具参数定义模型。"""

from typing import Any, Optional

from pydantic import BaseModel


class ToolParameter(BaseModel):
    """工具参数定义。

    用于精确描述参数需求，支持类型检查、默认值、枚举等。

    Attributes:
        name: 参数名
        type: 参数类型 (string / number / boolean / array / object)
        description: 参数说明
        required: 是否必填
        default: 默认值
        enum: 可选值列表
    """
    name: str
    type: str = "string"
    description: str = ""
    required: bool = True
    default: Optional[Any] = None
    enum: Optional[list] = None
