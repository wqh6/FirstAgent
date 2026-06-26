"""工具注册表 — 工具系统的管理中枢。"""

from typing import Any, Callable, Dict, List, Optional, Tuple

from .Tool import Tool


class ToolRegistry:
    """工具注册表 — 工具系统的管理中枢。

    功能：
    - 注册：支持 Tool 对象注册 + 普通函数注册
    - 查询：按名称获取执行函数、生成格式化描述
    - Schema：自动生成 OpenAI function calling schema
    - 校验：参数必填/未知字段检查

    Usage::

        registry = ToolRegistry()

        # 方式一：注册 Tool 子类对象
        registry.register_tool(WeatherTool())

        # 方式二：注册普通函数
        registry.register_function("echo", "回显输入", echo,
                                   parameters={"type": "object", "properties": {...}})
    """

    def __init__(self):
        self._tools: Dict[str, Tool] = {}                # Tool 子类对象
        self._functions: Dict[str, Dict[str, Any]] = {}  # 函数工具（向后兼容）

    # ========================================================================
    # 注册
    # ========================================================================

    def register_tool(self, tool: Tool) -> None:
        """注册 Tool 子类对象（推荐方式）。

        适合复杂工具，具备完整的参数定义、类型安全和自文档能力。

        Args:
            tool: Tool 子类的实例
        """
        if tool.name in self._tools:
            print(f"⚠️ 警告: 工具 '{tool.name}' 已存在，将被覆盖。")
        self._tools[tool.name] = tool
        print(f"✅ 工具 '{tool.name}' 已注册。")

    def register_function(
        self,
        name: str,
        description: str,
        func: Callable[..., str],
        parameters: Optional[dict] = None,
    ) -> None:
        """注册普通函数为工具（简便方式）。

        适合简单工具，无需定义 Tool 子类即可快速集成现有函数。

        Args:
            name: 工具名称
            description: 工具描述
            func: 工具函数，接受关键字参数，返回字符串
            parameters: OpenAI 格式的 JSON Schema 参数定义
        """
        if name in self._functions:
            print(f"⚠️ 警告: 工具 '{name}' 已存在，将被覆盖。")
        self._functions[name] = {
            "description": description,
            "func": func,
            "parameters": parameters or {"type": "object", "properties": {}},
        }
        print(f"✅ 工具 '{name}' 已注册。")


    def get_func(self, name: str) -> Tuple[Optional[Callable[..., str]], bool] :
        """按名称获取工具的执行函数。

        Args:
            name: 工具名称

        Returns:
            (可调用对象或None, 是否为Tool对象)
        """
        if name in self._tools:
            return self._tools[name].run , True
        info = self._functions.get(name)
        if info:
            return info["func"], False
        return None , False

    def execute_tool(self, name: str, input_data: str) -> str:
        """便捷执行工具 — 接受单个字符串输入。

        自动适配：
        - Tool 对象：字符串自动映射到第一个必填参数名
        - 函数工具：直接传入字符串

        Args:
            name: 工具名称
            input_data: 输入字符串

        Returns:
            工具执行结果字符串
        """
        func, is_tool = self.get_func(name)
        if func is None:
            return f"错误: 工具 '{name}' 不存在"

        try:
            if is_tool:
                # Tool 对象需要 dict 参数，用第一个必填参数名作为 key
                tool = self._tools[name]
                params = tool.get_parameters()
                first = params[0].name if params else "input"
                return str(func({first: input_data}))
            else:
                return str(func(input_data))
        except Exception as e:
            return f"错误: 执行工具 '{name}' 失败 - {e}"

    def get_tools_description(self) -> str:
        """获取所有工具的格式化描述字符串。

        可直接用于构建 Agent 的 system prompt，让 LLM 了解可用工具。

        Returns:
            格式化的工具列表描述
        """
        lines: List[str] = []

        # Tool 对象描述（包含参数签名）
        for tool in self._tools.values():
            param_parts = []
            for p in tool.get_parameters():
                sig = f"{p.name}: {p.type}"
                if not p.required:
                    sig += "?"
                param_parts.append(sig)
            lines.append(f"- {tool.name}({', '.join(param_parts)}): {tool.description}")

        # 函数工具描述
        for name, info in self._functions.items():
            lines.append(f"- {name}: {info['description']}")

        return "\n".join(lines) if lines else "暂无可用工具"

    # ========================================================================
    # OpenAI Schema 生成
    # ========================================================================

    def to_openai_tools(self) -> list:
        """生成所有工具的 OpenAI function calling schema 列表。

        合并 Tool 对象（自动生成 schema）和函数工具（使用注册时提供的 schema）。

        Returns:
            符合 OpenAI API 格式的工具定义列表
        """
        schemas: list = []

        # Tool 对象：从 ToolParameter 自动生成 schema
        for tool in self._tools.values():
            schemas.append(tool.to_openai_schema())

        # 函数工具：使用注册时提供的原始 schema
        for name, info in self._functions.items():
            schemas.append({
                "type": "function",
                "function": {
                    "name": name,
                    "description": info["description"],
                    "parameters": info["parameters"],
                },
            })

        return schemas

    # ========================================================================
    # 参数校验
    # ========================================================================

    def validate(self, name: str, args: dict) -> Optional[str]:
        """校验工具调用参数。

        检查必填参数是否缺失、是否有未知参数。
        校验通过返回 None，失败返回错误信息字符串。
        """
        if name in self._tools:
            tool = self._tools[name]
            param_map = {p.name: p for p in tool.get_parameters()}
            required = {n for n, p in param_map.items() if p.required}
            return self._validate_args(args, required, set(param_map.keys()))

        info = self._functions.get(name)
        if info is None:
            return None
        props = info["parameters"].get("properties", {})
        required = set(info["parameters"].get("required", []))
        return self._validate_args(args, required, set(props.keys()))

    @staticmethod
    def _validate_args(args: dict, required: set, known: set) -> Optional[str]:
        """参数校验核心：检查必填缺失和未知参数。"""
        missing = required - set(args.keys())
        if missing:
            return f"缺少参数: {', '.join(sorted(missing))}"
        extra = set(args.keys()) - known
        if extra:
            available = ', '.join(sorted(known))
            return f"未知参数: {', '.join(sorted(extra))}，可用: {available}"
        return None

    # ========================================================================
    # 工具参数描述
    # ========================================================================

    def tool_params(self, tool_name: str) -> str:
        """获取指定工具的参数描述信息。

        用于工具调用失败时给 LLM 提供修正提示。

        Args:
            tool_name: 工具名称

        Returns:
            工具的参数描述字符串
        """
        if tool_name in self._tools:
            tool = self._tools[tool_name]
            params_desc = ", ".join(
                f"{p.name}:{p.type}" for p in tool.get_parameters()
            )
            return f"{tool.name}的描述:{tool.description},工具参数为:{params_desc}"

        if tool_name in self._functions:
            info = self._functions[tool_name]
            return f"{tool_name}的描述:{info['description']},工具参数为:{info['parameters']}"

        return ""

    # ========================================================================
    # 属性
    # ========================================================================

    @property
    def names(self) -> list:
        """获取所有已注册工具的名称列表。"""
        return list(self._tools.keys()) + list(self._functions.keys())

    def __repr__(self) -> str:
        return f"ToolRegistry(tools={len(self._tools) + len(self._functions)})"
