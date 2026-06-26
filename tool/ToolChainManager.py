"""工具链 — 支持多个工具的顺序执行与结果传递。"""

from typing import Any, Dict, List, Optional

from tool import ToolRegistry


class ToolChain:
    """工具链 - 支持多个工具的顺序执行。

    每个步骤的输出可以被后续步骤通过模板变量引用，
    实现工具之间的数据流转。

    Usage::

        chain = ToolChain("my_chain", "示例工具链")
        chain.add_step("search", input_template="{input}", output_key="result")
        chain.add_step("calc", input_template="基于:{result}", output_key="final")
        result = chain.execute(registry, "初始输入")
    """

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        self.steps: List[Dict[str, Any]] = []

    def add_step(
        self,
        tool_name: str,
        input_template: str,
        output_key: str = None,
    ) -> None:
        """添加工具执行步骤。

        Args:
            tool_name: 已注册的工具名称
            input_template: 输入模板，支持 {变量名} 格式的变量替换
            output_key: 输出结果的键名，用于后续步骤引用
        """
        self.steps.append({
            "tool_name": tool_name,
            "input_template": input_template,
            "output_key": output_key or f"step_{len(self.steps)}_result",
        })

    def execute(
        self,
        registry: ToolRegistry,
        initial_input: str,
        context: Dict[str, Any] = None,
    ) -> str:
        """执行工具链。

        Args:
            registry: 工具注册表
            initial_input: 初始输入，可用 {input} 在模板中引用
            context: 额外的上下文变量

        Returns:
            最后一个步骤的执行结果
        """
        context = context or {}
        context["input"] = initial_input

        print(f"🔗 开始执行工具链: {self.name}")

        for i, step in enumerate(self.steps, 1):
            tool_name = step["tool_name"]
            input_template = step["input_template"]
            output_key = step["output_key"]

            # 替换模板中的变量
            try:
                tool_input = input_template.format(**context)
            except KeyError as e:
                return f"❌ 工具链执行失败: 模板变量 {e} 未找到"

            print(f"  步骤 {i}: 调用 {tool_name} ...")
            if len(tool_input) > 80:
                print(f"    输入(截断): {tool_input[:80]}...")
            else:
                print(f"    输入: {tool_input}")

            # 执行工具
            result = registry.execute_tool(tool_name, tool_input)
            context[output_key] = result

            print(f"  ✅ 步骤 {i} 完成，结果长度: {len(result)} 字符")

        # 返回最后一步的结果
        final_result = context[self.steps[-1]["output_key"]]
        print(f"🎉 工具链 '{self.name}' 执行完成")
        return final_result


class ToolChainManager:
    """工具链管理器 — 管理多个工具链的注册与执行。

    Usage::

        manager = ToolChainManager(registry)
        manager.register_chain(ToolChain("my_chain", "..."))
        result = manager.execute_chain("my_chain", "输入")
    """

    def __init__(self, registry: ToolRegistry):
        self.registry = registry
        self.chains: Dict[str, ToolChain] = {}

    def register_chain(self, chain: ToolChain) -> None:
        """注册工具链。"""
        self.chains[chain.name] = chain
        print(f"✅ 工具链 '{chain.name}' 已注册")

    def execute_chain(
        self,
        chain_name: str,
        input_data: str,
        context: Dict[str, Any] = None,
    ) -> str:
        """执行指定的工具链。

        Args:
            chain_name: 要执行的工具链名称
            input_data: 初始输入数据
            context: 额外的上下文变量
        """
        if chain_name not in self.chains:
            return f"❌ 工具链 '{chain_name}' 不存在"

        chain = self.chains[chain_name]
        return chain.execute(self.registry, input_data, context)

    def list_chains(self) -> List[str]:
        """列出所有已注册的工具链名称。"""
        return list(self.chains.keys())


# ============================================================================
# 使用示例
# ============================================================================

def create_research_chain() -> ToolChain:
    """创建一个研究工具链: 搜索 → 计算 → 总结。"""
    chain = ToolChain(
        name="research_and_calculate",
        description="搜索信息并进行相关计算",
    )

    chain.add_step(
        tool_name="search",
        input_template="{input}",
        output_key="search_result",
    )

    chain.add_step(
        tool_name="my_calculator",
        input_template="根据以下信息计算相关数值:{search_result}",
        output_key="calculation_result",
    )

    return chain
