"""异步工具执行器 — 支持工具的并行异步执行。"""

import asyncio
import concurrent.futures
from typing import Dict, List

from tool import ToolRegistry


class AsyncToolExecutor:
    """异步工具执行器。

    基于 ThreadPoolExecutor 实现，适合 CPU 密集型或阻塞 I/O 的工具操作。
    对于纯网络 I/O 的工具，可考虑替换为 asyncio 原生方案。

    Usage::

        executor = AsyncToolExecutor(registry)
        results = await executor.execute_tools_parallel([
            {"tool_name": "search", "input_data": "Python"},
            {"tool_name": "search", "input_data": "ML"},
        ])
    """

    def __init__(self, registry: ToolRegistry, max_workers: int = 4):
        self.registry = registry
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)

    async def execute_tool_async(self, tool_name: str, input_data: str) -> str:
        """异步执行单个工具。

        Args:
            tool_name: 工具名称
            input_data: 输入数据字符串

        Returns:
            工具执行结果
        """
        loop = asyncio.get_event_loop()

        def _execute() -> str:
            return self.registry.execute_tool(tool_name, input_data)

        result = await loop.run_in_executor(self.executor, _execute)
        return result

    async def execute_tools_parallel(self, tasks: List[Dict[str, str]]) -> List[str]:
        """并行执行多个工具。

        Args:
            tasks: 任务列表，每个任务为 {"tool_name": str, "input_data": str}

        Returns:
            按输入顺序排列的结果列表
        """
        print(f"🚀 开始并行执行 {len(tasks)} 个工具任务")

        async_tasks = [
            self.execute_tool_async(t["tool_name"], t["input_data"])
            for t in tasks
        ]

        results = await asyncio.gather(*async_tasks)

        print("✅ 所有工具任务执行完成")
        return results

    def shutdown(self) -> None:
        """关闭线程池并等待所有任务完成。"""
        self.executor.shutdown(wait=True)

    def __del__(self):
        """清理资源。"""
        if hasattr(self, "executor"):
            self.executor.shutdown(wait=False)


# ============================================================================
# 使用示例
# ============================================================================

async def test_parallel_execution():
    """测试并行工具执行。"""
    registry = ToolRegistry()

    # 注册测试工具
    registry.register_function(
        "search",
        description="模拟搜索",
        func=lambda query: f"搜索结果: 关于 '{query}' 的模拟信息...",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string", "description": "搜索关键词"}},
        },
    )
    registry.register_function(
        "my_calculator",
        description="模拟计算器",
        func=lambda expr: f"计算结果: {expr} = 模拟答案",
        parameters={
            "type": "object",
            "properties": {"expr": {"type": "string", "description": "计算表达式"}},
        },
    )

    executor = AsyncToolExecutor(registry)

    tasks = [
        {"tool_name": "search", "input_data": "Python编程"},
        {"tool_name": "search", "input_data": "机器学习"},
        {"tool_name": "my_calculator", "input_data": "2 + 2"},
        {"tool_name": "my_calculator", "input_data": "sqrt(16)"},
    ]

    results = await executor.execute_tools_parallel(tasks)

    for i, result in enumerate(results):
        print(f"任务 {i+1} 结果: {result[:100]}..." if len(result) > 100 else f"任务 {i+1} 结果: {result}")


if __name__ == "__main__":
    import sys, io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    asyncio.run(test_parallel_execution())
