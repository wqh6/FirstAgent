"""入口：天气查询演示 —— 展示两种工具注册方式。"""

import os
import sys

import requests
from dotenv import load_dotenv

from HelloAgentsLLM import HelloAgentLlm
from Tool import Tool, ToolParameter, ToolRegistry
from ReactAgent import ReActAgent

load_dotenv()

# Windows 终端 GBK → UTF-8
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass


# ============================================================================
# 方式一：普通函数（register_function，向后兼容旧接口）
# ============================================================================

def get_weather(city: str) -> str:
    """通过 wttr.in API 查询天气。"""
    try:
        r = requests.get(f"https://wttr.in/{city}?format=j1")
        r.raise_for_status()
        d = r.json()["current_condition"][0]
        return f"{city}当前天气:{d['weatherDesc'][0]['value']}，气温{d['temp_C']}摄氏度"
    except requests.exceptions.RequestException as e:
        return f"错误:网络请求失败 - {e}"
    except (KeyError, IndexError) as e:
        return f"错误:解析数据失败，城市名可能无效 - {e}"


# ============================================================================
# 方式二：Tool 子类（推荐，类型安全 + 自文档化）
# ============================================================================

class WeatherTool(Tool):
    """天气查询工具 —— 继承 Tool 抽象基类。

    通过 ToolParameter 精确定义参数，支持自动 schema 生成和类型校验。
    """

    def __init__(self):
        super().__init__(
            name="get_weather",
            description="查询指定城市的实时天气",
        )

    def get_parameters(self):
        return [
            ToolParameter(
                name="city",
                type="string",
                description="城市名称，例如：南昌、北京、上海",
                required=True,
            ),
        ]

    def run(self, parameters ):
        city = parameters["city"]
        return get_weather(city)  # 复用已有函数逻辑


class EchoTool(Tool):
    """回显工具 —— 另一个简单示例。"""

    def __init__(self):
        super().__init__(
            name="echo",
            description="回显输入内容，用于测试",
        )

    def get_parameters(self):
        return [
            ToolParameter(
                name="text",
                type="string",
                description="要回显的文本",
                required=True,
            ),
        ]

    def run(self, parameters):
        return f"[Echo] {parameters['text']}"


# ============================================================================
# 入口
# ============================================================================

if __name__ == "__main__":
    llm = HelloAgentLlm()

    # 创建注册表
    registry = ToolRegistry()

    # ---- 注册方式一：Tool 子类对象（推荐） ----
    registry.register_tool(WeatherTool())

    # ---- 注册方式二：普通函数（简便，向后兼容） ----
    # registry.register_function(
    #     "get_weather",
    #     description="查询指定城市的实时天气",
    #     func=get_weather,
    #     parameters={
    #         "type": "object",
    #         "properties": {
    #             "city": {"type": "string", "description": "城市名称，例如：南昌、北京、上海"}
    #         },
    #         "required": ["city"],
    #     },
    # )

    # 查看所有已注册工具
    print("=" * 50)
    print("已注册工具:")
    print(registry.get_tools_description())
    print("=" * 50)

    # 创建 Agent 并运行
    agent = ReActAgent(llm=llm, executor=registry)
    agent.run("广州天气")
