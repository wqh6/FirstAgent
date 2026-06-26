"""ReAct Agent —— 基于 OpenAI Function Calling 的智能体循环。"""

import json
from typing import Any, Dict, List, Optional

import Message
from HelloAgentsLLM import HelloAgentLlm
from Tool import ToolError, ToolRegistry

SYSTEM_PROMPT = """你是一个能调用外部工具的智能助手。

规则：
- 需要查询信息时，调用对应的工具函数。
- 工具失败时系统会返回错误提示和修正建议，请仔细阅读后调整。
- 信息充足后直接给出最终答案，不再调用工具。
- 用中文回答问题。"""


class FailureTracker:

    def __init__(self,max_fail : int = 3):
        self._count = 0
        self.max_fail = max_fail

    @property
    def count(self) -> int:
        return self._count


    def success(self):
        self._count = 0

    def fail(self):
        self._count += 1

    def tripped(self) -> bool:
        return self._count >= self.max_fail

    def guide(self, tool_name: str, error: ToolError, registry: ToolRegistry) -> str:
        """ 一个工具执行最大次数 """
        names = registry.names
        tool_params = registry.tool_params(tool_name)
        tips = {
            ToolError.TOOL_NOT_FOUND:
                f"工具 '{tool_name}' 不存在。可用工具: {', '.join(names)}",
            ToolError.INVALID_PARAMS:
                f"传给 '{tool_name}' 的参数不正确，请检查参数名和类型。参数名和类型为: {''.join(tool_params)}",
            ToolError.EXECUTION_ERR:
                f"工具 '{tool_name}' 执行出错，请修正参数后重试。"
        }
        return f"[X] 调用失败: {tool_name}\n {tips.get(error)}\n\n"


class ReActAgent:
    def __init__(self, llm: HelloAgentLlm, executor: ToolRegistry, max_step: int = 5):
        self.llm = llm
        self.executor = executor
        self.max_step = max_step

    def run(self, question: str) -> Optional[str]:
        tools_schema = self.executor.to_openai_tools()
        tracker = FailureTracker()
        msgs: List[Message] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]

        for step in range(1, self.max_step + 1):
            print(f"\n{'='*50}\n  Step {step} / {self.max_step}\n{'='*50}")

            result = self.llm.think(messages=msgs, tools=tools_schema)
            if not result:
                print("[X] LLM 未返回有效响应。")
                break

            content = result.get("content")
            tool_calls = result.get("tool_calls")

            if not tool_calls:
                if content:
                    print(f"== 最终答案: {content}")
                    return content
                tracker.fail()
                msgs.append({"role": "user", "content": tracker.guide("(空)", None, self.executor)})
                if tracker.tripped():
                    break
                continue

            msgs.append({"role": "assistant", "content": content, "tool_calls": tool_calls})

            for tc in tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments)
                    print(f"工具参数为：{args}\n\n")
                except (json.JSONDecodeError, TypeError):
                    args = {}

                verr = self.executor.validate(name, args)
                if verr:
                    tracker.fail()
                    msgs.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": tracker.guide(name, ToolError.INVALID_PARAMS, self.executor)})
                    print(f"  [X] {name} 参数错误: {verr}")
                    if tracker.tripped():
                        break
                    continue

                ok, msg, err = self._exec(name, args)
                if ok:
                    tracker.success()
                    msgs.append({"role": "tool", "tool_call_id": tc.id, "content": msg})
                    print(f"  [OK] {name}({json.dumps(args, ensure_ascii=False)})\n  > {msg}")
                else:
                    tracker.fail()
                    msgs.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": tracker.guide(name, err, self.executor)})
                    print(f"  [X] {name} 失败 -> {err.value}")
                    print("\n\n最后面报错了")
                    if tracker.tripped():
                        break
            else:
                continue  # tool_calls loop completed without break → next step
            break  # circuit break → exit
        print(f"\n[!] 已达最大步数 ({self.max_step})。" if step >= self.max_step else
              f"\n[!!] 熔断: 连续 {tracker.count} 次失败，流程终止。")
        return None

    def _exec(self, name: str, args: dict) -> tuple:
        func , is_tool = self.executor.get_func(name)
        print(f"工具对象为{func}")
        if not func:
            return False, f"工具 '{name}' 不存在。", ToolError.TOOL_NOT_FOUND
        try:
            if is_tool:##工具注入的
                return True, str(func(args)), None
            else: ##函数注入的
                return True, str(func(**args)), None
        except TypeError as e:
            return False, str(e), ToolError.INVALID_PARAMS
        except Exception as e:
            return False, str(e), ToolError.EXECUTION_ERR
