"""Agent 运行时：一个自研的 Function Calling 循环。

====================================================================
它负责什么
====================================================================
这是本项目从「调用一次大模型」升级为「Agent」的关键模块：

    用户消息
      │
      ├─ 组装 messages（system + 历史 + 本轮输入）
      ├─ 调用模型，模型可能返回 tool_calls
      ├─ 执行本地工具（记忆检索 / 查询时间）
      ├─ 把工具结果以 role=tool 回传，再次调用模型
      └─ 直到模型给出最终回答，或达到最大迭代次数

这就是标准的 ReAct / Function Calling Agent 循环。相比把工具「挂名」
却默认关闭，本实现对工具调用做了完整支持：多轮工具迭代、参数解析、
异常兜底、调用轨迹记录（tool_trace 会随接口返回，便于观测和答辩演示）。

====================================================================
为什么不直接用 LangChain / LangGraph
====================================================================
本项目要展示的是「理解 Agent 循环本身」：消息角色、tool_calls 协议、
工具结果回传、上下文裁剪、流式增量，全部在 300 行内可读。
依赖越少，面试时越能讲清楚每一层在做什么；也避免了框架版本升级
带来的行为漂移。对生产项目则应根据团队情况选型。

====================================================================
历史管理
====================================================================
只保存「用户 + 最终回答」的成对历史，不保存中间的 tool 消息：
  - 工具结果已经通过 system prompt 的记忆段和本轮回答体现；
  - 若把 tool 消息也存进历史，下一轮 messages 里会出现孤立的
    tool_call_id，部分 OpenAI 兼容服务会直接报 400；
  - 每轮保留最近 keep_history_turns 轮，控制 token 成本。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional

from src.llm.client import LLMResponse, StreamEvent, ToolCall
from src.tools.base import ToolRegistry
from src.utils.logger import log_error


# ===========================================================================
# 结果与事件
# ===========================================================================
@dataclass
class RunResult:
    """一次 Agent 运行的完整结果。"""

    reply: str = ""
    tool_trace: List[Dict[str, Any]] = field(default_factory=list)
    usage: Dict[str, int] = field(default_factory=dict)
    latency_ms: int = 0
    model: str = ""
    error: Optional[str] = None
    guard: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentEvent:
    """流式输出事件。type: token / tool_call / tool_result / done / error"""

    type: str
    data: Dict[str, Any] = field(default_factory=dict)


# ===========================================================================
# 运行时
# ===========================================================================
class AgentRuntime:
    """带工具调用能力的最小 Agent 循环。"""

    def __init__(
        self,
        llm: Any,
        system_prompt: str = "",
        tool_registry: Optional[ToolRegistry] = None,
        max_tool_iterations: int = 3,
        keep_history_turns: int = 6,
        guardrails: Any = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ):
        self.llm = llm
        self.system_prompt = system_prompt or ""
        self.tools = tool_registry
        self.max_tool_iterations = max(0, int(max_tool_iterations))
        self.keep_history_turns = max(1, int(keep_history_turns))
        self.guardrails = guardrails
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.history: List[Dict[str, str]] = []

    # ------------------------------------------------------------------
    # 配置
    # ------------------------------------------------------------------
    def set_system_prompt(self, prompt: str) -> None:
        self.system_prompt = prompt or ""

    @property
    def history_length(self) -> int:
        return len(self.history)

    def reset_history(self) -> None:
        self.history.clear()

    def _tool_schemas(self) -> Optional[List[Dict[str, Any]]]:
        if self.tools is None or len(self.tools) == 0:
            return None
        return self.tools.schemas()

    def _completion_kwargs(self) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens
        return kwargs

    # ------------------------------------------------------------------
    # 消息组装
    # ------------------------------------------------------------------
    def _messages(self, user_message: str, safety_note: str = "") -> List[Dict[str, Any]]:
        system = self.system_prompt
        if safety_note:
            system = f"{system}\n\n{safety_note}"
        messages: List[Dict[str, Any]] = [{"role": "system", "content": system}]
        messages.extend(self.history)
        messages.append({"role": "user", "content": user_message})
        return messages

    def _trim_history(self) -> None:
        """只保留最近 N 轮（user + assistant 成对）。"""
        max_messages = self.keep_history_turns * 2
        if len(self.history) > max_messages:
            self.history = self.history[-max_messages:]
            # 保证历史以 user 开头（assistant 孤立时会破坏部分服务端的拼接）
            while self.history and self.history[0].get("role") != "user":
                self.history.pop(0)

    # ------------------------------------------------------------------
    # 非流式
    # ------------------------------------------------------------------
    def run(self, message: str) -> RunResult:
        started = time.perf_counter()
        user_message, safety_note, blocked, guard_info = self._screen_input(message)
        if blocked:
            return RunResult(
                reply=self._deflection(),
                error="guardrail_blocked",
                guard=guard_info,
                latency_ms=int((time.perf_counter() - started) * 1000),
            )

        messages = self._messages(user_message, safety_note)
        schemas = self._tool_schemas()
        tool_trace: List[Dict[str, Any]] = []
        usage: Dict[str, int] = {}
        model = ""
        reply = ""
        error: Optional[str] = None

        try:
            for iteration in range(self.max_tool_iterations + 1):
                response: LLMResponse = self.llm.complete(
                    messages, tools=schemas, **self._completion_kwargs()
                )
                _merge_usage(usage, response.usage)
                model = response.model or model

                if response.has_tool_calls and iteration < self.max_tool_iterations:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": response.content or "",
                            "tool_calls": [tc.to_message_dict() for tc in response.tool_calls],
                        }
                    )
                    for call in response.tool_calls:
                        result, entry = self._execute_tool(call)
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": call.id,
                                "content": result,
                            }
                        )
                        tool_trace.append(entry)
                    continue

                reply = response.content or ""
                if response.has_tool_calls:
                    # 达到迭代上限仍在调工具：不再执行，直接给兜底
                    error = "tool_iteration_limit"
                break
        except Exception as exc:  # noqa: BLE001 由上层决定兜底台词
            log_error(f"[AgentRuntime] 模型调用失败：{exc}", exc)
            error = "llm_error"
            reply = ""

        if not reply.strip() and error is None:
            error = "empty_response"

        reply, output_error = self._screen_output(reply)
        if output_error:
            error = output_error

        if not error:
            self.history.append({"role": "user", "content": user_message})
            self.history.append({"role": "assistant", "content": reply})
            self._trim_history()

        return RunResult(
            reply=reply,
            tool_trace=tool_trace,
            usage=usage,
            latency_ms=int((time.perf_counter() - started) * 1000),
            model=model,
            error=error,
            guard=guard_info,
        )

    # ------------------------------------------------------------------
    # 流式
    # ------------------------------------------------------------------
    def stream(self, message: str) -> Iterator[AgentEvent]:
        """流式运行，逐 token 产出 AgentEvent。

        事件顺序：token* → (tool_call / tool_result)* → done
        工具调用发生在某一轮末尾；若发生，该轮已产出的文本通常是空的，
        执行完工具后继续下一轮生成并继续推送 token。
        """
        started = time.perf_counter()
        user_message, safety_note, blocked, guard_info = self._screen_input(message)
        if blocked:
            yield AgentEvent("token", {"text": self._deflection()})
            yield AgentEvent(
                "done",
                {
                    "reply": self._deflection(),
                    "error": "guardrail_blocked",
                    "usage": {},
                    "tool_trace": [],
                    "guard": guard_info,
                    "latency_ms": int((time.perf_counter() - started) * 1000),
                },
            )
            return

        messages = self._messages(user_message, safety_note)
        schemas = self._tool_schemas()
        tool_trace: List[Dict[str, Any]] = []
        usage: Dict[str, int] = {}
        reply = ""
        error: Optional[str] = None

        try:
            for iteration in range(self.max_tool_iterations + 1):
                content_parts: List[str] = []
                done_event: Optional[StreamEvent] = None

                for event in self.llm.stream(
                    messages, tools=schemas, **self._completion_kwargs()
                ):
                    if event.type == "delta" and event.content:
                        content_parts.append(event.content)
                        yield AgentEvent("token", {"text": event.content})
                    elif event.type == "done":
                        done_event = event

                if done_event is not None:
                    _merge_usage(usage, done_event.usage)

                tool_calls: List[ToolCall] = (
                    done_event.tool_calls if done_event is not None else []
                )
                if tool_calls and iteration < self.max_tool_iterations:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": "".join(content_parts),
                            "tool_calls": [tc.to_message_dict() for tc in tool_calls],
                        }
                    )
                    for call in tool_calls:
                        result, entry = self._execute_tool(call)
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": call.id,
                                "content": result,
                            }
                        )
                        tool_trace.append(entry)
                        yield AgentEvent("tool_call", entry)
                    continue

                reply = "".join(content_parts).strip()
                if tool_calls:
                    error = "tool_iteration_limit"
                break
        except Exception as exc:  # noqa: BLE001
            log_error(f"[AgentRuntime] 流式生成失败：{exc}", exc)
            error = "llm_error"

        if not reply.strip() and error is None:
            error = "empty_response"

        reply, output_error = self._screen_output(reply)
        if output_error:
            error = output_error

        if not error:
            self.history.append({"role": "user", "content": user_message})
            self.history.append({"role": "assistant", "content": reply})
            self._trim_history()

        yield AgentEvent(
            "done",
            {
                "reply": reply,
                "error": error,
                "usage": usage,
                "tool_trace": tool_trace,
                "guard": guard_info,
                "latency_ms": int((time.perf_counter() - started) * 1000),
            },
        )

    # ------------------------------------------------------------------
    # 内部：工具执行 / 护栏
    # ------------------------------------------------------------------
    def _execute_tool(self, call: ToolCall) -> tuple[str, Dict[str, Any]]:
        """执行一次工具调用，返回 (给模型看的文本, 轨迹条目)。"""
        if self.tools is None:
            return "（没有可用的工具）", {
                "name": call.name,
                "arguments": call.arguments,
                "status": "error",
                "error": "no_tool_registry",
            }

        response = self.tools.execute(call.name, call.arguments)
        entry = {
            "name": call.name,
            "arguments": call.arguments,
            "status": response.status.value,
            "text": response.text,
            "error": response.message or response.code,
        }
        return response.text, entry

    def _screen_input(self, message: str) -> tuple[str, str, bool, Dict[str, Any]]:
        if self.guardrails is None:
            return message, "", False, {}
        result = self.guardrails.screen_input(message)
        info = result.to_dict()
        if result.blocked:
            return message, "", True, info
        return result.text, result.system_note, False, info

    def _screen_output(self, reply: str) -> tuple[str, Optional[str]]:
        if self.guardrails is None or not reply:
            return reply, None
        return self.guardrails.screen_output(reply)

    def _deflection(self) -> str:
        if self.guardrails is not None:
            return self.guardrails.deflection()
        return "（摇了摇头）这话我没法接，换个说法吧。"


# ===========================================================================
# 辅助
# ===========================================================================
def _merge_usage(total: Dict[str, int], part: Dict[str, int]) -> None:
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        if part.get(key):
            total[key] = total.get(key, 0) + int(part[key])
