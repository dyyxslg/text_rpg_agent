"""LLM 客户端：把 OpenAI 兼容接口封装成项目内部统一的调用协议。

====================================================================
为什么要自己包一层
====================================================================
项目需要的不只是「发一句话、收一句话」：

  1. **Function Calling** —— 要拿到模型返回的 tool_calls，执行本地工具，
     再把结果回传，形成 Agent 循环；
  2. **流式输出** —— SSE 逐 token 推给前端，而不是等整段生成完；
  3. **用量统计** —— prompt_tokens / completion_tokens / 成本，用于可观测性；
  4. **可替换** —— DeepSeek / 通义千问 / OpenAI / 本地 Ollama 都走
     同一套 OpenAI 兼容协议，换服务商只改 .env 三个变量。

如果直接在业务代码里写 `openai.OpenAI(...)`，上面四件事会散落在
npc_agent、summarizer、api 等各处；包一层后，业务只依赖本模块的
``complete / stream / invoke`` 三个方法。

====================================================================
关于 invoke() 的兼容
====================================================================
记忆摘要器（summarizer.py）原来调用 `llm.invoke(messages, **kwargs)`。
为了不重写它，本客户端保留 invoke() 作为 complete() 的别名，
返回对象同样带 `.content` 字段。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, List, Optional

from src.utils.logger import log_warning


# ===========================================================================
# 数据结构
# ===========================================================================
@dataclass
class ToolCall:
    """模型发起的一次工具调用。"""

    id: str
    name: str
    arguments: Dict[str, Any]
    raw_arguments: str = ""

    def to_message_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.raw_arguments
                or json.dumps(self.arguments, ensure_ascii=False),
            },
        }

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "name": self.name, "arguments": self.arguments}


@dataclass
class LLMResponse:
    """一次非流式补全的结果。"""

    content: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    usage: Dict[str, int] = field(default_factory=dict)
    model: str = ""
    latency_ms: int = 0
    finish_reason: str = "stop"

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


@dataclass
class StreamEvent:
    """流式输出的一个事件。

    type:
        - "delta"      —— 一段正文增量（content 字段）
        - "done"       —— 本轮结束（usage / tool_calls / finish_reason）
    """

    type: str
    content: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    usage: Dict[str, int] = field(default_factory=dict)
    finish_reason: str = ""


# ===========================================================================
# 真实客户端
# ===========================================================================
class OpenAICompatibleClient:
    """OpenAI 兼容协议的同步客户端（DeepSeek / OpenAI / DashScope / Ollama 通用）。"""

    def __init__(
        self,
        model: str,
        api_key: str = "",
        base_url: str = "https://api.deepseek.com/v1",
        temperature: float = 0.85,
        max_tokens: int = 512,
        timeout: int = 60,
        **kwargs: Any,
    ):
        # 延迟导入，保证模拟模式下即使没装 openai 也能跑记忆单元测试
        from openai import OpenAI

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url.rstrip("/") if base_url else None,
            timeout=timeout,
        )

    # ------------------------------------------------------------------
    # 非流式
    # ------------------------------------------------------------------
    def complete(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        **overrides: Any,
    ) -> LLMResponse:
        params: Dict[str, Any] = {
            "model": overrides.pop("model", self.model),
            "messages": messages,
            "temperature": overrides.pop("temperature", self.temperature),
            "max_tokens": overrides.pop("max_tokens", self.max_tokens),
        }
        if tools:
            params["tools"] = tools
            params["tool_choice"] = tool_choice or "auto"
        params.update({k: v for k, v in overrides.items() if v is not None})

        started = time.perf_counter()
        response = self._client.chat.completions.create(**params)
        latency_ms = int((time.perf_counter() - started) * 1000)

        choice = response.choices[0]
        content = (choice.message.content or "").strip()
        tool_calls: List[ToolCall] = []
        for tc in getattr(choice.message, "tool_calls", None) or []:
            raw = tc.function.arguments or ""
            tool_calls.append(
                ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=_safe_json_dict(raw),
                    raw_arguments=raw,
                )
            )

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            usage=_usage_dict(getattr(response, "usage", None)),
            model=getattr(response, "model", self.model),
            latency_ms=latency_ms,
            finish_reason=getattr(choice, "finish_reason", "") or "",
        )

    def invoke(self, messages: List[Dict[str, Any]], **kwargs: Any) -> LLMResponse:
        """兼容旧接口（记忆摘要器使用）。"""
        return self.complete(messages, **kwargs)

    # ------------------------------------------------------------------
    # 流式
    # ------------------------------------------------------------------
    def stream(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        **overrides: Any,
    ) -> Iterator[StreamEvent]:
        """流式补全，逐段 yield StreamEvent。

        工具调用的增量会按 index 累积（OpenAI 协议里函数名和参数都是
        分片到达的），全部收齐后再一次性放在 done 事件里返回。
        """
        params: Dict[str, Any] = {
            "model": overrides.pop("model", self.model),
            "messages": messages,
            "temperature": overrides.pop("temperature", self.temperature),
            "max_tokens": overrides.pop("max_tokens", self.max_tokens),
            "stream": True,
        }
        if tools:
            params["tools"] = tools
            params["tool_choice"] = tool_choice or "auto"
        params.update({k: v for k, v in overrides.items() if v is not None})

        # include_usage 是 OpenAI 的扩展参数，并非所有兼容服务都支持；
        # 不支持时退回普通流式，usage 缺失不影响功能。
        try:
            stream = self._client.chat.completions.create(
                **params, stream_options={"include_usage": True}
            )
        except Exception:
            stream = self._client.chat.completions.create(**params)

        usage: Dict[str, int] = {}
        finish_reason = ""
        tool_acc: Dict[int, Dict[str, str]] = {}

        for chunk in stream:
            chunk_usage = getattr(chunk, "usage", None)
            if chunk_usage:
                usage = _usage_dict(chunk_usage)

            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            choice = choices[0]
            if getattr(choice, "finish_reason", None):
                finish_reason = choice.finish_reason

            delta = getattr(choice, "delta", None)
            if delta is None:
                continue

            content = getattr(delta, "content", None)
            if content:
                yield StreamEvent(type="delta", content=content)

            for tc in getattr(delta, "tool_calls", None) or []:
                idx = int(getattr(tc, "index", 0) or 0)
                entry = tool_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                if getattr(tc, "id", None):
                    entry["id"] = tc.id
                fn = getattr(tc, "function", None)
                if fn is not None:
                    if getattr(fn, "name", None):
                        entry["name"] += fn.name
                    if getattr(fn, "arguments", None):
                        entry["arguments"] += fn.arguments

        tool_calls = [
            ToolCall(
                id=entry["id"] or f"call_{idx}",
                name=entry["name"],
                arguments=_safe_json_dict(entry["arguments"]),
                raw_arguments=entry["arguments"],
            )
            for idx, entry in sorted(tool_acc.items())
            if entry["name"]
        ]

        yield StreamEvent(
            type="done",
            tool_calls=tool_calls,
            usage=usage,
            finish_reason=finish_reason,
        )


# ===========================================================================
# 内部辅助
# ===========================================================================
def _safe_json_dict(raw: str) -> Dict[str, Any]:
    """把模型返回的 arguments 字符串解析成 dict，失败返回空 dict。

    模型偶尔会给出不完整 JSON（流式截断、或多包了一层字符串），
    这里不能抛异常 —— 否则一次工具调用参数写错就会让整轮对话 500。
    """
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except (json.JSONDecodeError, TypeError, ValueError):
        log_warning(f"[LLM] 工具参数不是合法 JSON，已忽略：{raw[:100]}")
        return {}


def _usage_dict(usage: Any) -> Dict[str, int]:
    """把 SDK 的 usage 对象转成普通 dict。"""
    if usage is None:
        return {}
    if isinstance(usage, dict):
        return {k: int(v) for k, v in usage.items() if isinstance(v, (int, float))}
    result: Dict[str, int] = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = getattr(usage, key, None)
        if value is not None:
            result[key] = int(value)
    return result
