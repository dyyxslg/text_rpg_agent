"""运行指标：token、成本、延迟与护栏命中统计。

====================================================================
为什么单独做一层
====================================================================
AI 应用的线上问题往往不是「报错」，而是「悄悄变贵 / 悄悄变慢」：

  - 某一版 prompt 让输入 token 翻倍，账单上去但没人发现；
  - 记忆检索变慢，首 token 延迟从 300ms 涨到 1.2s；
  - 注入攻击变多，但只体现在兜底台词变多，日志里看不出来。

本模块用线程安全的累加器记录这些量，/api/metrics 直接读出。
成本按「可配置单价」计算 —— 不同服务商、不同时期价格不同，
硬编码单价会在换模型时给出错误结论，所以单价放在 .env 里。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Dict


@dataclass
class MetricsSnapshot:
    requests: int = 0
    errors: int = 0
    guardrail_blocks: int = 0
    guardrail_sanitized: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    tool_calls: int = 0
    total_latency_ms: int = 0
    retrieval_ms: int = 0
    generation_ms: int = 0
    cost_cny: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        avg = self.total_latency_ms / self.requests if self.requests else 0.0
        return {
            "requests": self.requests,
            "errors": self.errors,
            "guardrail_blocks": self.guardrail_blocks,
            "guardrail_sanitized": self.guardrail_sanitized,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "tool_calls": self.tool_calls,
            "avg_latency_ms": round(avg, 1),
            "avg_retrieval_ms": round(self.retrieval_ms / self.requests, 1)
            if self.requests
            else 0.0,
            "avg_generation_ms": round(self.generation_ms / self.requests, 1)
            if self.requests
            else 0.0,
            "cost_cny": round(self.cost_cny, 6),
        }


class MetricsRegistry:
    def __init__(self):
        self._lock = threading.Lock()
        self._data = MetricsSnapshot()
        self.started_at = time.time()

    def record_turn(
        self,
        usage: Dict[str, int] | None = None,
        latency_ms: int = 0,
        retrieval_ms: int = 0,
        generation_ms: int = 0,
        error: str | None = None,
        guardrail_blocked: bool = False,
        guardrail_sanitized: bool = False,
        tool_calls: int = 0,
        input_price_per_m: float = 0.0,
        output_price_per_m: float = 0.0,
    ) -> None:
        usage = usage or {}
        prompt = int(usage.get("prompt_tokens", 0) or 0)
        completion = int(usage.get("completion_tokens", 0) or 0)
        cost = (
            prompt / 1_000_000 * input_price_per_m
            + completion / 1_000_000 * output_price_per_m
        )
        with self._lock:
            d = self._data
            d.requests += 1
            if error:
                d.errors += 1
            if guardrail_blocked:
                d.guardrail_blocks += 1
            if guardrail_sanitized:
                d.guardrail_sanitized += 1
            d.prompt_tokens += prompt
            d.completion_tokens += completion
            d.total_tokens += int(usage.get("total_tokens", prompt + completion) or 0)
            d.tool_calls += max(0, int(tool_calls))
            d.total_latency_ms += max(0, int(latency_ms))
            d.retrieval_ms += max(0, int(retrieval_ms))
            d.generation_ms += max(0, int(generation_ms))
            d.cost_cny += max(0.0, cost)

    def snapshot(self) -> Dict[str, float]:
        with self._lock:
            data = self._data
            return {
                **data.to_dict(),
                "uptime_seconds": round(time.time() - self.started_at, 1),
            }

    def reset(self) -> None:
        with self._lock:
            self._data = MetricsSnapshot()
            self.started_at = time.time()


# 全局单例
METRICS = MetricsRegistry()
