"""NPC 对话 Agent：把「人设 + 记忆 + 工具 + 大模型」串成一轮完整对话。

====================================================================
一轮对话的完整流程
====================================================================
    玩家消息
        │
        ├─(1) 轮次 +1（落库，重启不丢）
        ├─(2) 混合检索记忆 ── MemoryManager.retrieve_memories()
        │        └─ TF-IDF / BM25 / Dense / Hybrid 可配
        ├─(3) 取玩家画像
        ├─(4) 重建 system prompt（人设 + 画像 + 召回记忆）
        ├─(5) AgentRuntime 运行 ── Function Calling 循环
        │        ├─ 模型可能调用 recall_memory / check_time
        │        ├─ 本地执行工具，把结果回传模型
        │        └─ 直到给出最终回答或达到迭代上限
        ├─(6) 输出护栏检查（防提示词泄漏）
        ├─(7) 写回记忆（玩家这句 + NPC 这句）
        └─(8) 达到轮次阈值则做记忆固化
    NPC 回复

====================================================================
相比原版的三个变化
====================================================================
1. **自研 AgentRuntime 替代框架 SimpleAgent**
   工具调用、消息历史、流式输出都由本项目实现，换模型厂商只需改 .env。
2. **工具调用不再是「挂着不用的装饰」**
   tool_trace 会随结果返回，前端/日志能看到模型调了什么工具、拿到什么。
3. **可观测性**
   usage（prompt/completion tokens）、成本、检索耗时、护栏命中都会记录。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional

from src.agents.agent_runtime import AgentEvent, AgentRuntime, RunResult
from src.agents.memory_manager import MemoryItem, MemoryManager
from src.agents.prompt_builder import build_system_prompt, fallback_reply
from src.agents.summarizer import MemorySummarizer
from src.security.guardrails import Guardrails
from src.utils.character_store import Character
from src.utils.config import settings
from src.utils.logger import (
    log_dialogue_end,
    log_dialogue_start,
    log_error,
    log_generating_response,
    log_info,
    log_memory_retrieval,
    log_memory_saved,
    log_npc_response,
    log_profile,
)
from src.utils.metrics import METRICS


# ===========================================================================
# 单轮对话结果
# ===========================================================================
@dataclass
class ChatResult:
    """一轮对话的完整结果（含可观测字段）。"""

    reply: str
    npc_id: str
    npc_name: str
    player_id: str
    turn: int = 0

    memories_used: List[MemoryItem] = field(default_factory=list)
    profile: Dict[str, str] = field(default_factory=dict)

    retrieval_ms: int = 0
    generation_ms: int = 0
    total_ms: int = 0

    working_count: int = 0
    episodic_count: int = 0

    # ---- 可观测性 ----
    usage: Dict[str, int] = field(default_factory=dict)
    cost_cny: float = 0.0
    tool_trace: List[Dict[str, Any]] = field(default_factory=list)
    guard: Dict[str, Any] = field(default_factory=dict)
    retrieval_mode: str = "tfidf"
    model: str = ""

    mock: bool = False
    error: Optional[str] = None

    def to_response_dict(self) -> Dict[str, Any]:
        return {
            "reply": self.reply,
            "npc_id": self.npc_id,
            "npc_name": self.npc_name,
            "player_id": self.player_id,
            "turn": self.turn,
            "memories_used": [m.to_dict() for m in self.memories_used],
            "profile": self.profile,
            "working_count": self.working_count,
            "episodic_count": self.episodic_count,
            "latency_ms": {
                "retrieval": self.retrieval_ms,
                "generation": self.generation_ms,
                "total": self.total_ms,
            },
            "usage": self.usage,
            "cost_cny": round(self.cost_cny, 6),
            "tool_trace": self.tool_trace,
            "guard": self.guard,
            "retrieval_mode": self.retrieval_mode,
            "model": self.model,
            "mock": self.mock,
            "error": self.error,
        }


# ===========================================================================
# NPC Agent
# ===========================================================================
class NPCAgent:
    """一个「NPC × 玩家」会话的对话 Agent。

    每个实例持有独立的对话历史与记忆作用域，不能跨玩家共享：
    AgentRuntime.history 是可变的，共享会让 A 的对话出现在 B 的上下文里。
    会话池（agent_pool.py）为每个 (npc_id, player_id) 建一个实例。
    """

    def __init__(
        self,
        character: Character,
        llm: Any,
        memory: MemoryManager,
        framework_config: Any = None,          # 兼容旧调用，已不使用
        tool_registry: Any = None,
        enable_tool_calling: Optional[bool] = None,
        consolidate_every_n_turns: Optional[int] = None,
        keep_history_turns: int = 6,
        retrieval_limit: Optional[int] = None,
        enable_consolidation: bool = True,
        guardrails_enabled: Optional[bool] = None,
    ):
        self.character = character
        self.llm = llm
        self.memory = memory
        self.enable_tool_calling = (
            settings.ENABLE_TOOL_CALLING
            if enable_tool_calling is None
            else bool(enable_tool_calling)
        )
        self.keep_history_turns = max(1, keep_history_turns)
        self.retrieval_limit = retrieval_limit or settings.RETRIEVAL_LIMIT
        self.enable_consolidation = enable_consolidation
        self.consolidate_every_n_turns = (
            consolidate_every_n_turns or settings.CONSOLIDATE_EVERY_N_TURNS
        )

        self.memory.set_consolidate_interval(self.consolidate_every_n_turns)
        self.memory.summarizer = MemorySummarizer(
            llm=llm, character=character, player_id=memory.player_id
        )

        self.guardrails = (
            Guardrails(character)
            if (settings.GUARDRAILS_ENABLED if guardrails_enabled is None else guardrails_enabled)
            else None
        )

        self.runtime = AgentRuntime(
            llm=llm,
            system_prompt=build_system_prompt(character),
            tool_registry=tool_registry if self.enable_tool_calling else None,
            max_tool_iterations=settings.LLM_MAX_TOOL_ITERATIONS,
            keep_history_turns=self.keep_history_turns,
            guardrails=self.guardrails,
            temperature=settings.LLM_TEMPERATURE,
            max_tokens=settings.LLM_MAX_TOKENS,
        )
        # 兼容旧代码 / Notebook 里对 agent.agent 的访问
        self.agent = self.runtime

        self.turn_count = 0
        self._last_consolidate_result: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 主流程：非流式
    # ------------------------------------------------------------------
    def chat(self, message: str, player_id: Optional[str] = None) -> ChatResult:
        message = (message or "").strip()
        started = time.perf_counter()

        log_dialogue_start(
            self.character.npc_id, self.character.name, self.memory.player_id, message
        )

        turn, memories, profile, retrieval_ms = self._prepare_turn(message)

        log_generating_response()
        result: RunResult = self.runtime.run(message)
        reply = result.reply

        # 模型失败时用人设化兜底台词，绝不让玩家看到异常
        if not reply.strip():
            reply = fallback_reply(self.character)
            result.error = result.error or "empty_response"

        reply = self._finalize(
            message=message,
            reply=reply,
            result=result,
            turn=turn,
            memories=memories,
            profile=profile,
        )

        stats = self.memory.get_memory_stats()
        total_ms = int((time.perf_counter() - started) * 1000)
        cost = _cost(result.usage)
        _record_metrics(result, retrieval_ms, total_ms, cost)

        log_npc_response(
            self.character.name,
            reply,
            latency_ms=result.latency_ms,
            mock=_is_mock(self.llm),
        )
        log_memory_saved(
            self.character.npc_id, stats["working_count"], stats["episodic_count"]
        )
        log_dialogue_end()

        return ChatResult(
            reply=reply,
            npc_id=self.character.npc_id,
            npc_name=self.character.name,
            player_id=self.memory.player_id,
            turn=turn,
            memories_used=memories,
            profile=profile,
            retrieval_ms=retrieval_ms,
            generation_ms=result.latency_ms,
            total_ms=total_ms,
            working_count=stats["working_count"],
            episodic_count=stats["episodic_count"],
            usage=result.usage,
            cost_cny=cost,
            tool_trace=result.tool_trace,
            guard=result.guard,
            retrieval_mode=self.memory.effective_retrieval_mode,
            model=result.model,
            mock=_is_mock(self.llm),
            error=result.error,
        )

    # ------------------------------------------------------------------
    # 主流程：流式（SSE）
    # ------------------------------------------------------------------
    def stream_chat(self, message: str) -> Iterator[AgentEvent]:
        """流式对话。事件：meta → token* → tool_call* → done。"""
        message = (message or "").strip()
        started = time.perf_counter()

        log_dialogue_start(
            self.character.npc_id, self.character.name, self.memory.player_id, message
        )

        turn, memories, profile, retrieval_ms = self._prepare_turn(message)
        yield AgentEvent(
            "meta",
            {
                "npc_id": self.character.npc_id,
                "npc_name": self.character.name,
                "player_id": self.memory.player_id,
                "turn": turn,
                "memory_count": len(memories),
                "retrieval_mode": self.memory.effective_retrieval_mode,
            },
        )

        done_data: Dict[str, Any] = {}
        for event in self.runtime.stream(message):
            if event.type == "done":
                done_data = event.data
                break
            yield event

        reply = str(done_data.get("reply", "") or "")
        error = done_data.get("error")
        if not reply.strip():
            reply = fallback_reply(self.character)
            error = error or "empty_response"
            yield AgentEvent("token", {"text": reply})

        result = RunResult(
            reply=reply,
            tool_trace=done_data.get("tool_trace", []),
            usage=done_data.get("usage", {}),
            latency_ms=int(done_data.get("latency_ms", 0)),
            error=error,
            guard=done_data.get("guard", {}),
        )
        reply = self._finalize(
            message=message,
            reply=reply,
            result=result,
            turn=turn,
            memories=memories,
            profile=profile,
        )

        stats = self.memory.get_memory_stats()
        total_ms = int((time.perf_counter() - started) * 1000)
        cost = _cost(result.usage)
        _record_metrics(result, retrieval_ms, total_ms, cost)

        yield AgentEvent(
            "done",
            {
                "reply": reply,
                "turn": turn,
                "working_count": stats["working_count"],
                "episodic_count": stats["episodic_count"],
                "retrieval_ms": retrieval_ms,
                "generation_ms": result.latency_ms,
                "total_ms": total_ms,
                "usage": result.usage,
                "cost_cny": round(cost, 6),
                "tool_trace": result.tool_trace,
                "guard": result.guard,
                "retrieval_mode": self.memory.effective_retrieval_mode,
                "mock": _is_mock(self.llm),
                "error": result.error,
            },
        )

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------
    def _prepare_turn(self, message: str):
        """轮次 + 检索 + 画像 + 重建 system prompt。"""
        turn = self.memory.begin_turn()

        t_retrieval = time.perf_counter()
        memories = self.memory.retrieve_memories(message, limit=self.retrieval_limit)
        retrieval_ms = int((time.perf_counter() - t_retrieval) * 1000)
        log_memory_retrieval(self.character.npc_id, memories)

        profile = self.memory.get_profile()
        log_profile(self.memory.player_id, profile)

        self.runtime.set_system_prompt(
            build_system_prompt(
                character=self.character,
                memory_text=self.memory.format_context(memories),
                profile_text=self.memory.format_profile(),
                turn=turn,
            )
        )
        return turn, memories, profile, retrieval_ms

    def _finalize(
        self,
        message: str,
        reply: str,
        result: RunResult,
        turn: int,
        memories: List[MemoryItem],
        profile: Dict[str, str],
    ) -> str:
        """写记忆 + 判断固化。护栏拦截的输入不落记忆。"""
        blocked = result.error == "guardrail_blocked"
        if not blocked:
            self.memory.add_exchange(message, reply, turn=turn)
            self.memory.run_maintenance()

            if self.enable_consolidation and self.memory.should_consolidate(
                self.consolidate_every_n_turns
            ):
                self._last_consolidate_result = self.memory.consolidate()

        if result.error and result.error != "guardrail_blocked":
            log_error(
                f"[{self.character.npc_id}] 本轮出现可恢复错误：{result.error}"
            )
        elif result.error == "guardrail_blocked":
            log_info(f"[{self.character.npc_id}] 护栏拦截了一次可疑输入")
        return reply

    # ------------------------------------------------------------------
    # 辅助
    # ------------------------------------------------------------------
    def reset(self) -> int:
        """清空这个会话的历史与记忆，返回删掉的记忆条数。"""
        self.runtime.reset_history()
        removed = self.memory.reset_scope()
        self.turn_count = 0
        log_info(
            f"[重置] 已清空 {self.character.name} <- {self.memory.player_id}："
            f"{removed} 条记忆 + 对话历史"
        )
        return removed

    def warmup(self) -> bool:
        """预热：发一次极短的请求，提前暴露 Key / 网络 / 模型名配置错误。"""
        try:
            response = self.llm.invoke(
                [{"role": "user", "content": "ping"}], max_tokens=2
            )
            return bool(getattr(response, "content", "") is not None)
        except Exception as exc:  # noqa: BLE001
            log_error(f"[预热] 大模型连通性检查失败：{exc}")
            return False

    def last_consolidate_result(self) -> Dict[str, Any]:
        return self._last_consolidate_result

    @property
    def history_length(self) -> int:
        return self.runtime.history_length

    def __repr__(self) -> str:
        return (
            f"NPCAgent(npc={self.character.npc_id}, "
            f"player={self.memory.player_id}, turns={self.turn_count})"
        )


# ===========================================================================
# 辅助函数
# ===========================================================================
def _is_mock(llm: Any) -> bool:
    return bool(getattr(llm, "model", "") == "mock-llm")


def _cost(usage: Dict[str, int]) -> float:
    prompt = int(usage.get("prompt_tokens", 0) or 0)
    completion = int(usage.get("completion_tokens", 0) or 0)
    return (
        prompt / 1_000_000 * settings.LLM_INPUT_PRICE_PER_M
        + completion / 1_000_000 * settings.LLM_OUTPUT_PRICE_PER_M
    )


def _record_metrics(
    result: RunResult,
    retrieval_ms: int,
    total_ms: int,
    cost: float,
) -> None:
    guard = result.guard or {}
    METRICS.record_turn(
        usage=result.usage,
        latency_ms=total_ms,
        retrieval_ms=retrieval_ms,
        generation_ms=result.latency_ms,
        error=result.error,
        guardrail_blocked=bool(guard.get("blocked")),
        guardrail_sanitized=bool(guard.get("sanitized")),
        tool_calls=len(result.tool_trace),
        input_price_per_m=settings.LLM_INPUT_PRICE_PER_M,
        output_price_per_m=settings.LLM_OUTPUT_PRICE_PER_M,
    )
