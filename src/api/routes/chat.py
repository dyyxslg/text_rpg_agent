"""对话路由（本系统的核心接口）。

====================================================================
两个端点
====================================================================
- ``POST /api/chat``        —— 一次性返回完整结果（同步、易调试、适合脚本）
- ``POST /api/chat/stream`` —— SSE 流式返回（逐 token 推给前端）

流式端点的事件协议：

    event: meta        data: {npc_name, turn, retrieval_mode, ...}
    event: token       data: {"text": "…一小段文字…"}
    event: tool_call   data: {name, arguments, status, text}
    event: done        data: {reply, usage, tool_trace, latency_ms, ...}
    event: error       data: {"message": "..."}

前端用 EventSource 或 fetch + ReadableStream 消费。

====================================================================
为什么要 await asyncio.to_thread(...)
====================================================================
FastAPI 是异步框架：一个事件循环线程负责处理所有请求。
而 Agent 调用（同步 OpenAI SDK + 本地工具执行）是阻塞的，一次要等几秒。
如果直接在 async def 端点里调用它，这几秒里事件循环被完全占住：
其他玩家的请求全部排队，/health 也不响应。

同步端点用 ``asyncio.to_thread`` 丢到线程池；
流式端点用同步生成器，Starlette 的 StreamingResponse 会在
线程池里迭代它，同样不会阻塞事件循环。
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, Iterator

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from src.agents.npc_agent import ChatResult
from src.api import deps
from src.api.schemas import (
    ChatRequest,
    ChatResponse,
    GuardModel,
    LatencyModel,
    MemoryItemModel,
    ToolTraceModel,
    UsageModel,
)
from src.utils.character_store import CharacterNotFound
from src.utils.logger import log_api, log_error

router = APIRouter(tags=["对话"])


# ===========================================================================
# 非流式
# ===========================================================================
@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="与 NPC 对话",
    description=(
        "传入玩家 ID、NPC 编号和玩家说的话，返回 NPC 的回复。\n\n"
        "服务端会自动完成：混合检索记忆 → 组装人设提示词 → "
        "Function Calling Agent 循环（可调用记忆/时间工具）→ 写回记忆。\n\n"
        "响应里同时返回 token 用量、工具调用轨迹、护栏命中与检索模式，便于观测。"
    ),
)
async def chat(request: ChatRequest) -> ChatResponse:
    log_api("POST /api/chat", request.model_dump())

    pool = deps.get_pool()

    try:
        result = await asyncio.to_thread(
            pool.chat, request.npc_id, request.player_id, request.message
        )
    except CharacterNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        log_error(f"[API] /chat 处理失败：{exc}", exc)
        raise HTTPException(status_code=500, detail="对话处理失败，请查看服务端日志") from exc

    return _to_response(result)


# ===========================================================================
# 流式（SSE）
# ===========================================================================
@router.post(
    "/chat/stream",
    summary="与 NPC 流式对话（SSE）",
    description=(
        "与 `/api/chat` 相同的输入，返回 text/event-stream。\n\n"
        "事件类型：meta / token / tool_call / done / error。\n"
        "适合网页前端逐字显示，降低首 token 等待感。"
    ),
    response_class=StreamingResponse,
)
async def chat_stream(request: ChatRequest):
    log_api("POST /api/chat/stream", request.model_dump())

    # 先校验 NPC 是否存在，让明显的 404 走普通 HTTP 响应，而不是流里的 error 事件
    try:
        deps.get_chars().get(request.npc_id)
    except CharacterNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception:
        pass

    pool = deps.get_pool()

    def event_stream() -> Iterator[str]:
        try:
            for event in pool.chat_stream(
                request.npc_id, request.player_id, request.message
            ):
                yield _sse(event.type, event.data)
        except Exception as exc:  # noqa: BLE001 流已开始，只能以事件形式报错
            log_error(f"[API] /chat/stream 处理失败：{exc}", exc)
            yield _sse("error", {"message": "对话处理失败，请查看服务端日志"})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ===========================================================================
# 辅助
# ===========================================================================
def _sse(event_type: str, data: Dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False, default=str)
    return f"event: {event_type}\ndata: {payload}\n\n"


def _to_response(result: ChatResult) -> ChatResponse:
    return ChatResponse(
        reply=result.reply,
        npc_id=result.npc_id,
        npc_name=result.npc_name,
        player_id=result.player_id,
        turn=result.turn,
        memories_used=[MemoryItemModel(**m.to_dict()) for m in result.memories_used],
        profile=result.profile,
        working_count=result.working_count,
        episodic_count=result.episodic_count,
        latency_ms=LatencyModel(
            retrieval=result.retrieval_ms,
            generation=result.generation_ms,
            total=result.total_ms,
        ),
        usage=UsageModel(**result.usage),
        cost_cny=result.cost_cny,
        tool_trace=[ToolTraceModel(**t) for t in result.tool_trace],
        guard=GuardModel(**result.guard),
        retrieval_mode=result.retrieval_mode,
        model=result.model,
        mock=result.mock,
        error=result.error,
    )
