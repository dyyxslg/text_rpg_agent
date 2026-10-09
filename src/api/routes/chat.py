"""
对话路由（本系统的核心接口）

====================================================================
为什么要 await asyncio.to_thread(...)？
====================================================================
这是本项目里最容易踩、后果也最严重的一个坑。

FastAPI 是异步框架：一个事件循环线程负责处理所有请求。
而 hello-agents 的 Agent 调用（以及内部的 HTTP 请求到大模型）
**全是同步阻塞**的，一次要等好几秒。

如果直接在 async def 端点里调用它，这几秒里事件循环被完全占住：
  - 其他玩家的请求全部排队，看起来像服务卡死了；
  - /health 也不响应，客户端会以为后端掉线了。

正确做法是把同步调用丢到线程池里执行：
    await asyncio.to_thread(pool.chat, npc_id, player_id, message)

`to_thread` 会把这次调用放到一个工作线程，事件循环立刻空出来
继续处理别的请求，等线程跑完了再回来取结果。

对应的，记忆库那边也必须线程安全——这就是 MemoryStore 里那把
互斥锁和 SQLite WAL 模式存在的原因。
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException

from src.api import deps
from src.api.schemas import ChatRequest, ChatResponse, LatencyModel, MemoryItemModel
from src.utils.character_store import CharacterNotFound
from src.utils.logger import log_api, log_error

router = APIRouter(tags=["对话"])


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="与 NPC 对话",
    description=(
        "传入玩家 ID、NPC 编号和玩家说的话，返回 NPC 的回复。\n\n"
        "服务端会自动完成：检索该玩家与该 NPC 的历史记忆 → "
        "组装人设提示词 → 调用大模型 → 把本轮对话写回记忆。\n\n"
        "同一个 (player_id, npc_id) 组合连续调用即为多轮对话，NPC 会记得之前说过的话。"
    ),
)
async def chat(request: ChatRequest) -> ChatResponse:
    log_api("POST /api/chat", request.model_dump())

    pool = deps.get_pool()

    try:
        # 关键：同步阻塞的大模型调用必须放进线程池，否则会卡死事件循环
        result = await asyncio.to_thread(
            pool.chat, request.npc_id, request.player_id, request.message
        )
    except CharacterNotFound as exc:
        # npc_id 写错时给出明确提示和可用列表，而不是 500
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        log_error(f"[API] /chat 处理失败：{exc}", exc)
        # 对外只给一句笼统的提示，堆栈留在服务端日志里
        raise HTTPException(status_code=500, detail="对话处理失败，请查看服务端日志") from exc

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
        mock=result.mock,
        error=result.error,
    )
