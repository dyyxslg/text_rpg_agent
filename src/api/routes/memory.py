"""
记忆管理路由

这一组接口不参与玩家的正常对话，而是给「开发调试 / 答辩演示 / 论文实验」用的：

  - 看一眼 NPC 到底记住了什么      -> GET    /api/memory/{npc_id}/{player_id}
  - 手动试一次记忆检索的效果        -> GET    /api/memory/{npc_id}/{player_id}/search
  - 当场演示「短期记忆 → 长期记忆」 -> POST   /api/memory/{npc_id}/{player_id}/consolidate
  - 验证记忆隔离（换个 player_id）  -> GET    /api/memory/{npc_id}/{other_player}
  - 清空某个玩家的记忆重来          -> DELETE /api/memory/{npc_id}/{player_id}
  - 看整体规模                      -> GET    /api/memory/stats

其中 consolidate 那个接口是答辩现场最有说服力的一个：调用前后各查一次记忆列表，
能直观看到十几条零散的短期对话变成了几条长期摘要。
"""

from __future__ import annotations

import asyncio
from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from src.agents.memory_manager import MemoryManager, MemoryType
from src.agents.summarizer import MemorySummarizer
from src.api import deps
from src.api.schemas import (
    ConsolidateResponse,
    MemoryItemModel,
    MemoryListResponse,
    MemoryQueryResponse,
    MemoryStatsResponse,
    ResetResponse,
)
from src.utils.character_store import CharacterNotFound
from src.utils.logger import log_api

router = APIRouter(prefix="/memory", tags=["记忆"])


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------
def _check_npc(npc_id: str) -> None:
    """校验 npc_id 是否存在于人设文件（避免把记忆写到不存在的 NPC 上）"""
    if not deps.get_chars().exists(npc_id):
        raise HTTPException(
            status_code=404,
            detail=f"未找到 NPC「{npc_id}」。可用：{', '.join(deps.get_chars().ids())}",
        )


def _make_manager(npc_id: str, player_id: str) -> MemoryManager:
    """构造一个只用于查询的记忆管理器（不进入会话池）

    查询类接口不需要创建 Agent，只要一个绑定好作用域的记忆管理器即可，
    这样查询记忆不会污染会话池的 LRU 顺序。
    """
    return MemoryManager(
        player_id=player_id,
        npc_id=npc_id,
        store=deps.get_store(),
    )


def _validate_memory_type(memory_type: Optional[str]) -> Optional[str]:
    """校验记忆类型参数"""
    if memory_type is None:
        return None
    if memory_type not in MemoryType.ALL:
        raise HTTPException(
            status_code=400,
            detail=f"memory_type 只能是 {', '.join(MemoryType.ALL)} 之一，或省略表示全部",
        )
    return memory_type


# ---------------------------------------------------------------------------
# 统计
# ---------------------------------------------------------------------------
@router.get(
    "/stats",
    response_model=MemoryStatsResponse,
    summary="记忆统计",
    description=(
        "返回记忆库的规模统计。可选传入 npc_id 与 player_id，"
        "额外返回该作用域（即这一对 NPC×玩家）的详细计数。"
    ),
)
async def memory_stats(
    npc_id: Optional[str] = Query(default=None, description="NPC 编号（可选）"),
    player_id: Optional[str] = Query(default=None, description="玩家 ID（可选）"),
) -> MemoryStatsResponse:
    log_api("GET /api/memory/stats", {"npc_id": npc_id, "player_id": player_id})

    store = deps.get_store()
    global_stats = await asyncio.to_thread(store.global_stats)

    response = MemoryStatsResponse(
        npc_id=npc_id,
        player_id=player_id,
        global_total=int(global_stats["total_memories"]),
        global_by_type={k: int(v) for k, v in global_stats["by_type"].items()},
        global_by_npc={k: int(v) for k, v in global_stats["by_npc"].items()},
        scope_count=int(global_stats["scope_count"]),
        db_path=str(global_stats["db_path"]),
        session_pool=deps.get_pool().stats(),
    )

    # 指定了作用域就补上该作用域的统计
    if npc_id and player_id:
        _check_npc(npc_id)
        manager = _make_manager(npc_id, player_id)
        scope = await asyncio.to_thread(manager.get_memory_stats)
        response.working_count = scope["working_count"]
        response.episodic_count = scope["episodic_count"]
        response.profile_fact_count = scope["profile_fact_count"]
        response.turn_count = scope["turn_count"]
        response.last_consolidated_turn = scope["last_consolidated_turn"]

    return response


# ---------------------------------------------------------------------------
# 检索（要放在 /{npc_id}/{player_id} 之前声明，语义更清晰）
# ---------------------------------------------------------------------------
@router.get(
    "/{npc_id}/{player_id}/search",
    response_model=MemoryQueryResponse,
    summary="按关键词检索记忆",
    description=(
        "用给定查询词跑一次记忆检索，返回命中的记忆及其打分明细"
        "（TF-IDF 向量相似度 / 关键词覆盖率 / 时间衰减 / 重要性权重）。"
        "用于验证和演示检索算法的效果。"
    ),
)
async def search_memory(
    npc_id: str,
    player_id: str,
    q: str = Query(..., min_length=1, description="查询词，通常是一句玩家会说的话"),
    limit: int = Query(default=5, ge=1, le=20, description="返回条数上限"),
) -> MemoryQueryResponse:
    log_api("GET /api/memory/{npc_id}/{player_id}/search", {"q": q, "limit": limit})
    _check_npc(npc_id)

    manager = _make_manager(npc_id, player_id)
    items = await asyncio.to_thread(
        lambda: manager.retrieve_memories(q, limit=limit)
    )
    return MemoryQueryResponse(
        npc_id=npc_id,
        player_id=player_id,
        query=q,
        total=len(items),
        items=[MemoryItemModel(**i.to_dict()) for i in items],
    )


# ---------------------------------------------------------------------------
# 列表
# ---------------------------------------------------------------------------
@router.get(
    "/{npc_id}/{player_id}",
    response_model=MemoryListResponse,
    summary="查看某个玩家与某个 NPC 的记忆",
    description=(
        "列出该作用域下的记忆（按时间倒序）与玩家画像。"
        "这是验证「记忆隔离」最直接的接口：换个 player_id 请求，返回的就应该是另一套数据。"
    ),
)
async def list_memory(
    npc_id: str,
    player_id: str,
    memory_type: Optional[str] = Query(
        default=None, description="只看某一类：working / episodic / semantic；省略表示全部"
    ),
    limit: int = Query(default=50, ge=1, le=500, description="最多返回多少条"),
) -> MemoryListResponse:
    log_api(
        "GET /api/memory/{npc_id}/{player_id}",
        {"npc_id": npc_id, "player_id": player_id, "memory_type": memory_type},
    )
    _check_npc(npc_id)
    memory_type = _validate_memory_type(memory_type)

    manager = _make_manager(npc_id, player_id)

    def _query():
        return (
            manager.get_all_memories(limit=limit, memory_type=memory_type),
            manager.get_memory_stats(),
            manager.get_profile(),
        )

    items, scope, profile = await asyncio.to_thread(_query)

    return MemoryListResponse(
        npc_id=npc_id,
        player_id=player_id,
        total=len(items),
        working_count=scope["working_count"],
        episodic_count=scope["episodic_count"],
        profile=profile,
        items=[MemoryItemModel(**i.to_dict()) for i in items],
    )


# ---------------------------------------------------------------------------
# 手动触发记忆固化（答辩演示神器）
# ---------------------------------------------------------------------------
@router.post(
    "/{npc_id}/{player_id}/consolidate",
    response_model=ConsolidateResponse,
    summary="手动触发记忆固化",
    description=(
        "立即把该作用域的短期工作记忆压缩成长期情景记忆（需求里说的「对对话内容做摘要存储」）。\n\n"
        "正常运行时这个动作每 N 轮对话自动触发一次；此接口用于手动演示：\n"
        "调用前先 GET 一次记忆列表看短期记忆，调用后再 GET 一次，就能看到"
        "十几条零散对话变成了几条带重要性的长期摘要。"
    ),
)
async def consolidate_memory(npc_id: str, player_id: str) -> ConsolidateResponse:
    log_api(
        "POST /api/memory/{npc_id}/{player_id}/consolidate",
        {"npc_id": npc_id, "player_id": player_id},
    )
    _check_npc(npc_id)

    manager = _make_manager(npc_id, player_id)

    # 手动触发时给摘要器注入 LLM：这个接口创建的是一次性查询用管理器，
    # 没有走会话池，所以摘要器要在这里补上。
    # mock 模式下 MockLLM 也能产出合法的摘要 JSON，两条路径都能覆盖到。
    character = deps.get_chars().get(npc_id)
    manager.summarizer = MemorySummarizer(
        llm=deps.get_llm(), character=character, player_id=player_id
    )

    # force=True：不管轮次阈值到没到，立即固化
    result = await asyncio.to_thread(lambda: manager.consolidate(force=True))

    return ConsolidateResponse(
        npc_id=npc_id,
        player_id=player_id,
        consolidated=bool(result.get("consolidated")),
        compressed_short_term=int(result.get("compressed_short_term", 0)),
        new_long_term=int(result.get("new_long_term", 0)),
        profile_facts=int(result.get("profile_facts", 0)),
        used_llm=bool(result.get("used_llm", False)),
        reason=str(result.get("reason", "")),
    )


# ---------------------------------------------------------------------------
# 清空记忆
# ---------------------------------------------------------------------------
@router.delete(
    "/{npc_id}/{player_id}",
    response_model=ResetResponse,
    summary="清空记忆",
    description=(
        "清空某个玩家与某个 NPC 之间的记忆（可选只清某一层）。"
        "用于测试用例之间的隔离，或在答辩演示前把状态重置到「初次见面」。"
    ),
)
async def clear_memory(
    npc_id: str,
    player_id: str,
    memory_type: Optional[str] = Query(
        default=None, description="只清某一类；省略表示全部清空"
    ),
) -> ResetResponse:
    log_api(
        "DELETE /api/memory/{npc_id}/{player_id}",
        {"npc_id": npc_id, "player_id": player_id, "memory_type": memory_type},
    )
    _check_npc(npc_id)
    memory_type = _validate_memory_type(memory_type)

    pool = deps.get_pool()

    def _clear() -> int:
        manager = _make_manager(npc_id, player_id)

        # 先删记忆、再丢会话。
        # 顺序不能反：会话池的 reset() 会把记忆一并清空，
        # 那样这里就既数不到删除条数、也没法按 memory_type 精确控制范围了。
        if memory_type:
            removed = manager.clear_memory_type(memory_type)
        else:
            # 不带类型 = 彻底重置，连玩家画像和轮次计数一起清掉
            removed = manager.reset_scope()

        # 把会话实例从池里丢弃：Agent 的对话历史存在内存里，
        # 只删数据库不丢实例的话，NPC 下一轮依然记得刚才聊过什么。
        pool.drop_session(npc_id, player_id)
        return removed

    removed = await asyncio.to_thread(_clear)

    scope_desc = f"{memory_type} 层" if memory_type else "全部"
    return ResetResponse(
        npc_id=npc_id,
        player_id=player_id,
        memory_type=memory_type,
        removed=removed,
        message=f"已清空{scope_desc}记忆共 {removed} 条，该会话已重置为初次见面",
    )
