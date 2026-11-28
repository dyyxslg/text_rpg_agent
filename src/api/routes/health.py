"""
健康检查路由

用途：
1. 网页前端启动时先探一次，确认后端活着，避免玩家点了发送却毫无反应；
2. 排查问题时一眼看到「当前跑的是哪套配置」——模型名、是否 mock 模式、
   记忆库路径、累计记忆条数，不用登录服务器去读 .env。
"""

from __future__ import annotations

import sqlite3

from fastapi import APIRouter

from src.api import deps
from src.api.schemas import HealthResponse
from src.utils.config import settings
from src.utils.logger import log_api
from src.utils.metrics import METRICS

router = APIRouter(tags=["系统"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="健康检查",
    description="返回服务状态、当前模型、记忆库连通性与各项计数。网页前端启动时调用。",
)
async def health() -> HealthResponse:
    log_api("GET /health", {})

    # 记忆库连通性：真执行一条 SQL，而不是只检查文件存在
    db_ok = False
    memory_total = 0
    db_path = str(settings.MEMORY_DB_PATH)
    try:
        store = deps.get_store()
        stats = store.global_stats()
        memory_total = int(stats["total_memories"])
        db_ok = True
    except sqlite3.Error:
        db_ok = False

    # 人设加载情况
    try:
        npc_count = len(deps.get_chars())
    except Exception:
        npc_count = 0

    # 会话池
    try:
        pool_stats = deps.get_pool().stats()
    except Exception:
        pool_stats = {}

    # 用 deps.using_mock() 而不是 settings.LLM_MOCK：
    # 「没填 API Key 时自动降级为模拟模型」这种情况下 LLM_MOCK 仍是 false，
    # 照它报就会告诉客户端"在用真实模型"，而实际上并没有。
    mock = deps.using_mock()

    # 大模型是否真的可用（启动时连通性检查的结论）。
    # ★ 这一项必须报出去：检查失败时服务照样启动、对话会走人设化兜底台词，
    #   如果这里只报 db_ok，客户端会显示"在线"，而实际上每句回复都不是模型写的。
    #   曾经踩过这个坑：填了个无效的 Key，服务一片"正常"，只有翻服务端日志
    #   才能看到 401 —— 这个字段就是为了让这种故障在客户端上直接可见。
    llm_ok_value = deps.llm_ok()

    # 状态判定：记忆库不通、或大模型不可用，都算降级
    if not db_ok:
        status = "degraded"
    elif llm_ok_value is False:
        status = "degraded"
    else:
        status = "ok"

    return HealthResponse(
        status=status,
        version=settings.API_VERSION,
        model="mock-llm" if mock else settings.LLM_MODEL_ID,
        mock_mode=mock,
        llm_ok=llm_ok_value,
        llm_error=deps.llm_error(),
        db_ok=db_ok,
        db_path=db_path,
        npc_count=npc_count,
        memory_total=memory_total,
        active_sessions=int(pool_stats.get("active_sessions", 0)),
        tool_calling=bool(pool_stats.get("tool_calling", False)),
        retrieval_mode=settings.RETRIEVAL_MODE,
        embedding_backend=settings.EMBEDDING_BACKEND,
        vector_total=_vector_total(),
        guardrails=settings.GUARDRAILS_ENABLED,
    )


@router.get(
    "/api/metrics",
    summary="运行指标",
    description="累计 token 用量、成本、平均延迟、工具调用次数与护栏命中次数。",
)
async def metrics() -> dict:
    log_api("GET /api/metrics", {})
    return METRICS.snapshot()


def _vector_total() -> int:
    try:
        return int(deps.get_store().vector_stats().get("total_vectors", 0))
    except Exception:
        return 0
