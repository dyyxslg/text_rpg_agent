"""
FastAPI 服务入口

====================================================================
本服务在系统中的位置
====================================================================
    ┌──────────────┐   HTTP/JSON    ┌───────────────┐
    │ 网页前端     │ ─────────────► │  本文件       │
    │ (static/)    │ ◄───────────── │  FastAPI 服务 │
    └──────────────┘                └───────┬───────┘
                                            │
                                    ┌───────▼────────┐
                                    │  会话池        │
                                    │  ├ NPC Agent   │
                                    │  └ 记忆管理器  │──► SQLite（记忆持久化）
                                    └───────┬────────┘
                                            │
                                    ┌───────▼────────┐
                                    │  大模型 API    │
                                    │  (DeepSeek)    │
                                    └────────────────┘

网页前端由本文件末尾的 app.mount("/game", ...) 直接托管（同源，无跨域）；
用 curl 或浏览器打开 /docs 也能完整测试，
这正是需求里「独立单元测试，无需前端即可调试 AI 对话」的基础。

====================================================================
启动方式
====================================================================
    # 在项目根目录下执行
    python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000

    或者直接跑这个文件（等价，见文件末尾的 __main__ 块）：
    python src/api/main.py
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from src.api import deps
from src.api.routes import chat, game, health, memory, npc
from src.utils.config import settings
from src.utils.logger import log_info, log_warning

# ---------------------------------------------------------------------------
# 生命周期：服务启动 / 关闭时要做的事
# ---------------------------------------------------------------------------
@contextlib.asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """FastAPI 的生命周期钩子。

    yield 之前是启动阶段，之后是关闭阶段。把「建库、加载人设、预热模型」
    这些一次性工作放在这里，而不是懒加载到第一个请求上——
    玩家点下"发送"的那一瞬间不应该还要等数据库建表。

    关闭时调用 deps.shutdown()，它会先把各会话残留的短期记忆固化掉，
    避免"服务一重启，最近几轮对话就没了"。
    """
    deps.startup()
    try:
        yield
    finally:
        deps.shutdown()


# ---------------------------------------------------------------------------
# 应用实例
# ---------------------------------------------------------------------------
app = FastAPI(
    title=settings.API_TITLE,
    version=settings.API_VERSION,
    description=(
        "基于大模型智能体的 RPG 游戏 NPC 对话系统 —— 后端服务。\n\n"
        "**核心能力**\n"
        "- 多轮对话：NPC 记得玩家之前说过的话\n"
        "- 记忆分层：短期工作记忆（原文）→ 长期情景记忆（摘要）→ 玩家画像（事实）\n"
        "- 记忆隔离：每个玩家 × 每个 NPC 一套独立记忆，互不串号\n"
        "- 人设驱动：NPC 的性格与说话风格完全由 data/character.json 决定，改配置即可换角色\n\n"
        "**快速上手**：先 GET /api/npcs 拿到可用的 NPC 编号，"
        "再 POST /api/chat 开始对话。所有接口都可以在本页直接点击测试。"
    ),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)


# ---------------------------------------------------------------------------
# 跨域配置
# ---------------------------------------------------------------------------
# 从 /game/ 打开页面时与接口同源，其实用不上 CORS。
# 但把 static/index.html 双击直接打开（file:// 协议）时页面是跨源的，就会撞上拦截，
# 何况还有 /docs 页面和外部工具要调。加上它成本极低，故保持开启；
# 生产环境应把 CORS_ORIGINS 收紧成具体域名。
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# 注册路由
# ---------------------------------------------------------------------------
app.include_router(health.router)                    # /health
app.include_router(npc.router, prefix="/api")        # /api/npcs
app.include_router(chat.router, prefix="/api")       # /api/chat
app.include_router(memory.router, prefix="/api")     # /api/memory
app.include_router(game.router, prefix="/api")       # /api/game/*（骰子判定 / 好感度 / 任务线索 / 场景）


# ---------------------------------------------------------------------------
# 挂载网页前端
# ---------------------------------------------------------------------------
# 把 static/ 目录直接挂在 /game 下，于是 http://127.0.0.1:8000/game/ 就是游戏页面。
#
# 为什么挂在这里而不是让玩家双击 static/index.html 打开？
#   - 同源：页面与 /api/* 出自同一个服务，浏览器眼里完全同源，CORS 无从谈起
#   - 一个地址解决问题：答辩演示时只需记住 http://127.0.0.1:8000/game/
#   （双击 HTML 直接打开其实也能用 —— static/js/api.js 里已按 file:// 协议
#     自动把请求指向 http://127.0.0.1:8000，后端 CORS 也是开着的，两条路都通。）
#
# html=True 让 StaticFiles 在请求目录时自动返回 index.html。
# 用 Path.exists() 先判断一下：static/ 目录万一不在（比如只拷贝了后端代码），
# 服务应该照常启动、只是没有网页端，而不是一启动就崩。
_static_dir = Path(settings.PROJECT_ROOT) / "static"
if _static_dir.exists():
    app.mount("/game", StaticFiles(directory=str(_static_dir), html=True), name="game")
    log_info(f"网页前端已挂载：http://127.0.0.1:{settings.PORT}/game/")
else:
    log_warning(f"未找到前端目录 {_static_dir}，跳过挂载（后端接口不受影响）")


@app.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    """访问根路径时直接跳到接口文档页，省得手动敲 /docs"""
    return RedirectResponse(url="/docs")


# ---------------------------------------------------------------------------
# 直接运行本文件时的入口
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    log_info(f"启动服务：http://{settings.HOST}:{settings.PORT}")
    log_info(f"接口文档：http://127.0.0.1:{settings.PORT}/docs")

    # 注意 reload 模式会启动一个监视进程再拉起工作进程，
    # 开发时方便，但会创建两份 SQLite 连接，正式演示建议关掉。
    uvicorn.run(
        "src.api.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=False,
        log_level=settings.LOG_LEVEL.lower(),
    )
