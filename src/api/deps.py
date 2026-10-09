"""
依赖注入：全局单例的创建与生命周期管理

====================================================================
为什么要单例？
====================================================================
有三样东西在整个服务进程里只应该有一份：

  1. **LLM 客户端** —— 每次请求新建会重复初始化 HTTP 连接池，浪费；
  2. **会话池** —— 它本身就是"缓存 Agent 实例"的容器，多份就失去了意义；
  3. **SQLite 存储** —— 记忆库是单文件，多份连接会互相争锁。

如果用 FastAPI 的 `Depends` 每请求构造，这三样都会被反复创建。
所以这里用「模块级变量 + 双重检查锁」实现懒加载单例。

====================================================================
为什么不用 functools.lru_cache？
====================================================================
lru_cache 看起来更简洁，但它的并发语义不是为"只构造一次"设计的：
多个线程同时首次调用时，构造函数可能被执行多次（缓存生效前的竞态窗口）。
对 SQLite 来说这会真的开出两个连接。双重检查锁的意图明确、
行为可预期，也更容易在论文里讲清楚。
"""

from __future__ import annotations

import threading
from typing import Any, Optional

from src.agents.agent_pool import AgentSessionPool
from src.agents.memory_manager import MemoryStore
from src.agents.mock_llm import build_llm
from src.utils.character_store import CharacterStore, get_character_store
from src.utils.config import settings
from src.utils.logger import log_error, log_info

# 模块级单例（初始为 None，首次访问时构造）
_llm: Optional[Any] = None
_memory_store: Optional[MemoryStore] = None
_session_pool: Optional[AgentSessionPool] = None

# 记录当前用的是不是模拟模型。startup() 要靠它决定要不要做连通性预热 ——
# 对着 MockLLM 发 ping 一定成功，如果照打"连通性检查通过"，
# 日志就在骗人了。
_using_mock: bool = False

# 启动时那次"大模型连通性检查"的结果。三种取值各有含义：
#   None  —— 还没检查，或者当前是模拟模型（模拟模型不需要检查）
#   True  —— 检查通过，真实大模型可用
#   False —— 检查失败（如 Key 无效、欠费、断网）
#
# ★ 为什么要把这个状态存下来：连通性检查失败时服务**照样会启动**，
#   每轮对话都会被人设化兜底台词接住（见 npc_agent.chat 的 llm_error 分支），
#   玩家不会看到报错。这本来是"不把堆栈暴露给玩家"的好设计，但副作用是
#   **故障被藏起来了** —— 如果 /health 还照报 "ok"，客户端就显示"在线"，
#   而实际上每句回复都不是模型写的，排查起来完全没有线索。
#   把结果存下来交给 /health 报出去，故障才可见。
_llm_ok: Optional[bool] = None
# 连通性检查失败时，翻译成"人话 + 下一步怎么做"的说明（见 _explain_llm_error）
_llm_error: str = ""

_lock = threading.Lock()


# ===========================================================================
# LLM
# ===========================================================================
def get_llm() -> Any:
    """获取全局唯一的 LLM 客户端。

    两种情况下会返回本地模拟模型（MockLLM），且不发起任何网络请求：
      1. .env 里显式设置了 LLM_MOCK=true；
      2. 没有配置可用的 LLM_API_KEY（还没填、或还留着 .env.example 的占位符）。

    ★ 第 2 条是必须的：HelloAgentsLLM 在缺 API Key 时会**直接抛异常**，
      如果不在这里兜住，用户还没填 .env 就启动服务会看到整个服务起不来 ——
      而记忆功能明明完全可以用。降级成模拟模型后，「接口 + 记忆 + 客户端」
      全链路照常可跑，用户补上 Key 重启即可切换为真实模型。
    """
    global _llm, _using_mock
    if _llm is None:  # 第一次检查：无锁快路径
        with _lock:
            if _llm is None:  # 第二次检查：持锁，防止并发重复构造
                if settings.effective_mock:
                    if settings.LLM_MOCK:
                        log_info("[依赖] LLM_MOCK=true，使用本地模拟模型（不调用真实 API）")
                    else:
                        log_info(
                            "[依赖] 未检测到有效的 LLM_API_KEY —— 自动降级为本地模拟模型。\n"
                            "         记忆、接口、网页前端功能全部可用，"
                            "只是 NPC 回复由本地规则生成。\n"
                            "         想换成真实大模型：把 DeepSeek 的 Key 填进 .env 的 "
                            "LLM_API_KEY，然后重启服务。"
                        )
                    _llm = build_llm(use_mock=True, model="mock-llm")
                    _using_mock = True
                else:
                    log_info(f"[依赖] 初始化大模型：{settings.LLM_MODEL_ID}")
                    _llm = build_llm(
                        use_mock=False,
                        model=settings.LLM_MODEL_ID,
                        api_key=settings.LLM_API_KEY,
                        base_url=settings.LLM_BASE_URL,
                        temperature=settings.LLM_TEMPERATURE,
                        max_tokens=settings.LLM_MAX_TOKENS,
                        timeout=settings.LLM_TIMEOUT,
                    )
                    _using_mock = False
    return _llm


def using_mock() -> bool:
    """当前是否运行在模拟模型下（供 /health 与启动预热判断）"""
    return _using_mock


def llm_ok() -> Optional[bool]:
    """启动时那次连通性检查的结果：None=未检查 / True=通过 / False=失败"""
    return _llm_ok


def llm_error() -> str:
    """连通性检查失败的原因说明（通过时为空字符串）"""
    return _llm_error


def _explain_llm_error(exc: Exception) -> str:
    """把大模型抛出的异常翻译成「人话 + 下一步怎么做」。

    ★ 重点是 401。这是学生最常撞的一种失败，原始报错是英文的：
        Error code: 401 - {'error': {'message': 'Authentication Fails,
        Your api key: ****3b2f is invalid'}}
      第一次看到很容易误以为是代码写错了，其实代码没问题，是 Key 本身
      服务端不认。这里直接点明，并按可能性排序列出常见原因，
      省掉"对着英文报错猜半天"的时间。
    """
    text = str(exc)
    low = text.lower()

    if "401" in text or "authentication" in low or "invalid_api_key" in low or "unauthorized" in low:
        return (
            "API Key 被服务端拒绝（401 认证失败）—— Key 的格式没问题，但服务端不认它。"
            "按可能性排序，常见原因有：\n"
            "         1. Key 复制不全（末尾少几位、或开头少了 sk-）；\n"
            "         2. Key 已被删除或重置 —— 去 platform.deepseek.com 的 API Keys 页面核对；\n"
            "         3. 填的不是 DeepSeek 的 Key（例如误填了 OpenAI 的）；\n"
            "         4. .env 里的 Key 两边带了引号或多余空格。\n"
            "         改完重启服务即可。在此之前对话不会报错，但回复是本地兜底台词，不是模型写的。"
        )
    if "402" in text or "insufficient" in low or "quota" in low or "balance" in low:
        return "账户余额不足或额度用尽（402）。去 DeepSeek 控制台充值后再试。"
    if "timeout" in low or "timed out" in low:
        return (
            f"连接超时。检查本机能否访问 {settings.LLM_BASE_URL}，"
            f"或调大 .env 里的 LLM_TIMEOUT（当前 {settings.LLM_TIMEOUT} 秒）。"
        )
    if "connection" in low or "getaddrinfo" in low or "ssl" in low or "proxy" in low:
        return (
            f"无法连接到大模型服务（{settings.LLM_BASE_URL}）。"
            f"检查网络、代理设置，或 LLM_BASE_URL 是否写错。"
        )
    if "model" in low and ("not found" in low or "does not exist" in low):
        return (
            f"模型名不被识别。检查 .env 里的 LLM_MODEL_ID 拼写"
            f"（当前为 {settings.LLM_MODEL_ID}）。"
        )
    return "未归类的错误，请把上面那行原始报错完整复制出来再检索。"


# ===========================================================================
# 记忆存储
# ===========================================================================
def get_store() -> MemoryStore:
    """获取全局唯一的 SQLite 记忆存储"""
    global _memory_store
    if _memory_store is None:
        with _lock:
            if _memory_store is None:
                _memory_store = MemoryStore(settings.MEMORY_DB_PATH)
                log_info(f"[依赖] 记忆库就绪：{settings.MEMORY_DB_PATH}")
    return _memory_store


# ===========================================================================
# 人设仓库
# ===========================================================================
def get_chars() -> CharacterStore:
    """获取全局唯一的 NPC 人设仓库"""
    return get_character_store(settings.CHARACTER_FILE)


# ===========================================================================
# 会话池
# ===========================================================================
def get_pool() -> AgentSessionPool:
    """获取全局唯一的会话池"""
    global _session_pool
    if _session_pool is None:
        with _lock:
            if _session_pool is None:
                _session_pool = AgentSessionPool(
                    llm=get_llm(),
                    memory_store=get_store(),
                    character_store=get_chars(),
                    consolidate_every_n_turns=settings.CONSOLIDATE_EVERY_N_TURNS,
                )
                log_info("[依赖] 会话池就绪")
    return _session_pool


# ===========================================================================
# 启动 / 关闭
# ===========================================================================
def startup() -> None:
    """服务启动时调用：预热所有单例，并把配置问题尽早暴露出来。

    这里主动"摸"一遍所有依赖，好处是：
      - 数据库建表、人设加载的耗时发生在启动阶段，而不是第一个玩家请求时；
      - API Key 填错、人设文件路径写错，启动日志里就能看见，
        而不是等玩家发了消息才报 500。
    """
    log_info("=" * 62)
    log_info("正在启动 RPG NPC 对话系统...")

    # 配置校验（只打印提示，不阻止启动：没有 Key 也能用 mock 模式跑）
    settings.validate()

    get_store()          # 建库建表
    chars = get_chars()  # 加载人设
    llm = get_llm()      # 初始化模型
    get_pool()           # 建会话池

    # LLM 连通性预热：花一次极短的请求，换取"配置错误立刻可见"
    # 只有真接了外部大模型才做 —— 模拟模型的 ping 必然成功，打了也没信息量。
    global _llm_ok, _llm_error
    if using_mock():
        _llm_ok = None
        _llm_error = ""
        log_info("[依赖] 当前为模拟模式，跳过连通性检查（不会产生任何 API 调用费用）")
    else:
        try:
            llm.invoke([{"role": "user", "content": "ping"}], max_tokens=2)
            _llm_ok = True
            _llm_error = ""
            log_info("[依赖] 大模型连通性检查通过")
        except Exception as exc:
            # 检查失败不阻止启动（记忆功能完全正常，且人设化兜底台词能保证
            # 玩家不会看到堆栈），但必须把状态记下来交给 /health 报出去。
            _llm_ok = False
            _llm_error = _explain_llm_error(exc)
            log_error(
                f"[依赖] 大模型连通性检查失败：{exc}\n"
                f"         {_llm_error}\n"
                f"         临时兜底：在 .env 里设置 LLM_MOCK=true 可以先用模拟模型跑通全链路。"
            )

    log_info(f"[依赖] 已加载 {len(chars)} 个 NPC：{', '.join(chars.ids())}")
    log_info("配置摘要：")
    for line in settings.summary().splitlines():
        log_info(line)
    log_info("=" * 62)


def shutdown() -> None:
    """服务关闭时调用：固化所有会话的短期记忆，避免最近几轮对话丢失。"""
    global _session_pool, _memory_store

    if _session_pool is not None:
        log_info("[依赖] 正在关闭会话池（固化残留的短期记忆）...")
        try:
            _session_pool.close()
        except Exception as exc:
            log_error(f"[依赖] 关闭会话池时出错：{exc}")
        _session_pool = None

    if _memory_store is not None:
        log_info("[依赖] 正在关闭记忆库连接...")
        try:
            _memory_store.close()
        except Exception as exc:
            log_error(f"[依赖] 关闭记忆库时出错：{exc}")
        _memory_store = None

    log_info("[依赖] 已安全退出")
