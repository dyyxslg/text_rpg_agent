"""
会话池：为每一对 (NPC, 玩家) 维护一个独立的对话 Agent

====================================================================
为什么需要"池"？
====================================================================
AgentRuntime 是有状态的：它内部保存着对话历史和 system prompt。这带来两个必须解决的问题：

1. **隔离**：玩家 A 和玩家 B 找同一个 NPC 说话时，如果共用同一个 Agent，
   A 的对话历史会混进 B 的上下文里，检索到的记忆也会互相覆盖。
   所以必须为每个 (npc_id, player_id) 单独建一个 Agent。

2. **回收**：但玩家可能很多，不能无限地建 Agent 不释放。
   所以用一个池子管理，按 LRU（最近最少使用）淘汰，
   并在淘汰前把短期记忆固化掉，避免"人一走记忆就丢"。

====================================================================
两级锁
====================================================================
    self._lock        保护池本身（字典的增删改查），持有的时间极短
    session.lock      保护单个会话，同一个玩家对同一个 NPC 的并发请求串行化

约定：**绝不在持有池锁的时候做大模型调用**。淘汰会话时需要的
「固化」操作（会调用大模型）会先把待淘汰会话摘出来，出了锁再执行，
否则一个玩家被淘汰就会把其他所有玩家的请求都卡住。
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.agents.agent_runtime import AgentEvent
from src.agents.memory_manager import MemoryManager, MemoryStore, get_memory_store
from src.agents.npc_agent import ChatResult, NPCAgent
from src.tools.base import ToolRegistry
from src.tools.memory_search_tool import MemorySearchTool
from src.tools.time_tool import GameClock, TimeTool
from src.utils.character_store import Character, CharacterStore, get_character_store
from src.utils.config import settings
from src.utils.logger import log_info, log_warning


@dataclass
class AgentSession:
    """一个 (NPC, 玩家) 会话。

    持有该会话专属的 NPCAgent 与一把会话级锁。
    """

    npc_id: str
    player_id: str
    agent: NPCAgent
    lock: threading.RLock = field(default_factory=threading.RLock)
    created_at: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.time)

    @property
    def key(self) -> str:
        return f"{self.npc_id}:{self.player_id}"

    def touch(self) -> None:
        """标记为刚刚被使用（LRU 排序依据）"""
        self.last_used = time.time()

    @property
    def idle_seconds(self) -> float:
        return time.time() - self.last_used


class AgentSessionPool:
    """会话池：负责创建、复用、淘汰 NPC 对话 Agent。"""

    def __init__(
        self,
        llm: Any,
        memory_store: Optional[MemoryStore] = None,
        character_store: Optional[CharacterStore] = None,
        max_sessions: int = 100,
        session_ttl_seconds: int = 1800,
        enable_tool_calling: Optional[bool] = None,
        keep_history_turns: int = 6,
        enable_consolidation: bool = True,
        consolidate_every_n_turns: Optional[int] = None,
        game_minutes_per_turn: int = 10,
    ):
        """
        Args:
            llm: 大模型实例（HelloAgentsLLM 或 MockLLM），所有会话共享。
                 这是安全的：只有 Agent 持有会话状态，llm 本身无可变状态。
            memory_store: 记忆持久化层，默认用全局单例
            character_store: 人设仓库，默认用全局单例
            max_sessions: 池容量上限，超出按 LRU 淘汰
            session_ttl_seconds: 空闲多久后淘汰（默认 30 分钟）
            enable_tool_calling: 是否让 NPC 主动调用工具；默认读 .env 的 ENABLE_TOOL_CALLING
            keep_history_turns: 每轮保留最近多少轮对话历史
            enable_consolidation: 是否启用记忆固化
            consolidate_every_n_turns: 多少轮固化一次，默认读 .env
            game_minutes_per_turn: 每轮对话推进多少游戏内分钟（供时间工具用）
        """
        self.llm = llm
        self.memory_store = memory_store or get_memory_store()
        self.character_store = character_store or get_character_store()
        self.max_sessions = max(1, max_sessions)
        self.session_ttl_seconds = max(0, session_ttl_seconds)
        self.keep_history_turns = keep_history_turns
        self.enable_consolidation = enable_consolidation
        self.consolidate_every_n_turns = (
            consolidate_every_n_turns or settings.CONSOLIDATE_EVERY_N_TURNS
        )
        self.enable_tool_calling = (
            settings.ENABLE_TOOL_CALLING
            if enable_tool_calling is None
            else enable_tool_calling
        )
        self.game_clock = GameClock(minutes_per_turn=game_minutes_per_turn)

        self._sessions: "OrderedDict[str, AgentSession]" = OrderedDict()
        self._lock = threading.RLock()
        # 统计计数，用于接口展示与论文数据
        self._created_total = 0
        self._evicted_total = 0

    # ==================================================================
    # 对外主接口
    # ==================================================================
    def chat(self, npc_id: str, player_id: str, message: str) -> ChatResult:
        """处理一轮对话（供 FastAPI 端点在线程池里调用）。

        注意：本方法是**同步阻塞**的（内部要调大模型）。
        在 FastAPI 里必须用 `await asyncio.to_thread(pool.chat, ...)` 调用，
        否则会阻塞事件循环。
        """
        session = self.get_session(npc_id, player_id)
        # 会话级锁：同一个玩家对同一个 NPC 的并发请求必须串行，
        # 否则两个请求会同时往 _history 里写、同时重建 system_prompt，导致错乱。
        with session.lock:
            session.touch()
            return session.agent.chat(message)

    def chat_stream(self, npc_id: str, player_id: str, message: str) -> Any:
        """流式对话（SSE 端点使用）。

        返回一个同步生成器；会话锁在生成器迭代期间一直持有，保证同一会话
        的「检索 → 生成 → 写记忆」不会被另一个请求插队。
        """
        session = self.get_session(npc_id, player_id)

        def _gen():
            with session.lock:
                session.touch()
                yield from session.agent.stream_chat(message)

        return _gen()

    def get_session(self, npc_id: str, player_id: str) -> AgentSession:
        """取得（必要时创建）会话"""
        key = self._make_key(npc_id, player_id)
        dropped: List[AgentSession] = []

        with self._lock:
            existing = self._sessions.get(key)
            if existing is not None:
                self._sessions.move_to_end(key)  # 标记为最近使用
                existing.touch()
                return existing

            # ---- 创建新会话（构造过程很快，不涉及网络，可安全持锁）----
            session = self._create_session(npc_id, player_id, key)
            self._sessions[key] = session
            self._created_total += 1
            dropped = self._collect_evictions()

        # ---- 出锁后再做昂贵的收尾（固化会调用大模型）----
        for old in dropped:
            self._finalize_session(old)

        return session

    def drop_session(self, npc_id: str, player_id: str) -> bool:
        """只把会话从池里移除，**不碰记忆**。

        为什么需要单独这么一个方法：
            调用方（比如 DELETE /api/memory 接口）往往自己有明确的清理意图
            （只清某一层记忆、或者要走统计逻辑先数后删）。如果池子在移除会话时
            擅自把记忆也清了，调用方就既数不到条数、也控制不了清理范围。
            所以把「丢弃会话实例」和「清空记忆」这两件事拆开。

        Returns:
            该会话此前是否在池中
        """
        key = self._make_key(npc_id, player_id)
        with self._lock:
            return self._sessions.pop(key, None) is not None

    def reset(self, npc_id: str, player_id: str) -> int:
        """彻底重置某个会话：丢弃 Agent 实例 + 清空该作用域的全部记忆。

        用于测试用例之间的隔离（test_cases.json 里的 reset_memory）。

        Returns:
            被清掉的记忆条数
        """
        key = self._make_key(npc_id, player_id)
        with self._lock:
            session = self._sessions.pop(key, None)

        if session is not None:
            with session.lock:
                return session.agent.reset()

        # 池里没有这个会话，也照样把数据库里的记忆清掉，
        # 保证「服务重启后第一次请求 + reset」也能得到干净状态
        return self.memory_store.delete_scope_everything(player_id, npc_id)

    def reset_all(self) -> None:
        """清空整个池（服务关闭 / 全局重置用）"""
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for session in sessions:
            self._finalize_session(session)

    def stats(self) -> Dict[str, Any]:
        """会话池当前状态（供 /health 与调试展示）"""
        with self._lock:
            sessions = list(self._sessions.values())
            return {
                "active_sessions": len(sessions),
                "max_sessions": self.max_sessions,
                "session_ttl_seconds": self.session_ttl_seconds,
                "created_total": self._created_total,
                "evicted_total": self._evicted_total,
                "tool_calling": self.enable_tool_calling,
                "active_keys": [s.key for s in sessions],
            }

    def close(self) -> None:
        """关闭池：固化所有会话的短期记忆并释放。

        服务优雅退出时调用，避免"服务一关，最近几轮对话就丢了"。
        """
        self.reset_all()

    # ==================================================================
    # 内部：创建
    # ==================================================================
    def _create_session(self, npc_id: str, player_id: str, key: str) -> AgentSession:
        """构造一个会话所需的全部对象。

        组件装配关系：
            CharacterStore ──> Character（人设）
            MemoryStore    ──> MemoryManager（该玩家 × 该 NPC 的记忆作用域）
                                   └─> NPCAgent ──> AgentRuntime（自研 Agent 循环）
            ToolRegistry   ──> 每会话独立，因为工具要绑定会话身份
        """
        character: Character = self.character_store.get(npc_id)

        # 记忆管理器很轻量（只持有 id 和共享的 store），每次新建即可，
        # 不需要缓存，也就不会出现"缓存了旧的 player_id"这类 bug。
        memory = MemoryManager(
            player_id=player_id,
            npc_id=npc_id,
            store=self.memory_store,
        )

        tool_registry = None
        if self.enable_tool_calling:
            tool_registry = self._build_tool_registry(memory, character)

        agent = NPCAgent(
            character=character,
            llm=self.llm,
            memory=memory,
            tool_registry=tool_registry,
            enable_tool_calling=self.enable_tool_calling,
            keep_history_turns=self.keep_history_turns,
            enable_consolidation=self.enable_consolidation,
            consolidate_every_n_turns=self.consolidate_every_n_turns,
        )

        log_info(f"[会话池] 新建会话 {key}（当前 {len(self._sessions) + 1} 个）")
        return AgentSession(npc_id=npc_id, player_id=player_id, agent=agent, lock=threading.RLock())

    def _build_tool_registry(self, memory: MemoryManager, character: Character):
        """为单个会话构建工具注册表。

        必须**每会话一个**：工具实例持有 (npc_id, player_id)，
        共享会导致跨玩家串记忆，破坏本项目的记忆隔离设计。
        """
        registry = ToolRegistry()
        tools = [
            MemorySearchTool(memory, npc_name=character.name),
            TimeTool(self.game_clock, turn_getter=lambda: memory.turn_count),
        ]
        for tool in tools:
            registry.register_tool(tool)

        log_info(f"[会话池] 为 {character.npc_id} 注册了 {len(tools)} 个工具")
        return registry

    # ==================================================================
    # 内部：淘汰
    # ==================================================================
    def _collect_evictions(self) -> List[AgentSession]:
        """在持锁状态下摘出需要淘汰的会话（不执行任何耗时操作）。

        淘汰规则：
          1. 空闲超过 session_ttl_seconds 的会话
          2. 若仍然超过容量上限，按 LRU（队首最旧）继续淘汰

        Returns:
            被摘除的会话列表，交由调用方在锁外做收尾。
        """
        dropped: List[AgentSession] = []

        # 1) TTL 过期
        if self.session_ttl_seconds > 0:
            expired_keys = [
                key
                for key, session in self._sessions.items()
                if session.idle_seconds > self.session_ttl_seconds
            ]
            for key in expired_keys:
                dropped.append(self._sessions.pop(key))

        # 2) 容量上限（LRU）。
        # 注意用 ">" 而不是 ">="：刚插入的新会话在队尾，
        # 若写成 ">=" 且 max_sessions=1，会把刚建好的会话自己淘汰掉。
        while len(self._sessions) > self.max_sessions:
            _, session = self._sessions.popitem(last=False)
            dropped.append(session)

        self._evicted_total += len(dropped)
        return dropped

    def _finalize_session(self, session: AgentSession) -> None:
        """淘汰会话前的收尾：把短期记忆固化，避免信息随实例一起丢失。

        这一步会调用大模型（生成摘要），所以必须在池锁之外执行。
        固化失败也不能影响主流程，因此整体包在 try 里。
        """
        try:
            with session.lock:
                if self.enable_consolidation:
                    result = session.agent.memory.consolidate(force=True)
                    if result.get("consolidated"):
                        log_info(
                            f"[会话池] 淘汰前固化 {session.key}："
                            f"压缩 {result['compressed_short_term']} 条 -> "
                            f"{result['new_long_term']} 条长期记忆"
                        )
        except Exception as exc:
            log_warning(f"[会话池] 淘汰会话 {session.key} 时固化失败：{exc}")

    # ==================================================================
    # 工具方法
    # ==================================================================
    @staticmethod
    def _make_key(npc_id: str, player_id: str) -> str:
        """会话键。用 \x1f（单元分隔符）连接，避免 id 里含冒号时产生歧义。"""
        return f"{npc_id}\x1f{player_id}"

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)

    def __contains__(self, key: str) -> bool:
        with self._lock:
            return key in self._sessions
