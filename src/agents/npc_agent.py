"""
NPC 对话 Agent：把「人设 + 记忆 + 大模型」串成一轮完整对话

====================================================================
一轮对话的完整流程（本项目的主干逻辑，答辩时照这条线讲）
====================================================================
    玩家消息
        │
        ├─(1) 轮次 +1，取得当前是第几轮
        │
        ├─(2) 检索记忆 ── MemoryManager.retrieve_memories(玩家消息)
        │        └─ TF-IDF 打分 → 排序 → 返回最相关的 N 条（含短期 + 长期）
        │
        ├─(3) 取玩家画像 ── MemoryManager.get_profile()
        │
        ├─(4) 重建 system prompt ── 人设 + 画像 + 记忆 + 扮演规则
        │
        ├─(5) 裁剪对话历史（框架不会自动裁，见下方说明）
        │
        ├─(6) 调用大模型 ── SimpleAgent.run()
        │        └─ 失败/空回复 → 人设化兜底台词，绝不给玩家看报错
        │
        ├─(7) 写回记忆 ── 玩家这句 + NPC 这句，成对写入短期记忆
        │        └─ 顺手做过期清理与容量控制
        │
        └─(8) 判断是否触发记忆固化 ── 达到轮次阈值就做「短期 → 长期摘要」
        │
    NPC 回复

====================================================================
一个必须处理的框架坑：对话历史不会自动裁剪
====================================================================
框架的 `Config.max_history_length` 名字看起来像是「最多保留多少条历史」，
但核对源码后发现它**并未被传给 HistoryManager**；真正生效的只有
`min_retain_rounds` 和 `compression_threshold`，也就是要等历史累积到
上下文窗口的 80%（约 10 万 token）才会触发压缩。

对聊天机器人来说这太晚了：聊上几十轮之后，每一轮都要把全部历史
重新发给大模型，延迟和费用线性上涨。所以本类的 `_trim_history()`
在每轮调用前主动把历史裁到最近若干轮，等效实现了
「max_history_length」应有的语义。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from hello_agents import SimpleAgent
from hello_agents.core.config import Config

from src.agents.memory_manager import MemoryItem, MemoryManager
from src.agents.prompt_builder import build_system_prompt, fallback_reply
from src.agents.summarizer import MemorySummarizer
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


# ===========================================================================
# 框架配置：关掉所有会写盘 / 发额外请求的默认开关
# ===========================================================================
def build_safe_config() -> Config:
    """构造一个"干净"的框架 Config。

    为什么必须这么做：hello-agents 1.0.0 的 Config 有一大批默认开启的开关，
    每创建一个 Agent 实例就会在项目里拉出 memory/traces、memory/sessions、
    memory/todos、memory/devlogs 等一堆目录，并且可能自动往工具注册表里
    塞内置工具。对本项目来说这些全是噪音，因此逐项关掉。

    tool_output_dir 也必须显式指定：`Agent.__init__` 内部会无条件执行
    `os.makedirs(self.output_dir)`，而它的默认值是相对路径 "tool-output"，
    不指定的话会在**启动服务时的工作目录**下凭空多出一个 tool-output 目录。
    """
    return Config(
        # ---- 全部关闭 ----
        trace_enabled=False,          # 不写 memory/traces
        session_enabled=False,        # 不写 memory/sessions
        skills_enabled=False,         # 不加载 skills 目录
        todowrite_enabled=False,      # 不注册 TodoWrite 内置工具
        devlog_enabled=False,         # 不注册 DevLog 内置工具
        subagent_enabled=False,       # 不启用子代理机制
        auto_save_enabled=False,      # 不自动保存会话
        stream_enabled=False,         # 不用流式（本项目走同步接口）
        enable_smart_compression=False,  # 不用框架的智能压缩（我们自己裁剪历史）
        debug=False,
        # ---- 收进项目目录 ----
        tool_output_dir=str(settings.OUTPUTS_DIR / "tool-output"),
        # ---- 保留一个合理的上限（虽然实测不生效，仍按语义填上）----
        max_history_length=20,
    )


# ===========================================================================
# 单轮对话结果
# ===========================================================================
@dataclass
class ChatResult:
    """一轮对话的完整结果。

    除了给玩家看的 reply，还带回了一批**可观测字段**（用了哪些记忆、
    检索耗时、是否降级），这些既用于接口返回，也是写论文时做实验数据的来源。
    """

    reply: str
    npc_id: str
    npc_name: str
    player_id: str
    turn: int = 0

    # 本轮被检索命中的记忆（含打分明细），供调试接口与论文实验使用
    memories_used: List[MemoryItem] = field(default_factory=list)
    # 当前玩家画像
    profile: Dict[str, str] = field(default_factory=dict)

    # 耗时（毫秒）
    retrieval_ms: int = 0
    generation_ms: int = 0
    total_ms: int = 0

    # 记忆统计快照
    working_count: int = 0
    episodic_count: int = 0

    # 状态位
    mock: bool = False                       # 是否走了本地模拟模型
    error: Optional[str] = None              # 出错时的机器码，如 "llm_error"

    def to_response_dict(self) -> Dict[str, Any]:
        """转成接口响应字典（网页前端消费的格式）"""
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
            "mock": self.mock,
            "error": self.error,
        }


# ===========================================================================
# NPC Agent
# ===========================================================================
class NPCAgent:
    """一个「NPC × 玩家」会话的对话 Agent。

    为什么不直接全局共用一个 Agent？
        因为 SimpleAgent 内部持有可变的对话历史（_history）和 system_prompt。
        如果两个玩家共用同一个实例，他们的对话会串在一起，历史互相污染；
        而且 system_prompt 每轮都要注入"当前玩家的记忆"，共用会导致
        A 的记忆出现在 B 的对话里——直接违反本项目的记忆隔离要求。
        所以会话池（agent_pool.py）会为每个 (npc_id, player_id) 单独建一个。

    生命周期：
        agent = NPCAgent(character, llm, memory)
        result = agent.chat("你好")      # 可以反复调用，内部自动累积历史
    """

    def __init__(
        self,
        character: Character,
        llm: Any,
        memory: MemoryManager,
        framework_config: Optional[Config] = None,
        tool_registry: Any = None,
        enable_tool_calling: bool = False,
        consolidate_every_n_turns: Optional[int] = None,
        keep_history_turns: int = 6,
        retrieval_limit: Optional[int] = None,
        enable_consolidation: bool = True,
    ):
        """
        Args:
            character: NPC 人设
            llm: 大模型（HelloAgentsLLM 或 MockLLM）
            memory: 该会话专属的记忆管理器（已绑定 player_id + npc_id）
            framework_config: 框架 Config，默认用 build_safe_config()
            tool_registry: 工具注册表；不传则 NPC 是纯对话模式
            enable_tool_calling: 是否允许 NPC 主动调用工具（记忆检索、查时间）
            consolidate_every_n_turns: 每多少轮触发一次记忆固化
            keep_history_turns: 每次调用前保留最近多少轮对话历史
            retrieval_limit: 每轮检索多少条记忆
            enable_consolidation: 关掉可让测试只验证检索、不触发固化
        """
        self.character = character
        self.llm = llm
        self.memory = memory
        self.enable_tool_calling = enable_tool_calling and tool_registry is not None
        self.keep_history_turns = max(1, keep_history_turns)
        self.retrieval_limit = retrieval_limit or settings.RETRIEVAL_LIMIT
        self.enable_consolidation = enable_consolidation
        self.consolidate_every_n_turns = (
            consolidate_every_n_turns or settings.CONSOLIDATE_EVERY_N_TURNS
        )

        # 记忆管理器需要知道"每多少轮固化一次"
        self.memory.set_consolidate_interval(self.consolidate_every_n_turns)

        # 给记忆管理器装上基于大模型的摘要器。
        # 装上之后，consolidate() 会优先走 LLM 摘要；即使摘要失败，
        # 记忆管理器内部也会自动降级为规则摘要，不会中断对话。
        self.memory.summarizer = MemorySummarizer(
            llm=llm, character=character, player_id=memory.player_id
        )

        # ---- 复用框架的 SimpleAgent，不重写对话逻辑 ----
        self.agent = SimpleAgent(
            name=f"npc_{character.npc_id}",
            llm=llm,
            system_prompt=build_system_prompt(character),  # 先给一份无人设记忆的基础版
            config=framework_config or build_safe_config(),
            tool_registry=tool_registry,
            enable_tool_calling=self.enable_tool_calling,
            max_tool_iterations=3,
        )

        # 统计
        self.turn_count = 0
        self._last_consolidate_result: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 主流程
    # ------------------------------------------------------------------
    def chat(self, message: str) -> ChatResult:
        """处理一轮完整对话：检索记忆 → 生成回复 → 写回记忆 → 判断固化。

        Args:
            message: 玩家这一轮说的话

        Returns:
            ChatResult（含回复内容、命中的记忆、耗时等）
        """
        message = (message or "").strip()
        started = time.perf_counter()

        log_dialogue_start(
            self.character.npc_id, self.character.name, self.memory.player_id, message
        )

        # ---- (1) 轮次 +1 ----
        self.turn_count = self.memory.begin_turn()

        # ---- (2) 检索记忆 ----
        t_retrieval = time.perf_counter()
        memories = self.memory.retrieve_memories(message, limit=self.retrieval_limit)
        retrieval_ms = int((time.perf_counter() - t_retrieval) * 1000)
        log_memory_retrieval(self.character.npc_id, memories)

        # ---- (3) 玩家画像 ----
        profile = self.memory.get_profile()
        log_profile(self.memory.player_id, profile)

        # ---- (4) 重建 system prompt ----
        # 这是"NPC 能记住事"的关键一步：把人设、画像、检索到的记忆
        # 拼进系统提示词，模型才能在这一轮的回答里自然地引用往事。
        self.agent.system_prompt = build_system_prompt(
            character=self.character,
            memory_text=self.memory.format_context(memories),
            profile_text=self.memory.format_profile(),
            turn=self.turn_count,
        )

        # ---- (5) 裁剪历史 ----
        self._trim_history()

        # ---- (6) 调用大模型 ----
        log_generating_response()
        t_generation = time.perf_counter()
        reply, error_code = self._generate(message)
        generation_ms = int((time.perf_counter() - t_generation) * 1000)

        log_npc_response(
            self.character.name,
            reply,
            latency_ms=generation_ms,
            mock=bool(getattr(self.llm, "model", "") == "mock-llm"),
        )

        # ---- (7) 写回记忆 ----
        # 注意：即使大模型调用失败，也要把玩家这句话记下来，
        # 否则玩家的输入就丢了，下一轮追问时会显得 NPC "什么都没听见"。
        self.memory.add_exchange(message, reply, turn=self.turn_count)
        self.memory.run_maintenance()  # 顺手做 TTL 过期清理与低价值记忆遗忘

        # ---- (8) 判断记忆固化 ----
        if self.enable_consolidation and self.memory.should_consolidate(
            self.consolidate_every_n_turns
        ):
            self._last_consolidate_result = self.memory.consolidate()

        stats = self.memory.get_memory_stats()
        log_memory_saved(
            self.character.npc_id, stats["working_count"], stats["episodic_count"]
        )
        log_dialogue_end()

        total_ms = int((time.perf_counter() - started) * 1000)
        return ChatResult(
            reply=reply,
            npc_id=self.character.npc_id,
            npc_name=self.character.name,
            player_id=self.memory.player_id,
            turn=self.turn_count,
            memories_used=memories,
            profile=profile,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            total_ms=total_ms,
            working_count=stats["working_count"],
            episodic_count=stats["episodic_count"],
            mock=bool(getattr(self.llm, "model", "") == "mock-llm"),
            error=error_code,
        )

    # ------------------------------------------------------------------
    # 内部：调用大模型
    # ------------------------------------------------------------------
    def _generate(self, message: str) -> tuple:
        """调用大模型生成回复，返回 (回复文本, 错误码)。

        即使出问题也必须返回一句人设内的台词——玩家永远不该看到异常。
        """
        try:
            reply = self.agent.run(message)
        except Exception as exc:
            log_error(f"[{self.character.npc_id}] 大模型调用异常：{exc}", exc)
            return fallback_reply(self.character), "llm_error"

        reply = (reply or "").strip()
        if not reply:
            # 框架在工具迭代超限、或 LLM 抛异常时，run() 会返回空字符串
            log_error(f"[{self.character.npc_id}] 大模型返回空内容，使用兜底台词")
            return fallback_reply(self.character), "empty_response"

        return reply, None

    # ------------------------------------------------------------------
    # 内部：裁剪对话历史
    # ------------------------------------------------------------------
    def _trim_history(self) -> None:
        """把对话历史裁到最近 keep_history_turns 轮。

        实现方式：找到最近 N 个 user 消息中最早的那个的下标，
        从它开始截断，然后清空历史并重新灌入保留的部分。

        为什么用 clear + 重新 add 而不是直接改内部列表：
            框架的 `_history_token_count` 是增量累加的，直接改列表会让
            计数与实际内容不一致；而 `clear_history()` 会把计数归零，
            随后的 `add_message()` 会重新累加，保证计数始终准确。
        """
        try:
            history = self.agent.get_history()
        except Exception:
            return  # 拿不到历史就跳过，不影响对话

        user_positions = [
            i for i, msg in enumerate(history) if getattr(msg, "role", "") == "user"
        ]
        if len(user_positions) <= self.keep_history_turns:
            return  # 还没到需要裁剪的长度

        # 保留最近 keep_history_turns 轮（从倒数第 N 个 user 消息开始）
        cut_index = user_positions[-self.keep_history_turns]
        kept = list(history[cut_index:])

        self.agent.clear_history()
        for msg in kept:
            self.agent.add_message(msg)

    # ------------------------------------------------------------------
    # 辅助方法
    # ------------------------------------------------------------------
    def reset(self) -> int:
        """清空这个会话的历史与记忆（测试用例之间隔离用），返回删掉的记忆条数。

        两件事都要做，缺一不可：
          1. 清 Agent 的历史 —— 历史在内存里，不清的话 NPC 依然"记得"刚聊过什么；
          2. 清数据库的记忆 —— 否则下一轮检索又会把旧记忆捞回来。
        """
        try:
            self.agent.clear_history()
        except Exception:
            pass
        removed = self.memory.reset_scope()
        self.turn_count = 0
        log_info(
            f"[重置] 已清空 {self.character.name} <- {self.memory.player_id}："
            f"{removed} 条记忆 + 对话历史"
        )
        return removed

    def warmup(self) -> bool:
        """预热：发一次极短的请求，提前暴露 API Key / 网络 / 模型名配置错误。

        在服务启动时调用，能把"用户第一次对话才发现 Key 填错了"变成
        "启动日志里就有提示"。
        """
        try:
            response = self.llm.invoke(
                [{"role": "user", "content": "ping"}], max_tokens=2
            )
            return bool(getattr(response, "content", "") is not None)
        except Exception as exc:
            log_error(f"[预热] 大模型连通性检查失败：{exc}")
            return False

    def last_consolidate_result(self) -> Dict[str, Any]:
        """最近一次记忆固化的结果（演示用：展示短期记忆如何变成长期记忆）"""
        return self._last_consolidate_result

    @property
    def history_length(self) -> int:
        """当前对话历史条数（用于验证裁剪是否生效）"""
        try:
            return len(self.agent.get_history())
        except Exception:
            return 0

    def __repr__(self) -> str:
        return (
            f"NPCAgent(npc={self.character.npc_id}, "
            f"player={self.memory.player_id}, turns={self.turn_count})"
        )
