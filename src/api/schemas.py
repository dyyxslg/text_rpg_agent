"""
接口数据模型（Pydantic）

====================================================================
为什么这里用 Pydantic，而记忆管理器里用 dataclass？
====================================================================
两者各司其职：

  - **dataclass 用于内部领域对象**（MemoryItem / MemoryConfig）：
    检索时会批量构造几百个 MemoryItem，dataclass 的构造开销远低于
    Pydantic 的校验流程；而且这些对象是我们自己的数据结构，
    不需要被 Pydantic 的版本语义绑架。

  - **Pydantic 用于 API 边界**：FastAPI 需要它来做三件事，
    这三件事恰好是 Web 接口最需要的：
      1. 请求体校验（少传字段、类型写错，自动返回 422 而不是 500）
      2. 自动生成 OpenAPI 文档（/docs 页面上能直接点着测试）
      3. 响应序列化（datetime/dataclass 自动转成 JSON）

所以边界处做一次映射（MemoryItem -> MemoryItemModel）是划算的，
这也是 FastAPI 项目的通行做法。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ===========================================================================
# 对话
# ===========================================================================
class ChatRequest(BaseModel):
    """对话请求体（网页前端发过来的就是这三个字段）。

    对应需求原文：「接收玩家消息 + 角色 ID + 玩家 ID」。
    """

    player_id: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="玩家唯一标识。换一个 ID 就是另一个玩家，记忆互相隔离。",
        examples=["player_001"],
    )
    npc_id: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="NPC 编号，取值见 GET /api/npcs",
        examples=["npc_blacksmith"],
    )
    message: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="玩家说的话",
        examples=["老张，我想打一把进山打猎用的短刀。"],
    )


class MemoryItemModel(BaseModel):
    """一条记忆（接口返回用）"""

    id: str
    content: str
    memory_type: str = Field(description="working / episodic / semantic")
    importance: float = Field(description="重要性 0~1")
    timestamp: str = Field(description="ISO8601 时间")
    access_count: int = 0
    score: float = Field(default=0.0, description="本轮检索的打分（仅当轮有意义）")
    score_detail: Dict[str, float] = Field(
        default_factory=dict,
        description="打分明细：vector_score / keyword_score / time_decay / importance_weight",
    )
    metadata: Dict[str, Any] = Field(default_factory=dict)


class LatencyModel(BaseModel):
    """耗时分解（单位毫秒），用于性能分析与论文实验数据"""

    retrieval: int = 0
    generation: int = 0
    total: int = 0


class UsageModel(BaseModel):
    """本轮 token 用量。"""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ToolTraceModel(BaseModel):
    """一次工具调用轨迹（模型调了什么、参数是什么、结果状态）。"""

    name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    status: str = "success"
    text: str = ""
    error: Optional[str] = None


class GuardModel(BaseModel):
    """护栏命中情况。"""

    blocked: bool = False
    risk: float = 0.0
    reasons: List[str] = Field(default_factory=list)
    sanitized: bool = False


class ChatResponse(BaseModel):
    """对话响应体"""

    reply: str = Field(description="NPC 的回复（网页前端直接展示这段文字）")
    npc_id: str
    npc_name: str
    player_id: str
    turn: int = Field(description="这是该玩家与该 NPC 的第几轮对话")

    memories_used: List[MemoryItemModel] = Field(
        default_factory=list, description="本轮被召回的往事（体现「NPC 有记忆」）"
    )
    profile: Dict[str, str] = Field(
        default_factory=dict, description="NPC 眼中的玩家画像"
    )

    working_count: int = Field(default=0, description="当前短期记忆条数")
    episodic_count: int = Field(default=0, description="当前长期记忆条数")
    latency_ms: LatencyModel = Field(default_factory=LatencyModel)

    usage: UsageModel = Field(default_factory=UsageModel, description="本轮 token 用量")
    cost_cny: float = Field(default=0.0, description="本轮估算成本（按 .env 单价）")
    tool_trace: List[ToolTraceModel] = Field(
        default_factory=list, description="本轮模型发起的工具调用轨迹"
    )
    guard: GuardModel = Field(default_factory=GuardModel, description="护栏命中情况")
    retrieval_mode: str = Field(default="tfidf", description="本轮实际生效的检索模式")
    model: str = Field(default="", description="实际响应模型名")

    mock: bool = Field(default=False, description="是否使用了本地模拟模型（LLM_MOCK 模式）")
    error: Optional[str] = Field(default=None, description="出错时的机器码，正常为 null")


# ===========================================================================
# NPC 人设
# ===========================================================================
class NPCBrief(BaseModel):
    """NPC 列表项"""

    npc_id: str
    name: str
    title: str = ""
    location: str = ""
    greeting: str = ""


class NPCListResponse(BaseModel):
    total: int
    npcs: List[NPCBrief]


class NPCDetail(BaseModel):
    """NPC 详情（把人设里的字段都返回，便于论文截图与调试）"""

    npc_id: str
    name: str
    title: str = ""
    personality: str = ""
    background: str = ""
    expertise: str = ""
    speech_style: str = ""
    hobbies: str = ""
    location: str = ""
    activity: str = ""
    greeting: str = ""
    reply_length_hint: str = ""
    speech_examples: List[Dict[str, str]] = Field(default_factory=list)


# ===========================================================================
# 记忆管理
# ===========================================================================
class MemoryListResponse(BaseModel):
    """某个 (NPC, 玩家) 的记忆列表"""

    npc_id: str
    player_id: str
    total: int
    working_count: int = 0
    episodic_count: int = 0
    profile: Dict[str, str] = Field(default_factory=dict)
    items: List[MemoryItemModel] = Field(default_factory=list)


class MemoryQueryResponse(BaseModel):
    """按关键词检索记忆的结果（演示检索效果用）"""

    npc_id: str
    player_id: str
    query: str
    total: int
    items: List[MemoryItemModel] = Field(default_factory=list)


class MemoryStatsResponse(BaseModel):
    """记忆系统统计"""

    npc_id: Optional[str] = None
    player_id: Optional[str] = None

    # 单作用域统计（指定了 npc_id + player_id 时填充）
    working_count: int = 0
    episodic_count: int = 0
    profile_fact_count: int = 0
    turn_count: int = 0
    last_consolidated_turn: int = 0

    # 全局统计
    global_total: int = 0
    global_by_type: Dict[str, int] = Field(default_factory=dict)
    global_by_npc: Dict[str, int] = Field(default_factory=dict)
    scope_count: int = 0
    db_path: str = ""

    # 会话池统计
    session_pool: Dict[str, Any] = Field(default_factory=dict)


class ConsolidateResponse(BaseModel):
    """手动触发记忆固化的结果（答辩演示：当场看短期记忆变长期记忆）"""

    npc_id: str
    player_id: str
    consolidated: bool
    compressed_short_term: int = Field(default=0, description="被压缩掉的短期记忆条数")
    new_long_term: int = Field(default=0, description="新生成的长期记忆条数")
    profile_facts: int = Field(default=0, description="更新的玩家画像事实条数")
    used_llm: bool = Field(default=False, description="摘要是否由大模型生成（false 表示走了规则降级）")
    reason: str = Field(default="", description="未固化时的原因说明")


class ResetResponse(BaseModel):
    """清空记忆的结果"""

    npc_id: str
    player_id: str
    memory_type: Optional[str] = None
    removed: int = Field(description="删除的记忆条数")
    message: str = ""


# ===========================================================================
# 健康检查
# ===========================================================================
class HealthResponse(BaseModel):
    """健康检查响应。

    除了 status，还顺带暴露「跑的是哪套配置」——排查问题时看一眼就够，
    不需要再登录服务器读 .env。
    """

    status: str = "ok"
    version: str
    model: str
    mock_mode: bool = False
    # 启动时那次大模型连通性检查的结果：
    # None = 未检查（模拟模式 / 尚未启动完成），True = 通过，False = 失败。
    # 客户端据此区分"真的能对话"和"服务活着但模型不可用"。
    llm_ok: Optional[bool] = None
    # 检查失败的原因说明（人话版，直接可以显示给用户看）
    llm_error: str = ""
    db_ok: bool = False
    db_path: str = ""
    npc_count: int = 0
    memory_total: int = 0
    active_sessions: int = 0
    tool_calling: bool = False
    retrieval_mode: str = "tfidf"
    embedding_backend: str = "auto"
    vector_total: int = 0
    guardrails: bool = True
