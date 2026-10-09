"""
玩法的接口数据模型（Pydantic）

====================================================================
为什么这些模型不放在 src/api/schemas.py？
====================================================================
按本项目惯例，接口模型确实集中在 `src/api/schemas.py`。但玩法模块是本次
**新增**的独立模块，而「不修改原有 FastAPI 逻辑」是硬性约束 ——
把新模型塞进那个文件虽然只是追加、不算改逻辑，却会让「原有文件被改动过」
这件事变得难以自证。

所以玩法自己的模型放在玩法自己的目录里：**要证明「没动过老代码」，
最好的办法就是真的没动。** 需要新模型的只有玩法接口，隔离成本为零。

（`RollRequest` / `RollResponse` 是严格模型；`state` 与 `scenes` 两个接口的
返回结构是「以 npc_id / scene_id 为键的动态字典」，硬套一层 Pydantic 模型
只会得到一堆 Dict[str, Any]，反而看不出结构，所以它们用 Dict 声明。）
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


# ===========================================================================
# 掷骰判定
# ===========================================================================
class RollRequest(BaseModel):
    """一次行动判定请求。

    注意与 /api/chat 的区别：本接口**不调用大模型**，只跑规则，所以很快。
    前端拿到结果播完骰子动画后，再把 narration 字段发给 /api/chat，
    让 NPC 用角色口吻把这个结果讲出来。
    """

    player_id: str = Field(
        ..., min_length=1, max_length=64, description="玩家唯一标识", examples=["player_001"]
    )
    npc_id: str = Field(
        ..., min_length=1, max_length=64, description="NPC 编号", examples=["npc_tavern"]
    )
    action: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="玩家这次行动的原文（会被写进判定流水与 NPC 的记忆）",
        examples=["我试着说服马克斯放我出北门"],
    )
    action_type: Optional[str] = Field(
        default=None,
        description=(
            "行动类型，决定技能与难度值。取值：inquire（打探情报）/ persuade（说服）"
            "/ investigate（侦查）/ trade（交易）。不传则由服务端从 action 文本自动识别，"
            "识别不出来时按 inquire 兜底。"
        ),
        examples=["persuade"],
    )


class RollResponse(BaseModel):
    """一次判定的完整结果（字段足够前端把整个骰子动画播完）"""

    player_id: str
    npc_id: str
    npc_name: str = ""
    action: str
    action_type: str
    action_label: str = Field(description="行动类型中文名，如「说服」")
    skill: str = Field(description="对应技能名，如「说服」")
    action_type_source: str = Field(
        default="default",
        description="action_type 是怎么来的：explicit=前端指定 / detected=从文本识别 / default=兜底",
    )

    # ---- 骰子过程 ----
    roll: int = Field(description="D20 点数")
    modifier: int = Field(description="修正值（来自好感度：友好 +2 / 冷淡 -2）")
    total: int = Field(description="roll + modifier")
    dc: int = Field(description="难度值")
    margin: int = Field(description="total - dc")
    outcome: str = Field(description="档位机器码")
    outcome_label: str = Field(description="档位中文：大失败/失败/普通成功/优秀成功/极致大成功")
    success: bool = Field(description="是否算成功（≥ 普通成功）")
    is_natural_20: bool = False
    is_natural_1: bool = False
    note: str = Field(default="", description="一句人话的判定说明")

    # ---- 好感度变化 ----
    affinity_before: int
    affinity_after: int
    affinity_delta: int
    affinity_level: str = Field(description="low / mid / high")
    affinity_label: str = Field(description="冷淡 / 中立 / 友好")
    affinity_color: str = Field(description="前端配色键：red / yellow / bronze")
    affinity_level_changed: bool = Field(
        description="这次判定有没有让好感度跨档（跨档会改写 NPC 画像里的关系描述）"
    )
    affinity_description: str = Field(default="")

    # ---- 落库与后续 ----
    roll_id: int = Field(default=0, description="判定流水的自增 id")
    memory_written: bool = Field(
        default=False, description="这次判定是否已写进 NPC 的记忆（下次可能被 NPC 主动提起）"
    )
    narration: str = Field(
        default="",
        description="建议发给 /api/chat 的 message：把行动与判定结果合成一句话，"
        "让 NPC 知道这次判定发生了什么",
    )
