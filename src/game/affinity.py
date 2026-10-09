"""
好感度系统

====================================================================
三条规则
====================================================================
1. **取值范围 0~100**，新玩家与任何 NPC 的初始好感度是 50（中立）。

2. **分三档**（严格按需求文档的配色口径）：
       0 - 30   冷淡 / 敌视   → 红
      31 - 60   中立         → 黄
      61 - 100  友好 / 信任   → 古铜金

3. **判定结果决定增减**：事情办得越漂亮，对方越待见你。

====================================================================
★ 好感度是怎么变成 NPC 台词的（本文件最要紧的一段）
====================================================================
好感度本身只是数据库里的一个数字，NPC 是看不见的。让它影响台词的办法是：
**把当前档位翻译成一句人话，写进记忆系统的「玩家画像」层**。

  本模块 apply_outcome() 检测到档位变化
        ↓
  MemoryStore.upsert_profile_facts()      ← 记忆系统的现成方法，零改动
        ↓
  MemoryManager.format_profile()          ← 现成方法，渲染成「- 键：值」
        ↓
  npc_agent 把它填进 system prompt 的【玩家画像】段   ← 现成流程，零改动
        ↓
  大模型看到「你与玩家的关系：友好（信任）——你把这个人当自己人……」
        ↓
  台词自然变热 / 变冷

**所以 prompt_builder.py 和 npc_agent.py 一行都没改。**
这不是绕路，而是这个项目原本就有的一层抽象正好合适：
「玩家画像」本来就是「NPC 眼中的这个玩家是谁」，而关系亲疏正是其中一项。

只在**档位真的变了**的时候才写盘（不是每次判定都写）：
一来减少无谓的写库，二来画像层里那条事实的语义是"当前关系"，
反复写入同样的值没有意义。
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from src.game.dice import OUTCOME_LABELS

# 玩家画像里承载关系状态的键名。
# 刻意起得具体，避免与大模型在记忆固化时抽取的玩家事实（姓名、职业、偏好…）撞名
# 而被覆盖 —— 那些是「关于玩家的事实」，这条是「NPC 对玩家的态度」，不是一类东西。
RELATION_FACT_KEY = "你与玩家的关系"


# ===========================================================================
# 分档表
# ===========================================================================
# (下限, 上限, 档位码, 中文档位, 前端配色键, 给大模型看的态度描述)
#
# 「给大模型看的态度描述」是这套设计的关键产物：它不是写给人看的注释，
# 而是**要真正进入 system prompt 的正文**，所以措辞是写给"扮演这个 NPC 的模型"的，
# 用第二人称，并且明确给出语气指引（肯不肯多说、愿不愿意帮忙）。
AFFINITY_LEVELS = [
    (
        0, 30, "low", "冷淡", "red",
        "冷淡（提防）——你对这个人有戒心，回答简短、话里带刺，"
        "不肯多说，也不会主动帮忙。",
    ),
    (
        31, 60, "mid", "中立", "yellow",
        "中立（观望）——你对这个人还有保留，客气但不交心，"
        "闲话可以聊，要紧的事不碰。",
    ),
    (
        61, 100, "high", "友好", "bronze",
        "友好（信任）——你把这个人当成自己人，语气热络，"
        "愿意主动多说两句，也能透露要紧的事。",
    ),
]

# 判定档位 → 好感度增减。做得越好加得越多；失败扣分，大失败扣得最多。
#
# 正负仍然不对称（成功 +3~+8，失败 -1~-2），保留"经营关系不容易、
# 破坏却很快"的手感，但**扣分不能太重**。
#
# ★ 这里踩过一个坑，数值是实测调出来的，别随手改回去：
#   最初失败 -2、大失败 -5 时，四种行动的**好感度期望变化全是负的**
#   （打探 -0.25 / 说服 -1.24 / 侦查 -0.74 / 交易 -0.24 每次），
#   原因是「大失败」的判定区间本来就宽（合计 < DC-4 或骰出 1，
#   DC12 时即 D20 掷出 1~7，占 35%），再配上 -5 的重罚，
#   玩家从初始 50 分正常游玩只会一路滑到冷淡档（0-30）。
#   而线索与任务里多处门槛要求 ≥61，结果就是"友好档"永远到不了 ——
#   本该展示"好感度改变 NPC 语气"的功能，实战里只会展示出冷淡那一档。
#   改成 -1 / -2 后期望变化回到 +1.00 / +0.30 / +0.75 / +1.00，
#   关系能随游玩缓慢积累，不对称感也还在。
OUTCOME_DELTA: Dict[str, int] = {
    "critical_success": 8,
    "great_success": 5,
    "success": 3,
    "fail": -1,
    "critical_fail": -2,
}


def level_of(value: int) -> Dict[str, Any]:
    """好感度数值 → 档位信息。越界值先夹紧，保证任何输入都有确定的档位。"""
    v = max(0, min(100, int(value)))
    for lo, hi, code, label, color, attitude in AFFINITY_LEVELS:
        if lo <= v <= hi:
            return {
                "value": v,
                "level": code,
                "label": label,
                "color": color,
                "attitude": attitude,
                "range": [lo, hi],
            }
    # 理论上到不了这里（上表已覆盖 0~100），兜个底避免返回 None
    return {
        "value": v, "level": "mid", "label": "中立", "color": "yellow",
        "attitude": AFFINITY_LEVELS[1][5], "range": [31, 60],
    }


def delta_for(outcome: str) -> int:
    """判定档位 → 好感度增减值"""
    return OUTCOME_DELTA.get(outcome, 0)


def describe_outcome_delta(outcome: str) -> str:
    """给人看的一句话说明（接口返回与日志用）"""
    d = delta_for(outcome)
    label = OUTCOME_LABELS.get(outcome, outcome)
    if d > 0:
        return f"{label}，好感度 +{d}"
    if d < 0:
        return f"{label}，好感度 {d}"
    return f"{label}，好感度不变"


# ===========================================================================
# 应用一次判定结果
# ===========================================================================
def apply_outcome(
    player_id: str,
    npc_id: str,
    outcome: str,
    game_store: Any,
    memory_store: Optional[Any] = None,
) -> Dict[str, Any]:
    """把一次判定结果作用到好感度上，并把态度镜像进玩家画像层。

    Args:
        game_store: GameStore 实例（存数值）
        memory_store: MemoryStore 实例（写画像事实）。
                      允许传 None —— 这样在没有记忆库的场景（例如纯规则单测）里
                      好感度依然能用，只是不写画像。

    Returns:
        含 before / after / delta / level / level_changed / label / attitude 的字典，
        接口直接把它展开返回给前端。
    """
    before = game_store.get_affinity(player_id, npc_id)
    delta = delta_for(outcome)
    after = game_store.set_affinity(player_id, npc_id, before + delta)

    before_level = level_of(before)
    after_level = level_of(after)
    level_changed = before_level["level"] != after_level["level"]

    # ★ 只在档位跨越时才写画像层。写进去的这句话会直接出现在
    #   system prompt 的【玩家画像】段里，成为 NPC 拿捏语气的依据。
    if level_changed and memory_store is not None:
        try:
            memory_store.upsert_profile_facts(
                player_id,
                npc_id,
                {RELATION_FACT_KEY: after_level["attitude"]},
                confidence=0.9,  # 系统记录，比大模型抽取的画像事实更可信
            )
        except Exception:
            # 写画像失败不应该让整个判定回合失败 —— 好感度已经存下了，
            # 玩家该看到的结果一个都不少，只是这一轮 NPC 的语气暂时没跟上。
            pass

    return {
        "before": before,
        "after": after,
        "delta": delta,
        "level": after_level["level"],
        "label": after_level["label"],
        "color": after_level["color"],
        "attitude": after_level["attitude"],
        "level_changed": level_changed,
        "previous_level": before_level["level"],
        "description": describe_outcome_delta(outcome),
    }


def ensure_relation_fact(
    player_id: str, npc_id: str, game_store: Any, memory_store: Optional[Any]
) -> bool:
    """确保画像层里有一条「你与玩家的关系」。

    为什么需要这个：好感度只在**档位变化**时才写画像。如果玩家开局就掷出
    一次普通成功（50 → 53，仍是"中立"），画像层里就一直没有这条事实 ——
    NPC 也就一直不知道该怎么对待玩家。

    所以在每轮对话之前补一次：只在画像里**没有**这条键时才写入。
    这样既补上了初始状态，又不会每轮都覆盖（那会把档位变化写进去的值冲掉）。
    """
    if memory_store is None:
        return False
    try:
        profile = memory_store.get_profile(player_id, npc_id)
        if RELATION_FACT_KEY in profile:
            return False
        value = game_store.get_affinity(player_id, npc_id)
        memory_store.upsert_profile_facts(
            player_id,
            npc_id,
            {RELATION_FACT_KEY: level_of(value)["attitude"]},
            confidence=0.9,
        )
        return True
    except Exception:
        return False
