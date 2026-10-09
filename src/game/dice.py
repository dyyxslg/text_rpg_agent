"""
D20 骰子判定引擎

====================================================================
判定规则（论文里可以直接抄这段）
====================================================================
一次判定 = 掷 1 颗 20 面骰 + 修正值，与难度值（DC）比大小。

  合计 = D20 点数 + 修正值
  修正值 = 好感度修正（唯一变量）：好感度 ≥61 时 +2，≤30 时 -2，其余 0

「好感度修正」是这套规则里唯一有玩法意义的设计：它让**关系本身变成资源**。
和 NPC 处得好，同样一件事就更容易办成；把人得罪了，连问句话都费劲。
这条规则也是「好感度」与「骰子」两个系统之间唯一的耦合点，便于讲解。

判定分五档（严格按需求文档的用词）：

  D20=20                  → 极致大成功（天然大成功，不看难度）
  合计 ≥ DC+10            → 极致大成功
  合计 ≥ DC+5             → 优秀成功
  合计 ≥ DC               → 普通成功
  合计 ≥ DC-4             → 失败
  D20=1 或 其余            → 大失败（D20=1 是天然大失败，不看难度）

注意天然 1 和天然 20 的优先级最高：它们覆盖难度比较的结果。
没有这两条，一个高手去开一把简单的锁也掷不出「极致大成功」，
掷骰子的乐趣会少一大半。

====================================================================
为什么难度值由「行动类型」决定，而不是让玩家选难度
====================================================================
玩家在界面上点的是「打探情报 / 说服 / 侦查 / 交易」这类**行动**，
不是「我要挑战困难难度」。难度应该是世界的属性，不是玩家的选择 ——
所以 DC 挂在行动类型上，玩家只需要决定「做什么」。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# ===========================================================================
# 判定档位：从低到高。顺序即大小，conditions.py 靠这个顺序比较「≥ 某档」
# ===========================================================================
OUTCOME_ORDER: List[str] = [
    "critical_fail",     # 大失败
    "fail",              # 失败
    "success",           # 普通成功
    "great_success",     # 优秀成功
    "critical_success",  # 极致大成功
]

OUTCOME_LABELS: Dict[str, str] = {
    "critical_fail": "大失败",
    "fail": "失败",
    "success": "普通成功",
    "great_success": "优秀成功",
    "critical_success": "极致大成功",
}

# 判定成功与否的分界线（≥ success 才算成功）
SUCCESS_FROM_RANK = OUTCOME_ORDER.index("success")


def outcome_rank(outcome: str) -> int:
    """档位 → 序号（越大越好）。未知档位按最低处理，避免数据写错就崩。"""
    try:
        return OUTCOME_ORDER.index(outcome)
    except ValueError:
        return 0


def meets_min_outcome(outcome: str, min_outcome: Optional[str]) -> bool:
    """判断「实际档位」是否达到「要求的档位」。min_outcome 为空即不限制。"""
    if not min_outcome:
        return True
    return outcome_rank(outcome) >= outcome_rank(min_outcome)


# ===========================================================================
# 行动类型 → 技能名 + 难度值
# ===========================================================================
# key 与前端快捷行动按钮一一对应（见 static/js/actions.js）。
# 「离开」不在此表内 —— 它不是判定，是场景切换。
ACTION_PROFILES: Dict[str, Dict[str, Any]] = {
    "inquire": {
        "label": "打探情报",
        "skill": "打探",
        "dc": 12,
        "verb": "向对方打探附近的风声与传闻",
    },
    "persuade": {
        "label": "说服",
        "skill": "说服",
        "dc": 14,
        "verb": "试着说服对方，让对方答应自己的请求",
    },
    "investigate": {
        "label": "侦查",
        "skill": "侦查",
        "dc": 13,
        "verb": "仔细侦查四周，寻找被忽略的痕迹",
    },
    "trade": {
        "label": "交易",
        "skill": "交易",
        "dc": 12,
        "verb": "与对方谈一笔买卖",
    },
}

# 玩家自由输入时，用关键词猜行动类型（见 detect_action_type）。
# 顺序有意义：先匹配更具体的词，避免「说服他让我搜一下」被判成侦查。
_ACTION_KEYWORDS: List[tuple] = [
    ("persuade", ("说服", "劝", "请求", "求", "恳求", "交涉", "谈判", "讲道理", "让他", "让她")),
    ("investigate", ("侦查", "搜查", "查探", "观察", "查看", "搜索", "寻找", "翻找", "检查", "打量")),
    ("trade", ("交易", "买", "卖", "价钱", "多少钱", "银币", "铜板", "交换", "谈价", "收购")),
    ("inquire", ("打探", "打听", "问问", "询问", "消息", "传闻", "听说", "风声", "情报")),
]


def detect_action_type(text: str) -> Optional[str]:
    """从玩家的自由输入里猜行动类型；猜不出来返回 None（= 纯对话，不判定）。

    ★ 为什么猜不出来就返回 None，而不是默认给一个类型：
      玩家可能只是在打招呼或闲聊（「你好」「今天天气不错」）。
      给这种话强行套一次判定，会让掷骰变得廉价 —— 而"判定"应当是**有意图的行动**。
      所以宁可少判，不可乱判。
    """
    if not text:
        return None
    for action_type, keywords in _ACTION_KEYWORDS:
        if any(kw in text for kw in keywords):
            return action_type
    return None


# ===========================================================================
# 判定结果
# ===========================================================================
@dataclass
class DiceResult:
    """一次判定的完整结果（接口直接按字段返回给前端播动画）"""

    action_type: str
    action_label: str
    skill: str
    roll: int             # D20 点数
    modifier: int         # 修正值（= 好感度修正）
    total: int            # roll + modifier
    dc: int               # 难度值
    outcome: str          # 档位机器码
    outcome_label: str    # 档位中文
    margin: int           # total - dc，正数=超出难度多少
    success: bool
    affinity_modifier: int = 0   # 修正值里来自好感度的那部分（等于 modifier）
    is_natural_20: bool = False
    is_natural_1: bool = False
    note: str = ""        # 一句人话解释，便于日志与排查

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action_type": self.action_type,
            "action_label": self.action_label,
            "skill": self.skill,
            "roll": self.roll,
            "modifier": self.modifier,
            "total": self.total,
            "dc": self.dc,
            "outcome": self.outcome,
            "outcome_label": self.outcome_label,
            "margin": self.margin,
            "success": self.success,
            "is_natural_20": self.is_natural_20,
            "is_natural_1": self.is_natural_1,
            "note": self.note,
        }


class DiceEngine:
    """掷骰引擎。

    rng 可注入是为了**测试可复现**：单元测试里传 `random.Random(42)`，
    就能断言「同样的种子一定得到同样的点数」，
    否则涉及随机数的功能根本没法写测试。
    """

    def __init__(self, rng: Optional[random.Random] = None):
        self.rng = rng or random.Random()

    @staticmethod
    def affinity_modifier(affinity_value: int) -> int:
        """好感度 → 修正值。这是好感度与骰子之间唯一的耦合点。"""
        if affinity_value >= 61:
            return 2      # 友好/信任：对方愿意配合
        if affinity_value <= 30:
            return -2     # 冷淡/敌视：对方处处不配合
        return 0          # 中立

    def roll(self, action_type: str, affinity_value: int = 50) -> DiceResult:
        """执行一次判定。

        action_type 不在 ACTION_PROFILES 里时，按「打探情报」的难度兜底 ——
        宁可给个合理默认，也不要因为前端传了个没见过的类型就 500。
        """
        profile = ACTION_PROFILES.get(action_type) or ACTION_PROFILES["inquire"]

        roll = self.rng.randint(1, 20)
        modifier = self.affinity_modifier(affinity_value)
        total = roll + modifier
        dc = int(profile["dc"])

        outcome = self._judge(roll, total, dc)
        margin = total - dc

        note = (
            f"D20={roll}，好感度修正{modifier:+d}，合计{total} 对抗 难度{dc} "
            f"→ {OUTCOME_LABELS[outcome]}"
        )

        return DiceResult(
            action_type=action_type if action_type in ACTION_PROFILES else "inquire",
            action_label=str(profile["label"]),
            skill=str(profile["skill"]),
            roll=roll,
            modifier=modifier,
            total=total,
            dc=dc,
            outcome=outcome,
            outcome_label=OUTCOME_LABELS[outcome],
            margin=margin,
            success=outcome_rank(outcome) >= SUCCESS_FROM_RANK,
            affinity_modifier=modifier,
            is_natural_20=(roll == 20),
            is_natural_1=(roll == 1),
            note=note,
        )

    @staticmethod
    def _judge(roll: int, total: int, dc: int) -> str:
        """按上面的规则表判档位。天然 1/20 优先，其次看超出难度多少。"""
        if roll == 20:
            return "critical_success"
        if roll == 1:
            return "critical_fail"
        if total >= dc + 10:
            return "critical_success"
        if total >= dc + 5:
            return "great_success"
        if total >= dc:
            return "success"
        if total >= dc - 4:
            return "fail"
        return "critical_fail"
