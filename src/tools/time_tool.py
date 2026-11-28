"""时间工具：让 NPC 知道「现在是什么时候」。

====================================================================
为什么 RPG 里的 NPC 需要知道时间？
====================================================================
玩家会说「天都黑了，你还开着炉子？」「我明天再来」这类话。
如果 NPC 不知道游戏内时间，就无法自然地回应 —— 这是沉浸感的一部分。

====================================================================
游戏内时间怎么来的？
====================================================================
本项目没有真正的游戏世界时钟（网页前端那边只是个对话界面），
所以用「对话轮数」来映射游戏时间：默认每 1 轮对话 = 游戏内 10 分钟，
从第 1 天早上 8 点开始。这样聊上十几轮就会自然地从"上午"走到"下午"。

映射关系集中放在 GameClock 里，改这个类就能改成别的节奏
（比如按现实时间流逝，或者由网页前端通过接口传入真实游戏时间）。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict

from src.tools.base import Tool, ToolResponse


# ===========================================================================
# 游戏内时钟
# ===========================================================================
class GameClock:
    """把「对话轮数」映射成「游戏内时刻」。"""

    # 一天的时段划分（开始小时, 名称）
    _PERIODS = (
        (5, "凌晨"),
        (8, "早上"),
        (11, "上午"),
        (13, "中午"),
        (15, "下午"),
        (18, "傍晚"),
        (20, "晚上"),
        (23, "深夜"),
    )

    def __init__(self, start_hour: float = 8.0, minutes_per_turn: int = 10):
        self.start_hour = start_hour
        self.minutes_per_turn = max(0, minutes_per_turn)

    def at_turn(self, turn: int) -> Dict[str, Any]:
        """计算第 turn 轮时的游戏内时间"""
        turn = max(1, int(turn))
        total_minutes = int(self.start_hour * 60) + (turn - 1) * self.minutes_per_turn
        day = total_minutes // (24 * 60) + 1
        minutes_in_day = total_minutes % (24 * 60)
        hour, minute = divmod(minutes_in_day, 60)

        return {
            "day": day,
            "hour": hour,
            "minute": minute,
            "period": self._period_of(hour),
            "text": f"第 {day} 天 {self._period_of(hour)}（{hour:02d}:{minute:02d}）",
        }

    def _period_of(self, hour: int) -> str:
        period = self._PERIODS[0][1]
        for start, name in self._PERIODS:
            if hour >= start:
                period = name
        return period


# ===========================================================================
# 工具
# ===========================================================================
class TimeTool(Tool):
    """查询当前时间（游戏内时间 + 现实时间）。"""

    def __init__(self, clock: GameClock, turn_getter=None):
        """
        Args:
            clock: 游戏时钟
            turn_getter: 返回「当前轮数」的可调用对象。传函数而不是数值，
                         是因为轮数每轮都在变，构造时固定会永远返回旧值。
        """
        super().__init__(
            name="check_time",
            description=(
                "查询当前的时间。当玩家问「现在几点了」「天亮了没」"
                "「过了多久了」，或者你想描述当下的光线与时辰时，调用本工具。"
            ),
            parameters=[],
        )
        self.clock = clock
        self.turn_getter = turn_getter

    def run(self, parameters: Dict[str, Any]) -> ToolResponse:
        try:
            turn = int(self.turn_getter()) if self.turn_getter else 1
        except Exception:
            turn = 1

        game_time = self.clock.at_turn(turn)
        real_time = datetime.now().strftime("%Y-%m-%d %H:%M")

        return ToolResponse.success(
            text=f"现在是{game_time['text']}。（玩家所处现实时间：{real_time}）",
            data={"game_time": game_time["text"], "turn": turn, "real_time": real_time},
        )
