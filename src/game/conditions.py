"""
解锁条件求值器

====================================================================
为什么要有这么一层
====================================================================
「线索 / 任务目标 / 场景」的解锁条件，如果写死在 Python 里，
就成了三段各写一遍的 if-else，改一个数值都要动代码。
所以条件被抽象成一份**数据**（写在 data/*.json 里），由本模块统一求值：

  {"any": [...]}   任一满足
  {"all": [...]}   全部满足
  {"not": {...}}   取反
  叶子条件四种：
    {"type":"affinity",    "npc_id":"npc_thief", "min":61}
    {"type":"dice",        "action_type":"investigate", "min_outcome":"success", "npc_id":"npc_scholar"}
    {"type":"clue",        "clue_id":"clue_rubbing"}
    {"type":"objective",   "quest_id":"quest_main", "objective_id":"obj_3"}

好处是「加一条线索」变成改 JSON，不用碰代码；
而且答辩时可以直接说「解锁规则是数据驱动的」。

====================================================================
一个要点：条件求值必须无副作用
====================================================================
本模块只负责「判断」，「写库」由 quests.py 负责。
混在一起会让递归求值（线索 A 依赖线索 B）变得极难推理 ——
因为"求值过程"本身会改状态。
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Set

from src.game.dice import meets_min_outcome
from src.utils.logger import log_warning

# 递归求值的深度上限。数据里理论上不该出现环（线索 A 要 B、B 又要 A），
# 但条件来自 JSON，是人写的，写错完全可能。与其栈溢出崩掉整个接口，
# 不如在环上停下并返回 False。
_MAX_DEPTH = 12


class EvalContext:
    """求值上下文：把「查状态」的几种能力包成方法，供 evaluate() 使用。

    - 好感度、判定历史、已有线索 都直接查 GameStore；
    - 「某任务目标是否完成」需要回调 quests.py（因为那本身又要走一遍条件求值），
      所以用 objective_resolver 注入，避免 conditions.py 反向依赖 quests.py 造成循环 import。
    """

    def __init__(
        self,
        player_id: str,
        game_store: Any,
        unlocked_clues: Optional[Set[str]] = None,
        objective_resolver: Optional[Callable[[str, str], bool]] = None,
        default_affinity: int = 50,
        _visiting: Optional[Set[str]] = None,
        _depth: int = 0,
    ):
        self.player_id = player_id
        self.game_store = game_store
        self.unlocked_clues = set(unlocked_clues or ())
        self.objective_resolver = objective_resolver
        self.default_affinity = default_affinity
        self._visiting = _visiting if _visiting is not None else set()
        self._depth = _depth

    # ---------- 三种查询能力 ----------
    def affinity(self, npc_id: str) -> int:
        if not npc_id:
            return self.default_affinity
        return self.game_store.get_affinity(self.player_id, npc_id, self.default_affinity)

    def has_clue(self, clue_id: str) -> bool:
        return clue_id in self.unlocked_clues

    def outcomes(self, npc_id: Optional[str], action_type: Optional[str]):
        return self.game_store.best_outcome(self.player_id, npc_id, action_type)

    def objective_done(self, quest_id: str, objective_id: str) -> bool:
        key = f"{quest_id}::{objective_id}"
        if self.objective_resolver is None:
            return False
        # 环检测：正在求值的目标再被问到，直接判 False
        if key in self._visiting or self._depth >= _MAX_DEPTH:
            return False
        self._visiting.add(key)
        try:
            return bool(self.objective_resolver(quest_id, objective_id))
        finally:
            self._visiting.discard(key)

    def child(self, unlocked_clues: Optional[Set[str]] = None) -> "EvalContext":
        """派生一个共享同一份访问痕迹、深度 +1 的子上下文"""
        return EvalContext(
            player_id=self.player_id,
            game_store=self.game_store,
            unlocked_clues=self.unlocked_clues if unlocked_clues is None else unlocked_clues,
            objective_resolver=self.objective_resolver,
            default_affinity=self.default_affinity,
            _visiting=self._visiting,
            _depth=self._depth + 1,
        )


def evaluate(cond: Optional[Dict[str, Any]], ctx: EvalContext) -> bool:
    """求值一个条件。cond 为空/None 视为「无限制」，返回 True。

    任何结构错误的写法都返回 False 并打一条 warning，而不是抛异常 ——
    data/*.json 是人手改的，一个拼错的 key 不该让整个状态接口 500。
    """
    if not cond:
        return True
    if not isinstance(cond, dict):
        log_warning(f"[条件] 不是对象，已按不满足处理：{cond!r}")
        return False

    if ctx._depth >= _MAX_DEPTH:
        return False

    # ---- 组合条件 ----
    if "any" in cond:
        items = cond["any"] or []
        return any(evaluate(sub, ctx.child()) for sub in items)
    if "all" in cond:
        items = cond["all"] or []
        return all(evaluate(sub, ctx.child()) for sub in items)
    if "not" in cond:
        return not evaluate(cond["not"], ctx.child())

    # ---- 叶子条件 ----
    ctype = cond.get("type")

    if ctype == "affinity":
        need = int(cond.get("min", 0))
        return ctx.affinity(str(cond.get("npc_id", ""))) >= need

    if ctype == "dice":
        npc_id = cond.get("npc_id") or None
        action_type = cond.get("action_type") or None
        min_outcome = cond.get("min_outcome")
        # 只要历史上**有一次**达到该档位就算满足（best_outcome 返回全部历史档位）
        return any(
            meets_min_outcome(o, min_outcome)
            for o in ctx.outcomes(npc_id, action_type)
        )

    if ctype == "clue":
        return ctx.has_clue(str(cond.get("clue_id", "")))

    if ctype == "objective":
        return ctx.objective_done(
            str(cond.get("quest_id", "")), str(cond.get("objective_id", ""))
        )

    log_warning(f"[条件] 未知的条件类型 {ctype!r}，已按不满足处理")
    return False


# ===========================================================================
# 条件体检（lint）
# ===========================================================================
def lint_condition(
    cond: Optional[Dict[str, Any]], where: str, default_affinity: int = 50
) -> List[str]:
    """检查条件里有没有「不报错、但等于没写」的写法，返回警告文本列表。

    ★ 为什么需要这个：本模块开发时真踩过一次 —— 有条线索写成
      {"type":"affinity","min":31}，看着像个门槛，其实**新玩家初始好感度就是 50**，
      一开局就满足，线索直接白送。这种 bug 不抛异常、不报错，
      只有在跑测试看到「新玩家不该有线索」失败时才会暴露。

      条件写在 JSON 里、是人手改的，靠人眼审查迟早会漏。所以这里做一次静态体检，
      在加载配置时就把它变成一条明确的日志警告。

    目前只查一种：好感度阈值 ≤ 初始好感度（等于没有门槛）。
    """
    warnings: List[str] = []
    if not isinstance(cond, dict):
        return warnings

    for key in ("any", "all"):
        for sub in cond.get(key, []) or []:
            warnings.extend(lint_condition(sub, where, default_affinity))
    if "not" in cond:
        warnings.extend(lint_condition(cond["not"], where, default_affinity))

    if cond.get("type") == "affinity":
        try:
            minimum = int(cond.get("min", 0))
        except (TypeError, ValueError):
            warnings.append(f"{where}：好感度条件的 min 不是整数（{cond.get('min')!r}）")
            return warnings
        if minimum <= default_affinity:
            warnings.append(
                f"{where}：好感度门槛 min={minimum} ≤ 初始好感度 {default_affinity}，"
                f"等于没有门槛（新玩家一开局就满足）。想真正卡住请写 61 以上。"
            )
    return warnings
