"""
任务与线索引擎

====================================================================
核心设计：一切进度都是「推导」出来的，不另存一份状态
====================================================================
新手最容易的做法是给任务存一张表：玩家做了 A 就把 obj_1 标成已完成。
但那样立刻会出现两个真相源 —— 线索表说没拿到，任务表却说这步做完了。
两处一旦不一致，就得写"对账"逻辑，麻烦且容易错。

所以这里的做法是：
  **任务的每一步「完成了没有」= 现算一次那一步的解锁条件。**
  线索解锁了，条件自然满足；条件满足了，那一步自然就算完成。
  没有第二份状态需要维护，也就不可能与线索状态矛盾。

同一个思路也用在场景解锁上（见 scenes.py）。

====================================================================
线索解锁为什么要「反复求值到不动点」
====================================================================
线索之间存在依赖：「星轨残句」要求先拿到「石柱上的刻痕」。
所以一轮遍历可能解锁了 A，而 A 又能让 B 满足 —— 得再跑一轮。
这里就一直跑到某一轮没有任何新解锁为止（叫"不动点"）。
轮数有上限兜底（线索数 + 1 轮），保证不会死循环。
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.game.affinity import level_of
from src.game.conditions import EvalContext, evaluate, lint_condition
from src.utils.config import settings
from src.utils.logger import log_info, log_warning


class QuestBook:
    """任务与线索配置的加载、求值与状态装配"""

    def __init__(
        self,
        quests_path: Optional[Path] = None,
        clues_path: Optional[Path] = None,
    ):
        data_dir = Path(settings.DATA_DIR)
        self.quests_path = Path(quests_path or (data_dir / "quests.json"))
        self.clues_path = Path(clues_path or (data_dir / "clues.json"))
        self._quests: List[Dict[str, Any]] = []
        self._clues: List[Dict[str, Any]] = []
        self._key_clue_ids: List[str] = []
        self._objective_index: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._loaded = False

    # -----------------------------------------------------------------
    # 加载
    # -----------------------------------------------------------------
    def load(self, force: bool = False) -> "QuestBook":
        if self._loaded and not force:
            return self
        self._quests = self._read_list(self.quests_path, "quests")
        self._clues = self._read_list(self.clues_path, "clues")

        raw = self._read_raw(self.clues_path)
        self._key_clue_ids = list(raw.get("key_clue_ids", []) or [])

        # 建索引：条件里的 objective 叶子要靠它找到目标定义
        self._objective_index = {}
        for quest in self._quests:
            qid = str(quest.get("quest_id", ""))
            for obj in quest.get("objectives", []) or []:
                oid = str(obj.get("objective_id", ""))
                if qid and oid:
                    self._objective_index[(qid, oid)] = obj

        self._loaded = True
        log_info(
            f"[任务] 已加载 {len(self._quests)} 条任务、"
            f"{len(self._clues)} 条线索（其中关键线索 {len(self._key_clue_ids)} 条）"
        )
        self._lint()
        return self

    def _lint(self) -> None:
        """给所有条件做一次体检，把「等于没写」的条件变成明确的日志警告。"""
        for clue in self._clues:
            cid = clue.get("clue_id", "?")
            for msg in lint_condition(clue.get("unlock"), f"线索「{clue.get('title', cid)}」"):
                log_warning(f"[任务][配置检查] {msg}")
        for quest in self._quests:
            for obj in quest.get("objectives", []) or []:
                where = f"任务「{quest.get('title', '?')}」目标「{obj.get('text', '?')}」"
                for msg in lint_condition(obj.get("unlock"), where):
                    log_warning(f"[任务][配置检查] {msg}")

    @staticmethod
    def _read_raw(path: Path) -> Dict[str, Any]:
        if not path.exists():
            log_warning(f"[任务] 找不到配置文件：{path}")
            return {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError as exc:
            log_warning(f"[任务] JSON 解析失败（{exc}）：{path}")
            return {}

    def _read_list(self, path: Path, key: str) -> List[Dict[str, Any]]:
        data = self._read_raw(path)
        items = data.get(key, []) if data else []
        return [i for i in items if isinstance(i, dict)]

    # -----------------------------------------------------------------
    # 查询
    # -----------------------------------------------------------------
    def clues(self) -> List[Dict[str, Any]]:
        self.load()
        return list(self._clues)

    def quests(self) -> List[Dict[str, Any]]:
        self.load()
        return list(self._quests)

    def key_clue_ids(self) -> List[str]:
        self.load()
        return list(self._key_clue_ids)

    def find_quest(self, quest_id: str) -> Optional[Dict[str, Any]]:
        self.load()
        for q in self._quests:
            if q.get("quest_id") == quest_id:
                return q
        return None

    def find_objective(self, quest_id: str, objective_id: str) -> Optional[Dict[str, Any]]:
        self.load()
        return self._objective_index.get((quest_id, objective_id))

    # -----------------------------------------------------------------
    # 求值上下文
    # -----------------------------------------------------------------
    def make_context(
        self, player_id: str, game_store: Any, unlocked_clues: Any
    ) -> EvalContext:
        """构造一个「能回答 objective 叶子条件」的求值上下文。

        ★ 这里用一个 holder 字典把 ctx 回填给 resolver，是为了让整个求值过程
          **共用同一个 EvalContext 实例** —— 环检测（_visiting）与深度计数都存在
          实例上，如果每次递归都新建一个 ctx，环检测就形同虚设，
          数据里写错一个循环依赖会导致栈溢出。
        """
        holder: Dict[str, Any] = {}

        def resolver(quest_id: str, objective_id: str) -> bool:
            obj = self.find_objective(quest_id, objective_id)
            if obj is None:
                return False
            ctx = holder.get("ctx")
            if ctx is None:
                return False
            return evaluate(obj.get("unlock"), ctx.child())

        ctx = EvalContext(
            player_id, game_store, unlocked_clues=unlocked_clues, objective_resolver=resolver
        )
        holder["ctx"] = ctx
        return ctx

    # -----------------------------------------------------------------
    # 线索解锁
    # -----------------------------------------------------------------
    def refresh_clues(self, player_id: str, game_store: Any) -> List[Dict[str, Any]]:
        """按当前状态解锁所有已满足条件的线索，返回**这次新解锁**的那些。

        反复求值到不动点，理由见模块头注释（线索之间有依赖）。
        """
        self.load()
        unlocked = set(game_store.unlocked_clue_ids(player_id))
        newly: List[Dict[str, Any]] = []

        # 最多跑「线索数 + 1」轮：每一轮至少要解锁一条才会继续，所以不会超过线索总数
        for _ in range(len(self._clues) + 1):
            ctx = self.make_context(player_id, game_store, unlocked)
            progressed = False
            for clue in self._clues:
                cid = str(clue.get("clue_id", ""))
                if not cid or cid in unlocked:
                    continue
                if not evaluate(clue.get("unlock"), ctx.child()):
                    continue
                # unlock_clue 返回 True 表示确实是这次才解锁的（幂等）
                if game_store.unlock_clue(player_id, cid, str(clue.get("source_npc", ""))):
                    newly.append(self._clue_view(clue, True))
                    unlocked.add(cid)
                    progressed = True
            if not progressed:
                break
        return newly

    @staticmethod
    def _clue_view(clue: Dict[str, Any], unlocked: bool) -> Dict[str, Any]:
        return {
            "clue_id": str(clue.get("clue_id", "")),
            "title": str(clue.get("title", "")),
            # 未解锁时**不下发正文** —— 否则前端 F12 一看就剧透了
            "text": str(clue.get("text", "")) if unlocked else "",
            "source_npc": str(clue.get("source_npc", "")),
            "unlocked": bool(unlocked),
        }

    # -----------------------------------------------------------------
    # 状态装配
    # -----------------------------------------------------------------
    def build_state(
        self, player_id: str, game_store: Any, character_store: Any
    ) -> Dict[str, Any]:
        """把玩法状态整体算出来交给前端（好感度 / 任务 / 线索 / 关键线索进度 / 结局）"""
        self.load()
        newly_clues = self.refresh_clues(player_id, game_store)
        unlocked = set(game_store.unlocked_clue_ids(player_id))
        ctx = self.make_context(player_id, game_store, unlocked)

        # ---- 好感度：所有 NPC 都要有，没记录的补默认值 50 ----
        saved = game_store.all_affinity(player_id)
        affinity: Dict[str, Any] = {}
        for char in character_store.list_all():
            npc_id = getattr(char, "npc_id", "")
            value = int(saved.get(npc_id, 50))
            info = level_of(value)
            affinity[npc_id] = {
                "npc_id": npc_id,
                "name": getattr(char, "name", ""),
                "title": getattr(char, "title", ""),
                "value": info["value"],
                "level": info["level"],
                "label": info["label"],
                "color": info["color"],
                "range": info["range"],
            }

        # ---- 线索 ----
        clues = [
            self._clue_view(c, str(c.get("clue_id", "")) in unlocked)
            for c in self._clues
        ]

        # ---- 任务：每一步现算，不存状态 ----
        quests = []
        for quest in self._quests:
            qid = str(quest.get("quest_id", ""))
            steps = []
            for obj in quest.get("objectives", []) or []:
                oid = str(obj.get("objective_id", ""))
                done = evaluate(obj.get("unlock"), ctx.child())
                steps.append({
                    "objective_id": oid,
                    "text": str(obj.get("text", "")),
                    "done": bool(done),
                })
            done_count = sum(1 for s in steps if s["done"])
            total = len(steps)
            if total and done_count == total:
                status = "completed"
            elif done_count > 0:
                status = "active"
            else:
                status = "unstarted"
            quests.append({
                "quest_id": qid,
                "type": str(quest.get("type", "side")),
                "title": str(quest.get("title", "")),
                "description": str(quest.get("description", "")),
                "status": status,
                "objectives": steps,
                "done_count": done_count,
                "total_count": total,
            })

        # ---- 关键线索进度（用来在界面上显示「关键线索 2/3」）----
        key_ids = self._key_clue_ids
        key_have = [cid for cid in key_ids if cid in unlocked]
        key_progress = {
            "have": len(key_have),
            "total": len(key_ids),
            "ids": key_have,
            # 同时下发**完整的**关键线索名单。前端要靠它给线索面板里
            # 每一条打上"是不是关键线索"的星标 —— 只给"已拿到的"那一份，
            # 前端就没法给未解锁的线索标星，只能自己猜，迟早猜歪。
            "all_ids": list(key_ids),
        }

        # ---- 结局：只有真的满足条件时才把结局文本发给前端 ----
        ending: Dict[str, Any] = {"available": False, "text": ""}
        main_quest = self.find_quest("quest_main")
        if main_quest:
            ending_cfg = main_quest.get("ending") or {}
            ctx2 = self.make_context(player_id, game_store, unlocked)
            if evaluate(ending_cfg.get("guard"), ctx2):
                ending = {
                    "available": True,
                    "text": str(ending_cfg.get("text", "")),
                }

        return {
            "player_id": player_id,
            "affinity": affinity,
            "quests": quests,
            "clues": clues,
            "key_clue_progress": key_progress,
            "ending": ending,
            "newly_unlocked_clues": newly_clues,
        }


# ===========================================================================
# 全局单例
# ===========================================================================
_quest_book: Optional[QuestBook] = None
_quest_lock = threading.Lock()


def get_quest_book(
    quests_path: Optional[Path] = None, clues_path: Optional[Path] = None
) -> QuestBook:
    """获取全局唯一的任务/线索配置"""
    global _quest_book
    if _quest_book is None:
        with _quest_lock:
            if _quest_book is None:
                _quest_book = QuestBook(quests_path, clues_path).load()
    return _quest_book


# ===========================================================================
# 给 other 模块用的薄封装（避免它们直接 import QuestBook 的加载细节）
# ===========================================================================
def refresh_clues(player_id: str, game_store: Any) -> List[Dict[str, Any]]:
    """按当前状态解锁线索，返回新解锁的那些（见 QuestBook.refresh_clues）"""
    return get_quest_book().refresh_clues(player_id, game_store)


def build_state(player_id: str, game_store: Any, character_store: Any) -> Dict[str, Any]:
    """装配完整玩法状态（见 QuestBook.build_state）"""
    return get_quest_book().build_state(player_id, game_store, character_store)
