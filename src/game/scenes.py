"""
场景注册表

====================================================================
职责
====================================================================
把 data/scenes.json（场景本身）与 data/character.json（NPC 归属）**拼在一起**，
回答前端最关心的一个问题：「这个场景里现在有谁？」

====================================================================
谁是「NPC 归属哪个场景」的唯一真相源？
====================================================================
是 character.json 里每个 NPC 的 scene_id 字段，**不是** scenes.json。
scenes.json 只描述场景，不列举 NPC —— 否则同一件事存在两处，
改了一处忘了另一处，就会出现「场景说这里站着老张，但老张的人设说他在别处」。

====================================================================
莉莉的「游走」（scene_extra）
====================================================================
莉莉的设定是在广场和酒馆门口之间晃荡，所以她的 scene_id 是 plaza，
scene_extra 是 ["tavern"]。落到接口上分两种身份：

  - 在她**主场景**（plaza）里 → role = "resident"（这里就她一个人）
  - 在她**副场景**（tavern）里 → role = "roamer"（酒馆的主人是艾琳，她只是路过）

前端据此决定：主场景把她画成对话对象，副场景里只做个氛围角色/行踪提示。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.game.conditions import EvalContext, evaluate, lint_condition
from src.utils.config import settings
from src.utils.logger import log_info, log_warning


class SceneBook:
    """场景配置的加载与查询"""

    def __init__(self, config_path: Optional[Path] = None):
        self.config_path = Path(config_path or (Path(settings.DATA_DIR) / "scenes.json"))
        self._scenes: List[Dict[str, Any]] = []
        self._loaded = False

    def load(self, force: bool = False) -> "SceneBook":
        """读盘并解析。force=True 强制重读（改完 JSON 免重启）。"""
        if self._loaded and not force:
            return self
        if not self.config_path.exists():
            log_warning(f"[场景] 找不到配置文件：{self.config_path}")
            self._scenes = []
            self._loaded = True
            return self
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError as exc:
            # 与 CharacterStore 的做法一致：配置坏了就退化成空表，
            # 让服务照常起来（没有场景总比整个服务起不来强）。
            log_warning(f"[场景] JSON 解析失败（{exc}），将使用空场景表")
            self._scenes = []
            self._loaded = True
            return self

        raw = data.get("scenes", []) if isinstance(data, dict) else data
        scenes = [s for s in raw if isinstance(s, dict) and s.get("scene_id")]
        scenes.sort(key=lambda s: (int(s.get("order", 99)), str(s["scene_id"])))
        self._scenes = scenes
        self._loaded = True
        log_info(f"[场景] 已加载 {len(scenes)} 个场景：" + "、".join(s.get("name", "") for s in scenes))
        # 条件体检：与 quests.py 用同一套 lint，把「等于没写」的解锁条件变成日志警告
        for scene in scenes:
            for msg in lint_condition(scene.get("unlock"), f"场景「{scene.get('name', '?')}」"):
                log_warning(f"[场景][配置检查] {msg}")
        return self

    def all(self) -> List[Dict[str, Any]]:
        self.load()
        return list(self._scenes)

    def get(self, scene_id: str) -> Optional[Dict[str, Any]]:
        self.load()
        for s in self._scenes:
            if s.get("scene_id") == scene_id:
                return s
        return None

    def ids(self) -> List[str]:
        self.load()
        return [str(s["scene_id"]) for s in self._scenes]

    # -----------------------------------------------------------------
    # 拼装：场景 + 该场景里的 NPC
    # -----------------------------------------------------------------
    def build_scene_list(
        self,
        character_store: Any,
        player_id: Optional[str] = None,
        game_store: Any = None,
    ) -> List[Dict[str, Any]]:
        """返回前端渲染小镇地图与场景切换所需的完整结构。

        每个场景的 npcs 数组里，每项除 npc_id/name/title 之外还带一个 role：
          resident = 该 NPC 的主场；roamer = 只是路过（见模块头注释）
        """
        self.load()

        # 先把 NPC 按「主场景」和「副场景」分桶，避免对每个场景都遍历一遍全部 NPC
        residents: Dict[str, List[Dict[str, Any]]] = {}
        roamers: Dict[str, List[Dict[str, Any]]] = {}
        for char in character_store.list_all():
            raw = getattr(char, "raw", {}) or {}
            brief = {
                "npc_id": getattr(char, "npc_id", ""),
                "name": getattr(char, "name", ""),
                "title": getattr(char, "title", ""),
            }
            home = raw.get("scene_id")
            if home:
                residents.setdefault(str(home), []).append({**brief, "role": "resident"})
            for extra in raw.get("scene_extra", []) or []:
                roamers.setdefault(str(extra), []).append({**brief, "role": "roamer"})

        # 场景解锁：算一次就够了，所有场景共用同一份「已解锁集合」的求值上下文
        unlocked: Optional[set] = None
        if player_id and game_store is not None:
            from src.game.quests import refresh_clues  # 局部 import，避免模块级循环依赖

            refresh_clues(player_id, game_store)
            unlocked = set(game_store.unlocked_clue_ids(player_id))

        out: List[Dict[str, Any]] = []
        for scene in self._scenes:
            sid = str(scene["scene_id"])
            npcs = residents.get(sid, []) + roamers.get(sid, [])

            unlocked_flag = bool(scene.get("unlocked_by_default", True))
            if not unlocked_flag and player_id and game_store is not None and unlocked is not None:
                ctx = EvalContext(player_id, game_store, unlocked_clues=unlocked)
                unlocked_flag = evaluate(scene.get("unlock"), ctx)

            out.append({
                "scene_id": sid,
                "name": scene.get("name", sid),
                "subtitle": scene.get("subtitle", ""),
                "description": scene.get("description", ""),
                "ambient": scene.get("ambient", []),
                "order": int(scene.get("order", 99)),
                "unlocked": unlocked_flag,
                "unlock_hint": scene.get("unlock_hint", ""),
                "npcs": npcs,
            })
        return out


# ===========================================================================
# 全局单例（与 get_character_store 同一套路：双重检查锁）
# ===========================================================================
import threading  # noqa: E402  —— 放在这里是为了让上面的模块说明连着代码读

_scene_book: Optional[SceneBook] = None
_scene_lock = threading.Lock()


def get_scene_book(path: Optional[Path] = None) -> SceneBook:
    """获取全局唯一的场景注册表"""
    global _scene_book
    if _scene_book is None:
        with _scene_lock:
            if _scene_book is None:
                _scene_book = SceneBook(path).load()
    return _scene_book
