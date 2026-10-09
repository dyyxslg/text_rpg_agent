"""
玩法路由（骰子判定 / 好感度 / 任务线索 / 场景）

====================================================================
这套接口与 /api/chat 的分工
====================================================================
    /api/game/roll    掷骰判定：纯规则，快（毫秒级），不调用大模型
    /api/chat         对话：调大模型，慢（数秒），负责把结果讲成人话

**为什么拆成两个接口，而不是一次请求全做完？**
因为前端要播骰子动画。如果合成一个接口，玩家得先干等大模型好几秒，
骰子才「啪」地落下来 —— 动画的时机就错了。
拆开以后：先掷骰（立刻拿到真实点数）→ 播动画 → 再要 NPC 的叙述。

而 NPC 怎么知道判定结果？看 RollResponse.narration —— 后端已经把
「行动 + 点数 + 档位」合成了一句自然语言，前端把它当作 message 发给 /api/chat。
这样骰子事件会**自然沉淀进 NPC 的记忆**，下次对话还可能被主动提起。

====================================================================
为什么每个端点都要 await asyncio.to_thread(...)
====================================================================
与 chat.py 同理：sqlite3 与 Agent 都是同步阻塞调用，直接在 async 端点里执行
会占住事件循环。详见 src/api/routes/chat.py 顶部的说明。
本模块的调用虽然都在毫秒级，但仍保持一致的做法 —— 规则统一比"这次很快所以算了"更可靠。

====================================================================
本模块是**新增**的，不改动任何原有 FastAPI 业务逻辑
====================================================================
它只通过 `deps` 使用原有的单例（人设仓库、记忆库、会话池），
不修改它们的行为。玩法自己的状态存在独立的 data/game/game_state.db 里。
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict

from fastapi import APIRouter, HTTPException

from src.agents.memory_manager import MemoryManager, MemoryType
from src.api import deps
from src.game.affinity import apply_outcome, ensure_relation_fact
from src.game.dice import DiceEngine, detect_action_type
from src.game.game_store import get_game_store
from src.game.quests import build_state
from src.game.schemas import RollRequest, RollResponse
from src.game.scenes import get_scene_book
from src.utils.logger import log_api, log_error

router = APIRouter(tags=["玩法"])

# 判定结果 → 写进记忆时的重要性。
# 失败也记（0.6）是有意的：一次失手同样值得 NPC 记住 ——
# 「他上次想撬我的锁没撬开」是很好的后续谈资。
# 数值都高于记忆固化的重要性阈值 0.3，保证这些事件能活到长期记忆里。
_OUTCOME_IMPORTANCE: Dict[str, float] = {
    "critical_success": 0.85,
    "great_success": 0.75,
    "success": 0.65,
    "fail": 0.60,
    "critical_fail": 0.80,
}


def _require_npc(npc_id: str) -> Any:
    """校验 npc_id 存在，不存在就 404（并给出可用列表，方便排错）"""
    chars = deps.get_chars()
    if not chars.exists(npc_id):
        raise HTTPException(
            status_code=404,
            detail=f"NPC 不存在：{npc_id}（可用：{', '.join(chars.ids())}）",
        )
    return chars.get(npc_id)


def _do_roll(request: RollRequest) -> RollResponse:
    """判定主流程（同步，由端点丢进线程池执行）"""
    game_store = get_game_store()
    memory_store = deps.get_store()
    player_id = request.player_id
    npc_id = request.npc_id

    char = _require_npc(npc_id)

    # 确保画像层里有「你与玩家的关系」这条事实。
    # 好感度平时只在跨档时才写画像，所以新玩家开局画像里是没有这条的 ——
    # 补一次，NPC 从第一轮起就知道该用什么态度对玩家。
    ensure_relation_fact(player_id, npc_id, game_store, memory_store)

    # 行动类型：前端没指定就从文本猜；猜不出来按 inquire 兜底
    if request.action_type:
        action_type, source = request.action_type, "explicit"
    elif (detected := detect_action_type(request.action)) is not None:
        action_type, source = detected, "detected"
    else:
        action_type, source = "inquire", "default"

    # ---- 掷骰（每次新建引擎：不共享随机状态，请求之间互不影响）----
    affinity_before = game_store.get_affinity(player_id, npc_id)
    dice = DiceEngine().roll(action_type, affinity_before)

    # ---- 好感度增减（跨档时会把新的态度写进玩家画像，从而改变 NPC 语气）----
    aff = apply_outcome(player_id, npc_id, dice.outcome, game_store, memory_store)

    # ---- 判定流水落库 ----
    roll_id = game_store.log_dice(
        player_id=player_id,
        npc_id=npc_id,
        action=request.action,
        action_type=dice.action_type,
        roll=dice.roll,
        modifier=dice.modifier,
        total=dice.total,
        dc=dice.dc,
        outcome=dice.outcome,
        affinity_delta=aff["delta"],
    )

    # ---- 把这次判定写进 NPC 的记忆 ----
    # 用 MemoryManager 而不是直接操作 MemoryStore：走前者才会经过
    # 「短期记忆容量控制」等既有逻辑，与正常对话写入的记忆行为保持一致。
    memory_written = False
    try:
        manager = MemoryManager(player_id=player_id, npc_id=npc_id, store=memory_store)
        content = (
            f"【行动判定】玩家尝试「{dice.action_label}」：{request.action}"
            f"　→　D20={dice.roll}{dice.modifier:+d}={dice.total}，"
            f"对抗难度{dice.dc}，结果为{dice.outcome_label}。"
        )
        memory_written = manager.add_memory(
            content,
            memory_type=MemoryType.WORKING,
            importance=_OUTCOME_IMPORTANCE.get(dice.outcome, 0.6),
            metadata={
                "kind": "dice_check",
                "action_type": dice.action_type,
                "outcome": dice.outcome,
                "roll": dice.roll,
                "total": dice.total,
                "dc": dice.dc,
                "speaker": "system",
            },
        ) is not None
    except Exception as exc:
        # 写记忆失败不该让判定失败 —— 点数、好感度都已经算出来了，
        # 玩家该看到的结果一个都不少，只是这次事件没进长期记忆。
        log_error(f"[玩法] 判定结果写入记忆失败（不影响本次判定）：{exc}")

    # ---- 合成给 /api/chat 用的旁白 ----
    # 前端拿这个当 message 发过去，NPC 就知道刚才发生了什么
    narration = (
        f"{request.action}"
        f"（本次为「{dice.action_label}」判定：D20={dice.roll}"
        f"{dice.modifier:+d}={dice.total}，对抗难度{dice.dc}，"
        f"结果{dice.outcome_label}）"
    )

    return RollResponse(
        player_id=player_id,
        npc_id=npc_id,
        npc_name=getattr(char, "name", ""),
        action=request.action,
        action_type=dice.action_type,
        action_label=dice.action_label,
        skill=dice.skill,
        action_type_source=source,
        roll=dice.roll,
        modifier=dice.modifier,
        total=dice.total,
        dc=dice.dc,
        margin=dice.margin,
        outcome=dice.outcome,
        outcome_label=dice.outcome_label,
        success=dice.success,
        is_natural_20=dice.is_natural_20,
        is_natural_1=dice.is_natural_1,
        note=dice.note,
        affinity_before=aff["before"],
        affinity_after=aff["after"],
        affinity_delta=aff["delta"],
        affinity_level=aff["level"],
        affinity_label=aff["label"],
        affinity_color=aff["color"],
        affinity_level_changed=aff["level_changed"],
        affinity_description=aff["description"],
        roll_id=roll_id,
        memory_written=memory_written,
        narration=narration,
    )


# ===========================================================================
# 接口
# ===========================================================================
@router.post(
    "/game/roll",
    response_model=RollResponse,
    summary="掷骰判定",
    description=(
        "对玩家的一次行动做 D20 判定，返回点数、判定档位与好感度变化。\n\n"
        "**本接口不调用大模型**，因此很快（毫秒级），适合前端先拿结果播骰子动画，"
        "再把返回的 `narration` 发给 `POST /api/chat` 让 NPC 叙述结果。\n\n"
        "判定规则：合计 = D20 + 好感度修正（友好 +2 / 冷淡 -2），与难度值 DC 比较，"
        "分大失败 / 失败 / 普通成功 / 优秀成功 / 极致大成功五档。\n\n"
        "副作用：好感度按判定结果增减；判定事件会被写进该 NPC 的记忆。"
    ),
)
async def roll(request: RollRequest) -> RollResponse:
    log_api("POST /api/game/roll", {
        "player_id": request.player_id, "npc_id": request.npc_id,
        "action_type": request.action_type,
    })
    try:
        return await asyncio.to_thread(_do_roll, request)
    except HTTPException:
        raise
    except Exception as exc:
        log_error(f"[API] /game/roll 处理失败：{exc}", exc)
        raise HTTPException(status_code=500, detail="判定处理失败，请查看服务端日志") from exc


@router.get(
    "/game/state/{player_id}",
    summary="玩家玩法状态",
    description=(
        "返回该玩家的全部玩法状态：6 位 NPC 的好感度、任务进度、已解锁线索、"
        "关键线索进度，以及是否达成结局。\n\n"
        "**任务进度与线索解锁是现算的**，不是存出来的 —— 每次调用都会按当前状态"
        "重新求值一次解锁条件（这叫惰性求值），所以不需要在对话流程里挂钩子。"
        "本次新解锁的线索会额外放在 `newly_unlocked_clues` 里，方便前端做提示。"
    ),
)
async def state(player_id: str) -> Dict[str, Any]:
    log_api("GET /api/game/state", {"player_id": player_id})
    try:
        return await asyncio.to_thread(
            build_state, player_id, get_game_store(), deps.get_chars()
        )
    except Exception as exc:
        log_error(f"[API] /game/state 处理失败：{exc}", exc)
        raise HTTPException(status_code=500, detail="读取玩法状态失败") from exc


@router.get(
    "/game/scenes",
    summary="场景与 NPC 归属",
    description=(
        "返回 6 个场景及其中的 NPC（含 role 区分在场/路过）。\n\n"
        "可选传 `player_id`：传了就会一并算出每个场景是否已解锁"
        "（例如「遗迹入口」需要先说服守卫队长放行）。"
    ),
)
async def scenes(player_id: str = "") -> Dict[str, Any]:
    log_api("GET /api/game/scenes", {"player_id": player_id})
    try:
        scene_list = await asyncio.to_thread(
            get_scene_book().build_scene_list,
            deps.get_chars(),
            player_id or None,
            get_game_store() if player_id else None,
        )
        return {"total": len(scene_list), "scenes": scene_list}
    except Exception as exc:
        log_error(f"[API] /game/scenes 处理失败：{exc}", exc)
        raise HTTPException(status_code=500, detail="读取场景失败") from exc


@router.post(
    "/game/reset/{player_id}",
    summary="重置玩法状态（演示/测试用）",
    description=(
        "清空该玩家的好感度、线索与判定流水。\n\n"
        "**只清玩法库，绝不动记忆库** —— 想让 NPC 忘掉玩家，请用 "
        "`DELETE /api/memory/{npc_id}/{player_id}`。两个系统各自负责自己的数据。"
    ),
)
async def reset(player_id: str) -> Dict[str, Any]:
    log_api("POST /api/game/reset", {"player_id": player_id})
    try:
        removed = await asyncio.to_thread(get_game_store().reset_player, player_id)
    except Exception as exc:
        log_error(f"[API] /game/reset 处理失败：{exc}", exc)
        raise HTTPException(status_code=500, detail="重置失败") from exc

    total = sum(removed.values())
    return {
        "player_id": player_id,
        "removed": removed,
        "removed_total": total,
        "message": (
            f"已重置玩法状态（好感度 {removed.get('affinity', 0)} 条、"
            f"线索 {removed.get('clue_state', 0)} 条、"
            f"判定流水 {removed.get('dice_log', 0)} 条）。记忆库未受影响。"
        ),
    }
