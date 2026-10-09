"""
NPC 人设路由

网页前端启动时先拉一次列表，把立绘与好感度栏渲染出来；
玩家点选某个 NPC 时再拉详情，展示性格与背景（也是答辩截图的好素材）。
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from src.api import deps
from src.api.schemas import NPCDetail, NPCListResponse, NPCBrief
from src.utils.character_store import CharacterNotFound
from src.utils.logger import log_api

router = APIRouter(prefix="/npcs", tags=["NPC"])


@router.get(
    "",
    response_model=NPCListResponse,
    summary="获取 NPC 列表",
    description="返回人设文件 data/character.json 里配置的全部 NPC。改 JSON 即可增减角色，无需改代码。",
)
async def list_npcs() -> NPCListResponse:
    log_api("GET /api/npcs", {})
    characters = deps.get_chars().list_all()
    return NPCListResponse(
        total=len(characters),
        npcs=[NPCBrief(**c.to_brief()) for c in characters],
    )


@router.get(
    "/{npc_id}",
    response_model=NPCDetail,
    summary="获取 NPC 详情",
    description="返回某个 NPC 的完整人设：性格、背景故事、说话风格、台词范例等。",
)
async def get_npc(npc_id: str) -> NPCDetail:
    log_api("GET /api/npcs/{npc_id}", {"npc_id": npc_id})
    try:
        character = deps.get_chars().get(npc_id)
    except CharacterNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return NPCDetail(**character.to_detail())
