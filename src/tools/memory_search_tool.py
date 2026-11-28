"""记忆检索工具：让 NPC 能「主动回想」。

====================================================================
它和「每轮自动检索」有什么区别？
====================================================================
本项目默认是**自动检索**：每轮对话前，npc_agent 都会拿玩家这句话去检索记忆，
把命中的内容塞进 system prompt。这种方式简单可靠，但有两个局限：

  1. 每轮固定返回 N 条，可能把无关内容一起塞进提示词；
  2. 玩家问「你记得我上周说过什么吗」这类**元问题**时，
     拿当前这句话去检索，词面上根本匹配不到任何记忆。

所以额外提供这个**工具**，让大模型判断需要时主动发起检索，
用自己组织的查询词（比如「玩家 上周 承诺」）去翻记忆。
这就是 Function Calling 式的「按需取用」。

====================================================================
关键实现约束
====================================================================
工具实例持有 (npc_id, player_id)，所以**每个会话必须新建一个工具实例
和一个 ToolRegistry**，不能全局共享 —— 否则玩家 A 的工具会去检索
玩家 B 的记忆，直接破坏记忆隔离。

工具内部任何异常都会被 Tool.execute() 兜底成 ToolResponse，
不会冒到对话主流程。
"""

from __future__ import annotations

from typing import Any, Dict

from src.agents.memory_manager import MemoryManager, MemoryType
from src.tools.base import Tool, ToolParameter, ToolResponse
from src.utils.logger import log_info


class MemorySearchTool(Tool):
    """检索 NPC 关于当前玩家的记忆。"""

    def __init__(self, memory: MemoryManager, npc_name: str = "NPC"):
        """
        Args:
            memory: 已绑定 (player_id, npc_id) 的记忆管理器
            npc_name: NPC 名字，用于工具说明
        """
        super().__init__(
            name="recall_memory",
            description=(
                f"检索你（{npc_name}）关于当前玩家的长期记忆。"
                "当玩家问「你还记得吗」「我以前说过什么」，或者你需要回忆"
                "这位玩家以前说过的话、做过的事、许下的承诺时，调用本工具。"
                "参数 query 是你自己组织的一句简短检索词。"
            ),
            parameters=[
                ToolParameter(
                    name="query",
                    type="string",
                    description="检索关键词，例如「玩家的姓名」「玩家答应过什么事」「打猎用的刀」",
                    required=True,
                ),
                ToolParameter(
                    name="limit",
                    type="integer",
                    description="最多返回几条记忆，默认 5",
                    required=False,
                    default=5,
                ),
            ],
        )
        self.memory = memory
        self.npc_name = npc_name

    def run(self, parameters: Dict[str, Any]) -> ToolResponse:
        query = str(parameters.get("query", "")).strip()
        if not query:
            return ToolResponse.error(code="INVALID_PARAM", message="query 参数不能为空")

        # 限制条数，防止模型要 100 条把上下文塞爆
        try:
            limit = int(parameters.get("limit") or 5)
        except (TypeError, ValueError):
            limit = 5
        limit = max(1, min(limit, 10))

        try:
            memories = self.memory.retrieve_memories(
                query,
                limit=limit,
                memory_types=[MemoryType.WORKING, MemoryType.EPISODIC],
            )
        except Exception as exc:  # noqa: BLE001 检索失败不能让对话崩掉
            log_info(f"[工具:recall_memory] 检索异常：{exc}")
            return ToolResponse.partial(
                text="（你努力回想，但一时想不起来相关的事）",
                data={"error": str(exc), "items": []},
                code="RETRIEVAL_ERROR",
            )

        if not memories:
            return ToolResponse.success(
                text="（你想了想，关于这件事没有印象）",
                data={"items": [], "query": query},
            )

        lines = [f"- {item.content}" for item in memories]
        log_info(f"[工具:recall_memory] query={query!r} 命中 {len(memories)} 条")

        return ToolResponse.success(
            text="你回想起以下事情：\n" + "\n".join(lines),
            data={
                "query": query,
                "items": [
                    {
                        "content": item.content,
                        "memory_type": item.memory_type,
                        "importance": round(item.importance, 3),
                        "score": round(item.score, 4),
                    }
                    for item in memories
                ],
            },
        )
