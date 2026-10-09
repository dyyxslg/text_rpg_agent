"""
记忆检索工具：让 NPC 能"主动回想"

====================================================================
它和"每轮自动检索"有什么区别？
====================================================================
本项目默认是**自动检索**：每轮对话前，npc_agent 都会拿玩家这句话去检索记忆，
把命中的内容塞进 system prompt。这种方式简单可靠，但有两个局限：
  1. 检索一次固定返回 N 条，可能塞进无关内容；
  2. 玩家问「你记得我上周说过什么吗」这类**元问题**时，
     用当前这句话去检索"上周说过什么"，词面上根本匹配不到。

所以额外提供这个**工具**，让 NPC 在大模型判断需要时主动发起一次检索，
用自己组织的查询词（比如「玩家 上周 承诺」）去翻记忆。
这就是 ReAct 式的「按需取用」，也是 hello-agents 工具调用机制的价值所在。

====================================================================
关键实现约束
====================================================================
工具实例持有 (npc_id, player_id)，所以**每个会话必须新建一个工具实例
和一个 ToolRegistry**，不能全局共享——否则玩家 A 的工具会去检索
玩家 B 的记忆，直接破坏记忆隔离。

另外，工具内部任何异常都必须转成 ToolResponse 返回，绝不能让异常抛出去：
框架的熔断器会把抛异常的工具调用计为失败，连续 3 次就会熔断该工具。
"""

from __future__ import annotations

from typing import Any, Dict, List

from hello_agents.tools.base import Tool, ToolParameter
from hello_agents.tools.response import ToolResponse

from src.agents.memory_manager import MemoryManager, MemoryType
from src.utils.logger import log_info


class MemorySearchTool(Tool):
    """检索 NPC 关于当前玩家的记忆。"""

    def __init__(self, memory: MemoryManager, npc_name: str = "NPC"):
        """
        Args:
            memory: 已绑定 (player_id, npc_id) 的记忆管理器
            npc_name: NPC 名字，用于返回文本里的自称
        """
        super().__init__(
            name="recall_memory",
            description=(
                f"检索你（{npc_name}）关于当前玩家的记忆。"
                "当你需要回忆这位玩家以前说过的话、做过的事、许下的承诺，"
                "或者玩家问'你还记得吗'这类问题时，调用本工具。"
                "参数 query 是检索关键词或一句简短的话。"
            ),
            expandable=False,
        )
        self.memory = memory
        self.npc_name = npc_name

    # ------------------------------------------------------------------
    def get_parameters(self) -> List[ToolParameter]:
        return [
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
        ]

    # ------------------------------------------------------------------
    def run(self, parameters: Dict[str, Any]) -> ToolResponse:
        query = str(parameters.get("query", "")).strip()
        if not query:
            return ToolResponse.error(
                code="INVALID_PARAM", message="query 参数不能为空"
            )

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
        except Exception as exc:
            # 检索失败不能让对话崩掉，返回"想不起来"让模型自然带过
            log_info(f"[工具:recall_memory] 检索异常：{exc}")
            return ToolResponse.partial(
                text="（你努力回想，但一时想不起来相关的事）",
                data={"error": str(exc), "items": []},
            )

        if not memories:
            return ToolResponse.success(
                text="（你想了想，关于这件事没有印象）",
                data={"items": [], "query": query},
            )

        # 格式化成模型易读的列表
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
