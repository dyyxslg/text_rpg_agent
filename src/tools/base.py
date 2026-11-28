"""工具抽象层：让 Agent 运行时与具体 LLM 厂商解耦。

====================================================================
为什么要有这一层
====================================================================
OpenAI / DeepSeek / 通义千问的 function calling 协议基本一致：
模型返回一个 ``tool_calls`` 列表，我们执行本地函数，再把结果以
``role=tool`` 的消息回传。差异只在 SDK 的字段名上。

因此本项目把「工具」抽象成三件东西：

    Tool           —— 名字 + 说明 + 参数声明 + 执行函数
    ToolParameter  —— 一个参数的 JSON Schema 描述
    ToolRegistry   —— 按会话持有工具集合，负责生成 schema 与分发调用

这样 Agent 运行时只依赖 ToolRegistry，换模型厂商不用改任何工具代码；
单元测试里也可以直接构造 Tool 调用，不经过网络。

====================================================================
一个必须遵守的约束
====================================================================
工具实例可能持有会话状态（例如 MemorySearchTool 持有 player_id + npc_id），
所以 **ToolRegistry 必须每个会话一个**，不能全局共享 —— 否则玩家 A 的工具
会去检索玩家 B 的记忆，直接破坏本项目的记忆隔离。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence


# ===========================================================================
# 参数声明
# ===========================================================================
_JSON_TYPES = {"string", "integer", "number", "boolean", "array", "object"}


@dataclass
class ToolParameter:
    """一个工具参数的声明，最终会转成 JSON Schema 的 properties 项。"""

    name: str
    type: str = "string"
    description: str = ""
    required: bool = True
    enum: Optional[Sequence[str]] = None
    default: Any = None

    def to_schema(self) -> Dict[str, Any]:
        if self.type not in _JSON_TYPES:
            raise ValueError(f"不支持的参数类型：{self.type}")
        schema: Dict[str, Any] = {"type": self.type, "description": self.description}
        if self.enum:
            schema["enum"] = list(self.enum)
        if self.default is not None:
            schema["default"] = self.default
        return schema


# ===========================================================================
# 工具返回
# ===========================================================================
class ToolStatus(str, Enum):
    SUCCESS = "success"
    PARTIAL = "partial"
    ERROR = "error"


@dataclass
class ToolResponse:
    """工具的统一返回。

    text  —— 给模型阅读的自然语言（会作为 role=tool 的 content 回传）
    data  —— 给程序使用的结构化数据（接口、日志、测试断言）
    """

    text: str
    data: Dict[str, Any] = field(default_factory=dict)
    status: ToolStatus = ToolStatus.SUCCESS
    code: Optional[str] = None
    message: Optional[str] = None

    @classmethod
    def success(cls, text: str, data: Optional[Dict[str, Any]] = None) -> "ToolResponse":
        return cls(text=text, data=data or {}, status=ToolStatus.SUCCESS)

    @classmethod
    def partial(
        cls,
        text: str,
        data: Optional[Dict[str, Any]] = None,
        code: Optional[str] = None,
    ) -> "ToolResponse":
        return cls(text=text, data=data or {}, status=ToolStatus.PARTIAL, code=code)

    @classmethod
    def error(
        cls,
        code: str = "TOOL_ERROR",
        message: str = "",
        text: Optional[str] = None,
    ) -> "ToolResponse":
        return cls(
            text=text or f"（工具调用失败：{message or code}）",
            data={},
            status=ToolStatus.ERROR,
            code=code,
            message=message,
        )

    @property
    def is_error(self) -> bool:
        return self.status == ToolStatus.ERROR

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "data": self.data,
            "status": self.status.value,
            "code": self.code,
            "message": self.message,
        }


# ===========================================================================
# 工具基类
# ===========================================================================
class Tool(ABC):
    """所有工具的基类。

    子类通常只需要实现 ``run(parameters)``；参数可以用两种方式声明：

      1. 覆写 ``get_parameters()`` 返回 ToolParameter 列表（推荐）；
      2. 在 ``__init__`` 里直接传 ``parameters=[...]``。

    参数会由 ``to_openai_schema()`` 转成 function calling 的 JSON Schema。
    """

    def __init__(
        self,
        name: str,
        description: str,
        parameters: Optional[List[ToolParameter]] = None,
    ):
        self.name = name
        self.description = description
        self._parameters = parameters or []

    def get_parameters(self) -> List[ToolParameter]:
        return list(self._parameters)

    @abstractmethod
    def run(self, parameters: Dict[str, Any]) -> ToolResponse:
        """执行工具。实现方必须自行捕获可预期异常并返回 ToolResponse。"""
        raise NotImplementedError

    # ------------------------------------------------------------------
    def to_openai_schema(self) -> Dict[str, Any]:
        """转成 OpenAI function calling 的 tool 定义。"""
        params = self.get_parameters()
        properties = {p.name: p.to_schema() for p in params}
        required = [p.name for p in params if p.required]
        schema: Dict[str, Any] = {"type": "object", "properties": properties}
        if required:
            schema["required"] = required
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }

    def execute(self, parameters: Optional[Dict[str, Any]] = None) -> ToolResponse:
        """带参数校验与异常兜底的执行入口。

        工具内部抛出的任何异常都会被转成 ToolResponse.error，
        绝不让异常冒到对话主流程 —— 模型调用工具失败只应该是
        「这次没查成」，而不是「整个对话 500」。
        """
        params = dict(parameters or {})

        # 必填参数校验（模型偶尔会漏传）
        missing = [
            p.name
            for p in self.get_parameters()
            if p.required and p.default is None and p.name not in params
        ]
        if missing:
            return ToolResponse.error(
                code="MISSING_PARAM",
                message=f"缺少必填参数：{', '.join(missing)}",
            )

        # 补默认值
        for p in self.get_parameters():
            if p.name not in params and p.default is not None:
                params[p.name] = p.default

        try:
            return self.run(params)
        except Exception as exc:  # noqa: BLE001 工具失败不应中断对话
            return ToolResponse.error(code="TOOL_EXCEPTION", message=str(exc))

    def __repr__(self) -> str:
        return f"Tool(name={self.name!r})"


# ===========================================================================
# 注册表
# ===========================================================================
class ToolRegistry:
    """一个会话的工具集合。

    注意：**每个 (npc_id, player_id) 会话一个实例**。工具可能绑定会话状态，
    共享注册表会导致跨玩家数据泄漏。
    """

    def __init__(self, tools: Optional[List[Tool]] = None):
        self._tools: Dict[str, Tool] = {}
        for tool in tools or []:
            self.register_tool(tool)

    def register_tool(self, tool: Tool, auto_expand: bool = False) -> None:
        """注册工具。auto_expand 参数保留是为了兼容旧调用方，当前未使用。"""
        if not isinstance(tool, Tool):
            raise TypeError(f"只能注册 Tool 实例，收到 {type(tool)!r}")
        if tool.name in self._tools:
            raise ValueError(f"工具名重复：{tool.name}")
        self._tools[tool.name] = tool

    # 语义更明确的别名
    register = register_tool

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def names(self) -> List[str]:
        return list(self._tools)

    def schemas(self) -> List[Dict[str, Any]]:
        return [tool.to_openai_schema() for tool in self._tools.values()]

    def execute(self, name: str, arguments: Dict[str, Any]) -> ToolResponse:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResponse.error(
                code="UNKNOWN_TOOL",
                message=f"没有名为 {name} 的工具，可用工具：{', '.join(self._tools) or '无'}",
            )
        return tool.execute(arguments)

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __iter__(self):
        return iter(self._tools.values())
