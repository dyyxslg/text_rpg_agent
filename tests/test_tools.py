"""工具抽象层测试：schema 生成、参数校验、异常兜底。"""

from __future__ import annotations

from src.tools.base import Tool, ToolParameter, ToolRegistry, ToolResponse


class AddTool(Tool):
    def __init__(self):
        super().__init__(
            "add",
            "把两个整数相加",
            [
                ToolParameter("a", "integer", "第一个数", required=True),
                ToolParameter("b", "integer", "第二个数", required=True),
            ],
        )

    def run(self, parameters):
        return ToolResponse.success(str(int(parameters["a"]) + int(parameters["b"])))


class BoomTool(Tool):
    def __init__(self):
        super().__init__("boom", "总是抛异常")

    def run(self, parameters):
        raise RuntimeError("炸了")


def test_schema_generation():
    schema = AddTool().to_openai_schema()
    assert schema["type"] == "function"
    fn = schema["function"]
    assert fn["name"] == "add"
    assert fn["parameters"]["properties"]["a"]["type"] == "integer"
    assert set(fn["parameters"]["required"]) == {"a", "b"}


def test_registry_execute_and_unknown():
    registry = ToolRegistry([AddTool()])
    assert registry.execute("add", {"a": 2, "b": 3}).text == "5"
    missing = registry.execute("add", {"a": 2})
    assert missing.status.value == "error"
    assert missing.code == "MISSING_PARAM"
    unknown = registry.execute("nope", {})
    assert unknown.code == "UNKNOWN_TOOL"


def test_tool_exception_is_caught():
    registry = ToolRegistry([BoomTool()])
    result = registry.execute("boom", {})
    assert result.status.value == "error"
    assert "炸了" in result.message


def test_duplicate_tool_name_rejected():
    registry = ToolRegistry([AddTool()])
    try:
        registry.register_tool(AddTool())
    except ValueError:
        pass
    else:
        raise AssertionError("重复工具名应当报错")
