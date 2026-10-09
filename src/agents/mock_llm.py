"""
本地模拟大模型（LLM_MOCK 模式）

====================================================================
为什么需要它
====================================================================
1. **没有 API Key 也能演示**：答辩现场网络不通、或者 Key 额度用完时，
   把 .env 里的 LLM_MOCK 改成 true，整条链路（接口 → Agent → 记忆检索 →
   记忆写入 → 记忆固化）照常工作，只是回复内容由本地规则生成。
2. **单元测试不依赖外部服务**：跑 main.ipynb 时不会因为网络抖动而失败，
   也能保证每次都花钱调 API 的问题不存在。

====================================================================
它如何"假装"成 HelloAgentsLLM
====================================================================
hello-agents 的 SimpleAgent 只用到 llm 的这几个成员（已核对源码）：
    llm.model        —— 字符串（TokenCounter 要用）
    llm.temperature  —— 可选
    llm.max_tokens   —— 可选
    llm.invoke(messages, **kwargs) -> 带 .content 的对象
所以本类按鸭子类型实现这几个成员即可，不需要继承任何基类。

====================================================================
它做了什么"聪明"的事
====================================================================
它不是简单地回一句「我是模拟回复」——那样记忆功能就没法验证了。
它会：
  - 识别出这是「对话请求」还是「记忆固化请求」；
  - 对话请求：从 system prompt 的【你记得的往事】段落里，
    挑出与玩家提问字面最重合的一条记忆，用 NPC 的口气复述出来；
  - 固化请求：用正则抽取玩家姓名等事实，拼成合法的 JSON 返回。
这样在 mock 模式下，"NPC 记住了玩家姓名" 这个核心效果依然肉眼可见。
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# 从 system prompt 里抠出各段落用的正则（与 prompt_builder 的模板标题对应）
_MEMORY_BLOCK_RE = re.compile(r"【你记得的往事】(.*?)(?:\n【|\Z)", re.DOTALL)
_PROFILE_BLOCK_RE = re.compile(r"【玩家画像】(.*?)(?:\n【|\Z)", re.DOTALL)
_NAME_RE = re.compile(r"姓名：([^\n]+)")
# 「我叫XXX」——后面跟标点或结尾，避免把「我叫什么名字」也匹配进去
_SELF_NAME_RE = re.compile(r"我叫([一-鿿]{2,4})(?=[，。,.！!？?、\s]|$)")
_NOT_A_NAME = {"什么名字", "啥名字", "什么", "谁", "什么来着"}

# 模拟回复的几种模板，轮流使用，避免每次都是同一句
_GENERIC_TEMPLATES = [
    "（{name}放下手里的活计）嗯，你说。",
    "（{name}点了点头）哦？接着说。",
    "（{name}想了想）这事我记下了。",
]


@dataclass
class MockLLMResponse:
    """模拟 LLMResponse：只需要 .content，另外两个字段是让框架的统计逻辑不报错"""

    content: str
    usage: Dict[str, int] = field(
        default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    )
    latency_ms: int = 0
    model: str = "mock"


class MockLLM:
    """本地模拟大模型（鸭子类型兼容 HelloAgentsLLM）"""

    def __init__(
        self,
        model: str = "mock-llm",
        temperature: float = 0.85,
        max_tokens: int = 512,
        **kwargs: Any,
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        # 记录调用次数，方便在日志/统计里看到"这轮真的走了模型"
        self.call_count = 0

    # ------------------------------------------------------------------
    # 主要接口
    # ------------------------------------------------------------------
    def invoke(self, messages: List[Dict[str, str]], **kwargs: Any) -> MockLLMResponse:
        """根据提示词内容判断是哪种请求，返回对应的模拟结果。"""
        start = time.perf_counter()
        self.call_count += 1

        system_text = "\n".join(
            str(m.get("content", "")) for m in messages if m.get("role") == "system"
        )
        user_text = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                user_text = str(m.get("content", ""))
                break

        # ---- 分支 1：记忆固化请求 ----
        if "记忆固化模块" in user_text:
            content = self._mock_consolidation(user_text)
        # ---- 分支 2：普通对话请求 ----
        else:
            content = self._mock_dialogue(system_text, user_text)

        elapsed_ms = int((time.perf_counter() - start) * 1000)
        return MockLLMResponse(content=content, latency_ms=elapsed_ms + 1)

    # 兼容流式接口：SimpleAgent 只在显式调用 stream_invoke 时才会用到，
    # 这里给出一个最小实现，避免 AttributeError。
    def stream_invoke(self, messages: List[Dict[str, str]], **kwargs: Any):
        yield self.invoke(messages, **kwargs).content

    def think(self, messages: List[Dict[str, str]], **kwargs: Any):
        yield self.invoke(messages, **kwargs).content

    # ------------------------------------------------------------------
    # 内部：模拟对话
    # ------------------------------------------------------------------
    def _mock_dialogue(self, system_text: str, user_text: str) -> str:
        """从记忆段落里找一条与提问最相关的，用 NPC 的口气说出来。"""
        name = "对方"
        name_match = _NAME_RE.search(system_text)
        if name_match:
            name = name_match.group(1).strip()

        # 玩家画像里有姓名的话，优先用于自我介绍式的回答
        profile = self._extract_block(system_text, _PROFILE_BLOCK_RE)

        memory_lines = self._extract_memory_lines(system_text)

        # 是个"提问"吗？提问才需要去翻记忆
        is_question = bool(
            re.search(r"[?？]", user_text)
            or any(kw in user_text for kw in ("什么", "谁", "哪", "吗", "还记得", "记不记得"))
        )

        if is_question and memory_lines:
            best = self._best_matching_line(user_text, memory_lines)
            if best is not None:
                # 去掉前缀的 "- (刚才) 玩家：" 之类，只留内容
                content = re.sub(r"^-\s*\([^)]*\)\s*[^：:]*[：:]\s*", "", best)
                content = content.replace("（你之前的回忆）", "").strip()
                return f"（{name}想了想）这我记得——{content}"

        if is_question and profile:
            # 画像里能直接找到答案的（比如姓名）
            if "名字" in user_text or "姓名" in user_text:
                for key, value in profile.items():
                    if "姓名" in key or "名字" in key:
                        return f"（{name}笑了笑）当然记得，你是{value}啊，怎么，这就不记得自己了？"

        # 非提问 / 没有可用记忆 —— 用通用模板
        template = _GENERIC_TEMPLATES[self.call_count % len(_GENERIC_TEMPLATES)]
        return template.format(name=name)

    @staticmethod
    def _extract_block(text: str, pattern: re.Pattern) -> Dict[str, str]:
        """从提示词里抠出「键：值」形式的段落，返回字典"""
        match = pattern.search(text)
        if not match:
            return {}
        result: Dict[str, str] = {}
        for line in match.group(1).splitlines():
            line = line.strip()
            if not line.startswith("-") or "：" not in line:
                continue
            key, _, value = line.lstrip("-").partition("：")
            key, value = key.strip(), value.strip()
            if key and value:
                result[key] = value
        return result

    @staticmethod
    def _extract_memory_lines(system_text: str) -> List[str]:
        """取出【你记得的往事】段落里的每一行记忆"""
        match = _MEMORY_BLOCK_RE.search(system_text)
        if not match:
            return []
        lines = [ln.strip() for ln in match.group(1).splitlines() if ln.strip().startswith("-")]
        # 过滤掉「暂无相关记忆」这类占位内容
        return [ln for ln in lines if "暂无" not in ln]

    @staticmethod
    def _best_matching_line(query: str, lines: List[str]) -> Optional[str]:
        """挑出与 query 字面重合度最高的一行（字符集合交集大小）"""
        query_chars = set(query)
        best_line, best_score = None, 0
        for line in lines:
            score = len(query_chars & set(line))
            if score > best_score:
                best_line, best_score = line, score
        return best_line if best_score >= 2 else None

    # ------------------------------------------------------------------
    # 内部：模拟记忆固化
    # ------------------------------------------------------------------
    def _mock_consolidation(self, prompt: str) -> str:
        """从固化提示词里抠出对话内容，拼一个合法的 JSON 返回。

        这样 mock 模式下走的仍然是「LLM 摘要」分支，而不是规则降级分支，
        能一并验证记忆管理器解析 JSON 的代码路径。
        """
        # 对话行形如 "1. 玩家：我叫李雷，是个游侠。"
        dialogue_lines = re.findall(r"^\s*\d+\.\s*(.+)$", prompt, re.MULTILINE)
        player_lines = [ln for ln in dialogue_lines if ln.startswith("玩家")]

        # 抽取玩家自述的姓名
        facts: Dict[str, str] = {}
        for line in player_lines:
            m = _SELF_NAME_RE.search(line)
            if m and m.group(1) not in _NOT_A_NAME:
                facts["玩家姓名"] = m.group(1)
                break

        # 摘要：拼接玩家说过的话（保留原意，属于"抽取式"摘要）
        if player_lines:
            joined = "；".join(
                re.sub(r"^玩家[：:]\s*", "", ln).strip() for ln in player_lines[:4]
            )
            summary = f"玩家在与NPC交谈时提到：{joined}"
            summary = summary[:120]
        else:
            summary = "（本轮无实质内容）"

        payload = {
            "summaries": [{"content": summary, "importance": 0.7}],
            "facts": facts,
        }
        return json.dumps(payload, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 工厂函数：根据配置决定用真模型还是模拟模型
# ---------------------------------------------------------------------------
def build_llm(use_mock: bool = False, **kwargs: Any):
    """构建 LLM 实例。

    Args:
        use_mock: True 时返回 MockLLM，不发起任何网络请求
        **kwargs: 传给 HelloAgentsLLM 的参数（model/api_key/base_url/temperature/max_tokens）
    """
    if use_mock:
        return MockLLM(
            model=kwargs.get("model", "mock-llm"),
            temperature=kwargs.get("temperature", 0.85),
            max_tokens=kwargs.get("max_tokens", 512),
        )

    # 延迟导入：只有真的要用真模型时才 import hello_agents，
    # 让 mock 模式和记忆管理器单元测试可以在没装框架的环境里跑
    from hello_agents import HelloAgentsLLM

    return HelloAgentsLLM(**kwargs)
