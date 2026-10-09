"""
记忆摘要器：把一批短期记忆交给大模型压缩成长期记忆

====================================================================
它在整个系统里的位置
====================================================================
    MemoryManager.consolidate()
        └─ 调用 self.summarizer(待压缩的记忆列表)
               └─ MemorySummarizer.__call__()   ← 本模块
                      └─ llm.invoke(固化提示词) → 解析 JSON

设计上把「摘要」这一步做成**可注入的回调**（见 memory_manager.SummarizerFn），
好处有两个，答辩时都是加分点：
  1. 记忆管理器不依赖大模型 —— 单元测试里传 None 就能跑，
     记忆的存储/检索/遗忘逻辑可以脱离 LLM 单独验证；
  2. 换摘要策略（换个模型、换成本地小模型、换成规则）不用动记忆管理器。

====================================================================
为什么必须做容错
====================================================================
大模型返回 JSON 是不可靠的：可能带 ```json 围栏、可能前后加一段解释、
可能用中文引号。任何一种都会让 json.loads 抛异常。如果这里不兜住，
异常会一路冒到对话接口，玩家直接看到 500。所以解析分三步：
    去围栏 → 截取首尾大括号之间 → json.loads
三步都失败就返回 None，由记忆管理器降级为「规则摘要」，对话流程不中断。
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from src.agents.prompt_builder import build_consolidation_prompt
from src.agents.memory_manager import MemoryItem, MemoryType
from src.utils.character_store import Character
from src.utils.logger import log_warning
from src.utils.text_utils import truncate

# 匹配 ```json ... ``` 或 ``` ... ``` 形式的代码围栏
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


class MemorySummarizer:
    """基于大模型的记忆摘要器（可调用对象）。

    用法：
        summarizer = MemorySummarizer(llm, character, player_id)
        manager = MemoryManager(..., summarizer=summarizer)
        manager.consolidate()      # 内部会自动调用 summarizer

    实例是**每个 (NPC, 玩家) 会话一个**的，因为它持有 character / player_id
    这两个上下文，摘要提示词需要它们。
    """

    def __init__(
        self,
        llm: Any,
        character: Character,
        player_id: str,
        max_dialogue_lines: int = 40,
    ):
        """
        Args:
            llm: hello-agents 的 HelloAgentsLLM（或任何实现了 invoke(messages, **kw) 的对象）
            character: 当前 NPC 的人设（摘要时带上 NPC 视角）
            player_id: 玩家 ID
            max_dialogue_lines: 单次固化最多送多少行对话给模型，防止提示词过长
        """
        self.llm = llm
        self.character = character
        self.player_id = player_id
        self.max_dialogue_lines = max_dialogue_lines

    # ------------------------------------------------------------------
    # 主入口：签名与 memory_manager.SummarizerFn 对齐
    # ------------------------------------------------------------------
    def __call__(self, memories: List[MemoryItem]) -> Dict[str, Any]:
        """把记忆列表压缩成 {"summaries": [...], "facts": {...}}。

        注意：这里**不捕获异常**——异常处理统一放在
        MemoryManager._summarize() 里，失败即降级为规则摘要。
        这样职责清晰：摘要器只管「用大模型做摘要」，容错由上层统一负责。
        """
        dialogue_lines = self._format_dialogue(memories)
        if not dialogue_lines:
            return {"summaries": [], "facts": {}}

        prompt = build_consolidation_prompt(
            character=self.character,
            player_id=self.player_id,
            dialogue_lines=dialogue_lines,
        )

        response = self.llm.invoke(
            [
                {
                    "role": "system",
                    "content": "你是一个精确、克制的信息压缩工具，只输出 JSON，不输出任何其他内容。",
                },
                {"role": "user", "content": prompt},
            ],
            # 摘要任务要稳定复现，温度调低；max_tokens 留足空间避免 JSON 被截断
            temperature=0.3,
            max_tokens=800,
        )

        raw_text = getattr(response, "content", "") or ""
        payload = self.parse_payload(raw_text)
        if payload is None:
            # 解析失败 -> 返回空结构，交由上层降级
            log_warning(f"[记忆摘要] 无法解析模型返回的 JSON，前 120 字：{truncate(raw_text, 120)}")
            return {"summaries": [], "facts": {}}

        return self._normalize(payload)

    # ------------------------------------------------------------------
    # 内部：格式化 / 解析 / 校验
    # ------------------------------------------------------------------
    def _format_dialogue(self, memories: List[MemoryItem]) -> List[str]:
        """把记忆条目渲染成「说话人：内容」的对话行。

        超长时保留**最近的**若干条（而不是最早的），因为固化场景下
        越靠近当前的信息通常越有价值；更早的内容在上一轮固化时已处理过。
        """
        lines: List[str] = []
        for item in memories:
            # 摘要类记忆（理论上不会作为输入，防御性处理）直接按第三人称列出
            if item.memory_type == MemoryType.EPISODIC:
                lines.append(f"（既有回忆）{item.content}")
                continue
            speaker = "玩家" if item.speaker == "player" else self.character.name
            lines.append(f"{speaker}：{item.content}")

        if len(lines) > self.max_dialogue_lines:
            lines = lines[-self.max_dialogue_lines :]
        return lines

    @staticmethod
    def parse_payload(text: str) -> Optional[Dict[str, Any]]:
        """从模型输出里稳健地抠出 JSON 对象，失败返回 None。

        三步容错（每一步都是实际会遇到的情况）：
          1. 优先匹配有 ``` 围栏的代码块 —— 很多模型习惯加
          2. 退而求其次，截取第一个 { 到最后一个 } 之间的内容 —— 应对「先解释一句再给 JSON」
          3. 直接尝试整体解析 —— 应对模型规规矩矩只输出了 JSON
        """
        if not text or not text.strip():
            return None

        text = text.strip()

        # 1) 代码围栏
        match = _FENCE_RE.search(text)
        candidates = []
        if match:
            candidates.append(match.group(1).strip())

        # 2) 首尾大括号之间
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            candidates.append(text[start : end + 1])

        # 3) 整体
        candidates.append(text)

        for candidate in candidates:
            try:
                parsed = json.loads(candidate)
            except (json.JSONDecodeError, ValueError):
                continue
            if isinstance(parsed, dict):
                return parsed
        return None

    @staticmethod
    def _normalize(payload: Dict[str, Any]) -> Dict[str, Any]:
        """把模型返回的结构规整成记忆管理器期望的格式。

        模型可能不守规矩：summaries 写成字符串、importance 超出 0~1、
        facts 的值是嵌套对象。这里全部纠正，让下游可以放心使用。
        """
        summaries_in = payload.get("summaries", [])
        if isinstance(summaries_in, dict):  # 模型有时会只返回一条
            summaries_in = [summaries_in]
        if not isinstance(summaries_in, list):
            summaries_in = []

        summaries: List[Dict[str, Any]] = []
        for entry in summaries_in:
            # 模型有时直接给字符串
            if isinstance(entry, str):
                content, importance = entry.strip(), 0.6
            elif isinstance(entry, dict):
                content = str(entry.get("content", "")).strip()
                try:
                    importance = float(entry.get("importance", 0.6))
                except (TypeError, ValueError):
                    importance = 0.6
            else:
                continue

            if not content:
                continue
            # importance 裁剪到 [0, 1]，避免模型给出 7 或 -1 这类值
            summaries.append(
                {"content": content, "importance": max(0.0, min(1.0, importance))}
            )

        # ---- facts：统一转成 {str: str} ----
        facts_in = payload.get("facts", {})
        facts: Dict[str, str] = {}
        if isinstance(facts_in, dict):
            for key, value in facts_in.items():
                key_str = str(key).strip()
                if not key_str:
                    continue
                # 值可能是列表或对象，统一转成字符串
                if isinstance(value, (list, tuple)):
                    value_str = "、".join(str(v) for v in value)
                elif isinstance(value, dict):
                    value_str = json.dumps(value, ensure_ascii=False)
                else:
                    value_str = str(value)
                value_str = value_str.strip()
                if value_str and value_str.lower() not in {"null", "none", "无", "未知"}:
                    facts[key_str] = value_str

        return {"summaries": summaries, "facts": facts}
