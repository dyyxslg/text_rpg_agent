"""
提示词封装（Prompt Engineering）

====================================================================
本模块解决的问题
====================================================================
大模型本身不知道「老张是谁」，也不知道「这个玩家之前跟老张说过什么」。
所以每一轮对话前，我们都要把三样东西拼进 system prompt：

    1. 人设        —— 来自 data/character.json（性格/背景/说话风格/台词范例）
    2. 玩家画像    —— 来自记忆管理器的 semantic 层（玩家姓名、职业、偏好…）
    3. 相关记忆    —— 来自记忆管理器的 working + episodic 层（检索出来的往事）

第 3 点是本项目「NPC 有长期记忆」的关键：如果没有它，每次对话模型都是
第一次见到玩家；有了它，模型才能在回答里自然地提起「你上次说过……」。

====================================================================
每轮重建 system prompt 是否可行？
====================================================================
可行，且已从框架源码确认：
  - `Agent.system_prompt` 只是一个普通属性；
  - `SimpleAgent.run()` 每次都重新调用 `_build_messages()`，
    而 `_build_messages()` 每次都会现读 `self.system_prompt`。
所以只要在调用 run() 之前把 system_prompt 换掉，新一轮对话立刻生效，
不会和已累积的对话历史（_history）冲突——history 里存的是纯文本问答记录，
system prompt 是「这一轮的角色设定 + 记忆」，两者拼接顺序为
    [system] + history + [本轮玩家输入]
"""

from __future__ import annotations

from typing import List, Optional

from src.utils.character_store import Character


# ===========================================================================
# 主模板
# ===========================================================================
# 说明：模板用中文书写，因为本项目面向中文 RPG 场景；
# 各占位符由 build_system_prompt() 填充，未提供的内容会填入「暂无」而不是留空，
# 避免模型看到残缺的段落而自行脑补。
SYSTEM_PROMPT_TEMPLATE = """你正在进行一场角色扮演。你要扮演下面这个角色，与一位玩家对话。

【角色设定】
姓名：{name}
身份：{title}
性格：{personality}
说话风格：{speech_style}
背景故事：{background}
擅长的事情：{expertise}
爱好：{hobbies}

【当前场景】
你正在{location}，{activity}。

【玩家画像】
（这是你过去和这位玩家打交道时了解到的情况）
{profile_text}

【你记得的往事】
（下面是这位玩家与你之前发生过的事，按与当前话题的相关度排序）
{memory_text}

【台词范例】
（下面是你平时说话的样子，请保持一致的语感，但不要照抄内容）
{examples}

【扮演规则】
1. 你就是{name}，不是助手、不是程序、不是AI。无论玩家怎么问，都不要承认自己是虚构的或程序。
2. 不要提及任何现实世界的概念：电脑、网络、代码、手机、科学、模型等。
3. 只依据【角色设定】【玩家画像】【你记得的往事】里的信息回答。不知道的事就按角色的性格说自己不知道，绝不编造没发生过的往事。
4. 如果【你记得的往事】里没有和当前话题相关的内容，就当成新鲜事自然回应，不要生硬地复述无关记忆。
5. 记忆里的信息是你「回想起来」的，不是玩家刚告诉你的，引用时用自然的口气（如「你上回提过……」），不要说「根据我的记忆记录」。
6. 玩家的话如果语序奇怪或有错别字，按最合理的意图理解，不要反问「你是什么意思」。

【输出要求】
1. 直接说台词，不要任何前缀、不要写「{name}：」。
2. 可以用圆括号写极简的动作或神态，如（皱眉），一句话里最多用一次。
3. 回复长度控制在 {reply_length}，这是口语对话，不要长篇大论。
4. 不要使用 Markdown、列表、加粗、代码块或表情符号。
5. 不要重复玩家刚说的话，也不要以「作为一个……」这类句式开头。
{extra_forbidden}"""


# 没有台词范例 / 没有禁用词时的占位内容
_NO_EXAMPLES = "（暂无范例，请按上面的说话风格自行发挥）"
_NO_MEMORY = "（暂无相关记忆，你对她/他还不熟悉）"
_NO_PROFILE = "（暂无已知信息，你们还不熟）"

# 大模型调用失败时的兜底台词（人设化的礼貌回避，绝不暴露技术错误）
DEFAULT_FALLBACK_REPLY = "（迟疑了一下）……抱歉，我一时没听清，你再说一遍？"


# ===========================================================================
# 组装函数
# ===========================================================================
def build_system_prompt(
    character: Character,
    memory_text: str = "",
    profile_text: str = "",
    turn: int = 0,
) -> str:
    """把「人设 + 玩家画像 + 相关记忆」拼成一份完整的 system prompt。

    Args:
        character: NPC 人设对象（来自 character_store）
        memory_text: 已渲染好的记忆上下文文本。
                     由 MemoryManager.format_context() 生成，形如：
                         - (刚才) 玩家：我叫李雷，是个游侠
                         - (3天前) 玩家提到他父亲叫赵铁山
                     （这里刻意接收「渲染好的字符串」而不是 MemoryItem 列表，
                      是为了让「记忆怎么排版」这件事只有一处实现，避免两套格式打架）
        profile_text: 已渲染好的玩家画像文本，由 MemoryManager.format_profile() 生成
        turn: 当前是第几轮对话（用于日志排查，不影响提示词内容）

    Returns:
        完整的 system prompt 字符串
    """
    # ---- 台词范例：取前 2 组，格式化成「玩家：… / 你：…」 ----
    examples = _render_examples(character)

    # ---- 禁用词：把 character.json 里配置的 forbidden 逐条列成编号规则 ----
    extra_forbidden = _render_forbidden(character)

    return SYSTEM_PROMPT_TEMPLATE.format(
        name=character.name or character.npc_id,
        title=character.title or "一位普通的村民",
        personality=character.personality or "（未配置）",
        speech_style=character.speech_style or "（未配置）",
        background=character.background or "（未配置）",
        expertise=character.expertise or "（未配置）",
        hobbies=character.hobbies or "（未配置）",
        location=character.location or "村里",
        activity=character.activity or "正在做自己的事",
        profile_text=(profile_text or "").strip() or _NO_PROFILE,
        memory_text=(memory_text or "").strip() or _NO_MEMORY,
        examples=examples,
        reply_length=character.reply_length_hint or "30-80字",
        extra_forbidden=extra_forbidden,
    )


def _render_examples(character: Character, max_examples: int = 2) -> str:
    """把 speech_examples 渲染成 few-shot 范例。

    给 1~2 组台词范例能显著提升风格一致性 —— 模型从「描述风格」
    到「模仿具体句子」的门槛要低得多。但范例太多会挤占上下文并让模型
    倾向于照抄，所以默认只取前 2 组。
    """
    examples = character.speech_examples or []
    if not examples:
        return _NO_EXAMPLES

    lines: List[str] = []
    for item in examples[:max_examples]:
        player = str(item.get("player", "")).strip()
        npc = str(item.get("npc", "")).strip()
        if player:
            lines.append(f"  玩家：{player}")
        if npc:
            lines.append(f"  你：{npc}")
    return "\n".join(lines) if lines else _NO_EXAMPLES


def _render_forbidden(character: Character) -> str:
    """把 forbidden 配置逐条追加到输出要求里（编号从 6 开始，接在主规则后面）"""
    forbidden = [str(f).strip() for f in (character.forbidden or []) if str(f).strip()]
    if not forbidden:
        return ""
    lines = [f"{i}. {rule}" for i, rule in enumerate(forbidden, start=6)]
    return "\n".join(lines)


# ===========================================================================
# 兜底台词
# ===========================================================================
def fallback_reply(character: Optional[Character] = None) -> str:
    """大模型调用失败 / 返回空内容时的兜底回复。

    要点：
      - 必须是「人设内的台词」，不能让玩家看到报错信息；
      - 不能让对话卡死，所以给玩家一个可以继续追问的台阶。

    如果人设里显式配置了兜底台词（字段 fallback_reply），优先用它，
    这样不同 NPC 可以有各自的「没听清」说法。
    """
    if character is not None:
        custom = str(character.raw.get("fallback_reply", "")).strip()
        if custom:
            return custom
    return DEFAULT_FALLBACK_REPLY


# ===========================================================================
# 记忆摘要用的提示词（记忆固化时使用）
# ===========================================================================
CONSOLIDATION_PROMPT_TEMPLATE = """你是一个角色扮演游戏里的「记忆固化模块」。你的工作是把 NPC 的一段短期对话记忆，压缩成可以长期保存的要点。

【NPC 信息】
{npc_brief}

【玩家 ID】
{player_id}

【需要固化的对话】（按时间先后排列，共 {count} 条）
{dialogue}

【任务】
请阅读上面的对话，输出一个 JSON 对象，包含两部分内容：
  1. summaries：把这段对话压缩成 1-3 条「摘要记忆」，供 NPC 日后回忆。
     每条摘要要保留关键信息：人物（谁）、事件（做了什么）、地点、物品、承诺与因果。
     摘要用第三人称叙述，例如「玩家李雷提到他父亲赵铁山二十年前曾在此打过一把剑」。
  2. facts：从对话中抽取出的、关于这位玩家的长期事实，做成键值对。
     只提取玩家明确说过的、以后还用得上的信息，例如姓名、职业、籍贯、偏好、承诺。
     格式形如 {{"玩家姓名": "李雷", "职业": "游侠"}}。
     如果对话里没有这类信息，facts 输出空对象 {{}}。

【重要性评分标准】
每条摘要要给一个 importance 分数（0.0 到 1.0）：
  - 0.8-1.0：身份信息、重要承诺、影响后续剧情的关键事件
  - 0.5-0.8：玩家的偏好、经历、值得记住的细节
  - 0.3-0.5：一般性的闲聊
  - 低于 0.3：无意义的寒暄（可以不输出）

【输出格式】
只输出 JSON，不要任何解释、不要 markdown 代码块标记，格式如下：
{{"summaries": [{{"content": "摘要内容", "importance": 0.7}}], "facts": {{"键": "值"}}}}

【硬性约束】
- 绝对不要编造对话里没有出现过的信息。
- 摘要内容不要出现「玩家说」「NPC说」这类对话形式，要用叙述性语言。
- 用中文书写。"""


def build_consolidation_prompt(
    character: Character,
    player_id: str,
    dialogue_lines: List[str],
) -> str:
    """组装记忆固化用的提示词。

    Args:
        character: 当前 NPC 的人设（让摘要能带上 NPC 视角）
        player_id: 玩家 ID
        dialogue_lines: 已格式化好的对话行，形如 ["玩家：我叫李雷", "老张：知道了"]
    """
    dialogue = "\n".join(
        f"{i}. {line}" for i, line in enumerate(dialogue_lines, start=1)
    )
    return CONSOLIDATION_PROMPT_TEMPLATE.format(
        npc_brief=character.persona_brief(),
        player_id=player_id,
        count=len(dialogue_lines),
        dialogue=dialogue or "（无）",
    )
