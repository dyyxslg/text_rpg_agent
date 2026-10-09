"""
NPC 人设加载器

职责：
1. 读取 data/character.json，把每个 NPC 解析成 Character 对象
2. 缓存解析结果（人设文件在运行期不变，反复读盘没有意义）
3. 提供 npc_id -> Character 的查询接口

设计说明（对应需求里的「可通过修改 JSON 配置 NPC 人设」）：
    整个项目里，NPC 的性格、背景、说话风格、禁用词全部来自这个 JSON 文件。
    代码里没有任何一处硬编码某个 NPC 的台词，所以换角色 = 改 JSON，零代码改动。
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.utils.config import settings
from src.utils.logger import log_warning, log_info


class CharacterNotFound(KeyError):
    """请求的 npc_id 在人设文件里不存在"""

    def __init__(self, npc_id: str, available: List[str]):
        self.npc_id = npc_id
        self.available = available
        super().__init__(
            f"未找到 NPC「{npc_id}」。当前可用：{', '.join(available) or '（无）'}"
        )


@dataclass
class Character:
    """一个 NPC 的完整人设。

    字段与 data/character.json 中的键一一对应，便于对照阅读。
    使用默认值是为了「人设文件少写几个字段也能跑」，降低配置出错的门槛。
    """

    npc_id: str
    name: str
    title: str = ""                       # 身份头衔，如「晨曦村铁匠」
    personality: str = ""                 # 性格
    background: str = ""                  # 背景故事
    expertise: str = ""                   # 擅长领域
    speech_style: str = ""                # 说话风格
    hobbies: str = ""                     # 爱好
    location: str = ""                    # 常驻地点
    activity: str = ""                    # 当前正在做的事（让开场更自然）
    greeting: str = ""                    # 初次见面/主动搭话的问候语
    speech_examples: List[Dict[str, str]] = field(default_factory=list)  # 台词范例
    forbidden: List[str] = field(default_factory=list)                   # 禁止行为
    reply_length_hint: str = "30-80字"    # 回复长度提示

    # 保留原始字典，方便以后加字段而不用改这个类
    raw: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Character":
        """从 JSON 对象构造；只取认识的键，多余的留在 raw 里"""
        return cls(
            npc_id=str(data.get("npc_id", "")).strip(),
            name=str(data.get("name", "")).strip(),
            title=str(data.get("title", "")).strip(),
            personality=str(data.get("personality", "")).strip(),
            background=str(data.get("background", "")).strip(),
            expertise=str(data.get("expertise", "")).strip(),
            speech_style=str(data.get("speech_style", "")).strip(),
            hobbies=str(data.get("hobbies", "")).strip(),
            location=str(data.get("location", "")).strip(),
            activity=str(data.get("activity", "")).strip(),
            greeting=str(data.get("greeting", "")).strip(),
            speech_examples=list(data.get("speech_examples", []) or []),
            forbidden=list(data.get("forbidden", []) or []),
            reply_length_hint=str(data.get("reply_length_hint", "30-80字")).strip(),
            raw=dict(data),
        )

    # ---------- 供接口/提示词使用的视图 ----------
    def to_brief(self) -> Dict[str, str]:
        """NPC 列表接口用的精简信息"""
        return {
            "npc_id": self.npc_id,
            "name": self.name,
            "title": self.title,
            "location": self.location,
            "greeting": self.greeting,
        }

    def to_detail(self) -> Dict[str, Any]:
        """NPC 详情接口用的完整信息"""
        return {
            "npc_id": self.npc_id,
            "name": self.name,
            "title": self.title,
            "personality": self.personality,
            "background": self.background,
            "expertise": self.expertise,
            "speech_style": self.speech_style,
            "hobbies": self.hobbies,
            "location": self.location,
            "activity": self.activity,
            "greeting": self.greeting,
            "reply_length_hint": self.reply_length_hint,
            "speech_examples": self.speech_examples,
        }

    def persona_brief(self, limit: int = 120) -> str:
        """一句话人设摘要（给记忆摘要器当上下文用，不占太多 token）"""
        text = f"{self.name}，{self.title}。性格：{self.personality}"
        return text if len(text) <= limit else text[:limit] + "..."

    def __str__(self) -> str:
        return f"Character({self.npc_id}/{self.name})"


class CharacterStore:
    """人设仓库：加载 + 缓存 + 查询。

    线程安全：FastAPI 并发请求会同时读，因此用锁保护首次加载，
    加载完成后只读不写，后续访问无锁竞争。
    """

    def __init__(self, config_path: Optional[Path] = None):
        self.config_path = Path(config_path or settings.CHARACTER_FILE)
        self._lock = threading.RLock()
        self._characters: Dict[str, Character] = {}
        self._loaded = False

    # ---------- 加载 ----------
    def load(self, force: bool = False) -> "CharacterStore":
        """读取并解析人设文件。force=True 时强制重新读盘（改完 JSON 免重启）。"""
        with self._lock:
            if self._loaded and not force:
                return self

            if not self.config_path.exists():
                log_warning(f"[人设] 找不到配置文件：{self.config_path}")
                self._characters = {}
                self._loaded = True
                return self

            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except json.JSONDecodeError as exc:
                log_warning(f"[人设] JSON 解析失败（{exc}），将使用空人设表")
                self._characters = {}
                self._loaded = True
                return self

            # 同时兼容两种格式：{"npcs": [...]}  或直接就是 [...]
            raw_list = data.get("npcs", []) if isinstance(data, dict) else data

            characters: Dict[str, Character] = {}
            for item in raw_list:
                if not isinstance(item, dict):
                    continue
                char = Character.from_dict(item)
                if not char.npc_id:
                    log_warning("[人设] 有一条配置缺少 npc_id，已跳过")
                    continue
                if not char.name:
                    char.name = char.npc_id  # 兜底，避免提示词里出现空名字
                if char.npc_id in characters:
                    log_warning(f"[人设] npc_id 重复：{char.npc_id}，后者覆盖前者")
                characters[char.npc_id] = char

            self._characters = characters
            self._loaded = True
            log_info(
                f"[人设] 已加载 {len(characters)} 个 NPC："
                + "、".join(f"{c.name}({c.npc_id})" for c in characters.values())
            )
            return self

    # ---------- 查询 ----------
    def get(self, npc_id: str) -> Character:
        """按 npc_id 取人设；不存在时抛 CharacterNotFound（带可用列表，方便排错）"""
        self.load()
        char = self._characters.get(npc_id)
        if char is None:
            raise CharacterNotFound(npc_id, list(self._characters.keys()))
        return char

    def exists(self, npc_id: str) -> bool:
        """该 npc_id 是否存在（接口层做参数校验用）"""
        self.load()
        return npc_id in self._characters

    def list_all(self) -> List[Character]:
        """全部 NPC（保持 JSON 里的顺序）"""
        self.load()
        return list(self._characters.values())

    def ids(self) -> List[str]:
        """全部 npc_id"""
        self.load()
        return list(self._characters.keys())

    def __len__(self) -> int:
        self.load()
        return len(self._characters)


# ---- 全局单例 ----
_store_instance: Optional[CharacterStore] = None
_store_lock = threading.Lock()


def get_character_store(path: Optional[Path] = None) -> CharacterStore:
    """获取全局唯一的 CharacterStore（双重检查锁）"""
    global _store_instance
    if _store_instance is None:
        with _store_lock:
            if _store_instance is None:
                _store_instance = CharacterStore(path).load()
    return _store_instance
