"""
分层记忆管理器（本项目的核心模块）

====================================================================
一、为什么自己实现？
====================================================================
本项目参考《Hello-Agents》第八章「记忆与检索」的设计口径自行实现
（不依赖该框架），以保持：
  - 类名与字段命名一致（MemoryItem / MemoryConfig / MemoryManager）
  - 检索打分公式一致：(相关度 × 时间衰减) × (0.8 + 重要性 × 0.4)
  - 固化与遗忘的策略口径一致（consolidate / forget 三策略）
这样论文中引用的「框架设计」与实际代码能一一对应。

====================================================================
二、三层记忆结构
====================================================================
  working  (短期工作记忆) 最近 N 条对话原文，2 小时后自动过期
                          —— 保证当前这轮对话的连贯性
  episodic (长期情景记忆) 由 LLM 把一批短期记忆压缩成的摘要条目
                          —— 让 NPC 记住很久以前发生的事
  semantic (玩家画像)     从对话里抽取的玩家事实，键值对覆盖更新
                          —— 让 NPC 记住「你是谁」，而不是记得你说过的每句话

====================================================================
三、检索打分公式（对齐框架第 8 章）
====================================================================
    base_relevance = vector_score × 0.7 + keyword_score × 0.3
    final_score    = base_relevance × time_decay × (0.8 + importance × 0.4)

其中：
  - vector_score  = TF-IDF 词项向量的余弦相似度（第 8 章明确说明工作记忆用的是
                    TF-IDF 稀疏向量，而非稠密语义向量，所以无需 embedding 模型）
  - keyword_score = 查询关键词被该条记忆覆盖的比例（按 IDF 加权）
  - time_decay    = 时间衰减因子，越久远的记忆权重越低
  - (0.8 + importance × 0.4) 是重要性权重，取值区间 [0.8, 1.2]，
                    框架刻意让它只做「乘性微调」，避免重要性压过相关度

第 8 章只给出了时间衰减的函数名（_calculate_time_decay）而未给出公式，
本项目的定义见 MemoryConfig.time_decay_half_life_hours 的注释。

====================================================================
四、存储与并发
====================================================================
单一 SQLite 文件（默认 data/memory/npc_memory.db），用 (player_id, npc_id)
两个维度做隔离，保证「张三知道的事李四不知道」「玩家A的记忆玩家B看不到」。
FastAPI 端点在线程池里跑同步的 Agent 调用，因此所有数据库操作都加了
模块级互斥锁，并开启 WAL 模式。
"""

from __future__ import annotations

import json
import math
import sqlite3
import threading
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from src.utils.config import settings
from src.utils.logger import log_consolidate, log_forget, log_info, log_warning
from src.utils.text_utils import (
    build_idf,
    cosine_similarity,
    keyword_coverage,
    tfidf_vector,
    tokenize,
    tokenize_unique,
    truncate,
)


# ===========================================================================
# 常量
# ===========================================================================
class MemoryType:
    """记忆类型常量（与框架口径保持一致）"""

    WORKING = "working"      # 短期工作记忆
    EPISODIC = "episodic"    # 长期情景记忆
    SEMANTIC = "semantic"    # 玩家画像

    ALL = (WORKING, EPISODIC, SEMANTIC)


class ForgetStrategy:
    """遗忘策略常量（对齐框架第 8 章的三种策略）"""

    IMPORTANCE_BASED = "importance_based"  # 删除重要性低于阈值的记忆
    TIME_BASED = "time_based"              # 删除超过指定天数的记忆
    CAPACITY_BASED = "capacity_based"      # 超出容量上限时删除最不重要的记忆

    ALL = (IMPORTANCE_BASED, TIME_BASED, CAPACITY_BASED)


# 自动评估重要性时使用的关键词规则表。
# 说明：框架第 8 章要求 importance 由调用方传入（默认 0.5），并未定义自动评估规则；
# 这是本项目补充的启发式规则，属于「自动分类」能力的简化实现。
_IMPORTANCE_RULES: Sequence[Tuple[Tuple[str, ...], float]] = (
    (("我叫", "我的名字", "我叫作", "记住", "记着"), 0.20),          # 玩家主动报出身份信息
    (("秘密", "千万不要", "别告诉", "答应我", "发誓"), 0.20),        # 强承诺/隐私类信息
    (("喜欢", "讨厌", "最爱", "想要", "希望"), 0.10),                # 偏好类信息
    (("重要", "关键", "必须", "一定", "注意", "警告"), 0.10),        # 强调类措辞
    (("任务", "委托", "报酬", "危险", "敌人"), 0.10),                # 游戏内任务线索
)


# ===========================================================================
# 数据结构
# ===========================================================================
@dataclass
class MemoryItem:
    """一条记忆。

    字段命名对齐框架第 8 章文档中可实证的字段：
        id / content / memory_type / importance / timestamp / metadata
    另外补充了两个文档未定义、但本项目的遗忘策略需要的字段：
        access_count / last_access_at（用于统计「哪些记忆经常被想起」）

    注意：score 与 score_detail 是**运行时字段**，只在检索结果上临时存在，
    不会写入数据库。
    """

    content: str
    memory_type: str = MemoryType.WORKING
    importance: float = 0.5
    metadata: Dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: f"mem_{uuid.uuid4().hex[:12]}")
    timestamp: datetime = field(default_factory=datetime.now)
    access_count: int = 0
    last_access_at: Optional[datetime] = None

    # ---- 运行时字段（不落库）----
    score: float = 0.0
    score_detail: Dict[str, float] = field(default_factory=dict)

    # ---------- 序列化 ----------
    def to_dict(self) -> Dict[str, Any]:
        """转成接口返回用的字典（供 /api/memory 端点直接 JSON 化）"""
        return {
            "id": self.id,
            "content": self.content,
            "memory_type": self.memory_type,
            "importance": round(self.importance, 3),
            "timestamp": self.timestamp.isoformat(timespec="seconds"),
            "access_count": self.access_count,
            "metadata": self.metadata,
            "score": round(self.score, 4),
            "score_detail": {k: round(v, 4) for k, v in self.score_detail.items()},
        }

    def age_hours(self, now: Optional[datetime] = None) -> float:
        """这条记忆已经存在了多少小时"""
        now = now or datetime.now()
        return max(0.0, (now - self.timestamp).total_seconds() / 3600.0)

    @property
    def speaker(self) -> str:
        """说话人：player / NPC 的 npc_id"""
        return str(self.metadata.get("speaker", "unknown"))

    def __str__(self) -> str:
        return f"[{self.memory_type}] (重要性={self.importance:.2f}) {truncate(self.content, 40)}"


@dataclass
class MemoryConfig:
    """记忆系统配置。

    参数命名与框架第 8 章 / 第 15 章的实际调用保持一致，
    默认值取自第 15 章「赛博小镇」的实调参数（working=10、max=100、
    importance_threshold=0.3、decay_factor=0.95）。
    """

    # ---- 存储 ----
    storage_path: Path = field(default_factory=lambda: settings.MEMORY_DB_PATH)

    # ---- 短期工作记忆 ----
    working_memory_capacity: int = 10            # 保留最近多少条
    working_memory_ttl_minutes: int = 120        # 多少分钟后过期（第 8 章 fallback 为 60）
    # 固化时至少保留最近多少条短期记忆不参与压缩，
    # 保证「刚刚说过的话」还在上下文里，对话不会断层
    consolidate_keep_recent: int = 4

    # ---- 长期情景记忆 ----
    max_episodic_capacity: int = 100             # 条数上限

    # ---- 通用阈值 ----
    importance_threshold: float = 0.3            # 低于此值不参与检索 / 被遗忘
    decay_factor: float = 0.95                   # 时间衰减系数（越小衰减越快）
    consolidate_importance_threshold: float = 0.5  # 固化时采纳摘要的最低重要性

    # ---- 检索 ----
    retrieval_limit: int = 5                     # 默认返回条数
    vector_weight: float = 0.7                   # 第 8 章：base = vec*0.7 + kw*0.3
    keyword_weight: float = 0.3
    max_candidates: int = 500                    # 单次检索最多捞取多少条候选
    use_recent_fallback: bool = True             # 无关键词命中时是否回退到最近记忆

    # ---- 时间衰减 ----
    # 第 8 章未给出工作/情景记忆的衰减公式（只给了感知记忆的指数衰减），
    # 本项目采用与「半衰期」语义等价的幂衰减：
    #     time_decay = max(min_time_decay, decay_factor ** (age_hours / half_life_hours))
    # 即每经过 half_life_hours 小时，权重乘以一次 decay_factor。
    # 取 half_life=6、decay_factor=0.95 时：
    #     6小时前 -> 0.95    1天前 -> 0.81    3天前 -> 0.54    7天前 -> 0.24
    time_decay_half_life_hours: float = 6.0
    min_time_decay: float = 0.1                  # 衰减下限，避免旧记忆权重归零

    # ---- 重要性权重（第 8 章固定区间 [0.8, 1.2]）----
    importance_weight_base: float = 0.8
    importance_weight_scale: float = 0.4

    @classmethod
    def from_settings(cls) -> "MemoryConfig":
        """从全局 .env 配置构建（服务端启动时用这个）"""
        return cls(
            storage_path=settings.MEMORY_DB_PATH,
            working_memory_capacity=settings.WORKING_MEMORY_CAPACITY,
            working_memory_ttl_minutes=settings.WORKING_MEMORY_TTL_MINUTES,
            max_episodic_capacity=settings.MAX_EPISODIC_CAPACITY,
            importance_threshold=settings.IMPORTANCE_THRESHOLD,
            decay_factor=settings.DECAY_FACTOR,
            consolidate_importance_threshold=settings.CONSOLIDATE_IMPORTANCE_THRESHOLD,
            retrieval_limit=settings.RETRIEVAL_LIMIT,
        )


# ===========================================================================
# 持久化层：SQLite
# ===========================================================================
class MemoryStore:
    """SQLite 持久化层。

    职责单一：只负责「按 (player_id, npc_id) 存取记忆行与玩家画像」，
    不掺杂任何检索打分逻辑（那属于 MemoryManager）。

    并发安全：FastAPI 会在线程池里并发调用同步的 Agent，
    因此这里用一把可重入锁包住所有数据库操作，并开启 WAL 模式
    让读写可以并行，避免 "database is locked"。
    """

    _SCHEMA = """
    -- 记忆主表：短期/长期记忆都存在这里，靠 memory_type 区分
    CREATE TABLE IF NOT EXISTS memories (
        id             TEXT PRIMARY KEY,
        player_id      TEXT NOT NULL,
        npc_id         TEXT NOT NULL,
        memory_type    TEXT NOT NULL,
        content        TEXT NOT NULL,
        importance     REAL NOT NULL DEFAULT 0.5,
        timestamp      TEXT NOT NULL,               -- ISO8601 字符串
        last_access_at TEXT,
        access_count   INTEGER NOT NULL DEFAULT 0,
        metadata       TEXT NOT NULL DEFAULT '{}'   -- JSON
    );

    -- 核心查询都带 (player_id, npc_id) 前缀，因此建复合索引
    CREATE INDEX IF NOT EXISTS idx_memories_scope
        ON memories(player_id, npc_id, memory_type);
    CREATE INDEX IF NOT EXISTS idx_memories_scope_ts
        ON memories(player_id, npc_id, timestamp);

    -- 玩家画像：NPC 眼中「这个玩家是谁」，键值对覆盖式更新
    CREATE TABLE IF NOT EXISTS player_profiles (
        player_id   TEXT NOT NULL,
        npc_id      TEXT NOT NULL,
        fact_key    TEXT NOT NULL,
        fact_value  TEXT NOT NULL,
        confidence  REAL NOT NULL DEFAULT 0.5,
        updated_at  TEXT NOT NULL,
        PRIMARY KEY (player_id, npc_id, fact_key)
    );

    -- 会话状态：记录每个 (玩家, NPC) 的累计轮数，用于判断何时触发记忆固化
    CREATE TABLE IF NOT EXISTS session_state (
        player_id            TEXT NOT NULL,
        npc_id               TEXT NOT NULL,
        turn_count           INTEGER NOT NULL DEFAULT 0,
        last_consolidated_at TEXT,
        last_consolidated_turn INTEGER NOT NULL DEFAULT 0,
        updated_at           TEXT NOT NULL,
        PRIMARY KEY (player_id, npc_id)
    );

    -- 记忆向量表：稠密检索用的 embedding，按记忆 id 一一对应。
    -- model/dim 一起存，换模型后旧向量自动失效（读取时校验），
    -- 避免「512 维模型查 768 维向量」的静默错误。
    CREATE TABLE IF NOT EXISTS memory_vectors (
        memory_id  TEXT PRIMARY KEY
                   REFERENCES memories(id) ON DELETE CASCADE,
        model      TEXT NOT NULL,
        dim        INTEGER NOT NULL,
        vector     BLOB NOT NULL,
        updated_at TEXT NOT NULL
    );
    """

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path or settings.MEMORY_DB_PATH)
        self._lock = threading.RLock()

        # 确保目录存在（data/memory/ 在仓库里是空目录，运行时才产生 .db）
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # check_same_thread=False：允许跨线程使用同一连接。
        # 安全性由上面的 _lock 保证——所有访问都必须先拿到锁。
        self._conn = sqlite3.connect(
            str(self.db_path), check_same_thread=False, timeout=15.0
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            # WAL 模式：读写并发更好，适合「一边对话一边查询记忆」
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            # 打开外键：删除记忆时自动级联删除对应的向量
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(self._SCHEMA)
            self._conn.commit()

    # ---------------- 记忆行：写 ----------------
    def insert_memory(self, item: MemoryItem, player_id: str, npc_id: str) -> None:
        """插入一条记忆"""
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO memories
                    (id, player_id, npc_id, memory_type, content, importance,
                     timestamp, last_access_at, access_count, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item.id,
                    player_id,
                    npc_id,
                    item.memory_type,
                    item.content,
                    float(item.importance),
                    item.timestamp.isoformat(),
                    item.last_access_at.isoformat() if item.last_access_at else None,
                    int(item.access_count),
                    json.dumps(item.metadata, ensure_ascii=False),
                ),
            )
            self._conn.commit()

    def touch_memories(self, ids: Iterable[str]) -> None:
        """更新被检索命中的记忆的访问计数与最近访问时间"""
        ids = list(ids)
        if not ids:
            return
        now = datetime.now().isoformat()
        with self._lock:
            self._conn.executemany(
                """
                UPDATE memories
                   SET access_count = access_count + 1, last_access_at = ?
                 WHERE id = ?
                """,
                [(now, mem_id) for mem_id in ids],
            )
            self._conn.commit()

    def delete_memories(self, ids: Iterable[str]) -> int:
        """按 id 批量删除，返回删除条数"""
        ids = list(ids)
        if not ids:
            return 0
        with self._lock:
            placeholders = ",".join("?" * len(ids))
            cursor = self._conn.execute(
                f"DELETE FROM memories WHERE id IN ({placeholders})", ids
            )
            self._conn.commit()
            return cursor.rowcount

    def delete_by_type(self, player_id: str, npc_id: str, memory_type: Optional[str]) -> int:
        """清空某类记忆；memory_type 为 None 时清空全部"""
        with self._lock:
            if memory_type:
                cursor = self._conn.execute(
                    "DELETE FROM memories WHERE player_id=? AND npc_id=? AND memory_type=?",
                    (player_id, npc_id, memory_type),
                )
            else:
                cursor = self._conn.execute(
                    "DELETE FROM memories WHERE player_id=? AND npc_id=?",
                    (player_id, npc_id),
                )
            self._conn.commit()
            return cursor.rowcount

    def delete_scope_everything(self, player_id: str, npc_id: str) -> int:
        """清空某个 (玩家, NPC) 的全部数据：记忆 + 玩家画像 + 会话计数。

        用于测试用例的 reset_memory，保证测试可重复复现。

        Returns:
            被删除的记忆条数（画像和计数不计入，它们不是"记忆条目"）
        """
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM memories WHERE player_id=? AND npc_id=?", (player_id, npc_id)
            )
            removed = cursor.rowcount
            self._conn.execute(
                "DELETE FROM player_profiles WHERE player_id=? AND npc_id=?",
                (player_id, npc_id),
            )
            self._conn.execute(
                "DELETE FROM session_state WHERE player_id=? AND npc_id=?",
                (player_id, npc_id),
            )
            self._conn.commit()
        return max(0, int(removed))

    # ---------------- 记忆向量：读写 ----------------
    def upsert_vectors(
        self,
        items: Sequence[Tuple[str, np.ndarray]],
        model: str,
    ) -> None:
        """批量写入/覆盖记忆向量。

        Args:
            items: [(memory_id, 已 L2 归一化的 float32 向量)]
            model: embedding 模型标识（换模型后旧向量自动失效）
        """
        if not items:
            return
        now = datetime.now().isoformat()
        rows = [
            (mem_id, model, int(len(vec)), np.asarray(vec, dtype=np.float32).tobytes(), now)
            for mem_id, vec in items
            if mem_id and vec is not None
        ]
        if not rows:
            return
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO memory_vectors (memory_id, model, dim, vector, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(memory_id) DO UPDATE SET
                    model=excluded.model,
                    dim=excluded.dim,
                    vector=excluded.vector,
                    updated_at=excluded.updated_at
                """,
                rows,
            )
            self._conn.commit()

    def get_vectors(
        self,
        ids: Sequence[str],
        model: str,
    ) -> Dict[str, np.ndarray]:
        """读取指定记忆的向量；模型不匹配或维度损坏的记录会被跳过。"""
        ids = list(ids)
        if not ids:
            return {}
        placeholders = ",".join("?" * len(ids))
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT memory_id, dim, vector
                  FROM memory_vectors
                 WHERE memory_id IN ({placeholders}) AND model = ?
                """,
                [*ids, model],
            ).fetchall()

        result: Dict[str, np.ndarray] = {}
        for row in rows:
            try:
                vec = np.frombuffer(row["vector"], dtype=np.float32).copy()
            except (ValueError, TypeError):
                continue
            if len(vec) != int(row["dim"]) or len(vec) == 0:
                continue
            result[row["memory_id"]] = vec
        return result

    def delete_vectors(self, ids: Iterable[str]) -> int:
        ids = list(ids)
        if not ids:
            return 0
        placeholders = ",".join("?" * len(ids))
        with self._lock:
            cursor = self._conn.execute(
                f"DELETE FROM memory_vectors WHERE memory_id IN ({placeholders})", ids
            )
            self._conn.commit()
            return cursor.rowcount

    def vector_stats(self) -> Dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n, COALESCE(MAX(dim), 0) AS dim FROM memory_vectors"
            ).fetchone()
        return {"total_vectors": int(row["n"]), "dim": int(row["dim"])}

    # ---------------- 记忆行：读 ----------------
    def fetch_memories(
        self,
        player_id: str,
        npc_id: str,
        memory_types: Optional[Sequence[str]] = None,
        min_importance: float = 0.0,
        limit: int = 500,
    ) -> List[MemoryItem]:
        """按维度捞取候选记忆，时间倒序（最新的在前）"""
        types = list(memory_types) if memory_types else list(MemoryType.ALL)
        placeholders = ",".join("?" * len(types))
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT * FROM memories
                 WHERE player_id=? AND npc_id=?
                   AND memory_type IN ({placeholders})
                   AND importance >= ?
                 ORDER BY timestamp DESC
                 LIMIT ?
                """,
                [player_id, npc_id, *types, float(min_importance), int(limit)],
            ).fetchall()
        return [self._row_to_item(row) for row in rows]

    def count_memories(
        self, player_id: str, npc_id: str, memory_type: Optional[str] = None
    ) -> int:
        """统计条数"""
        with self._lock:
            if memory_type:
                row = self._conn.execute(
                    "SELECT COUNT(*) FROM memories WHERE player_id=? AND npc_id=? AND memory_type=?",
                    (player_id, npc_id, memory_type),
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) FROM memories WHERE player_id=? AND npc_id=?",
                    (player_id, npc_id),
                ).fetchone()
        return int(row[0]) if row else 0

    def global_stats(self) -> Dict[str, Any]:
        """全局统计（供 /api/memory/stats 展示）"""
        with self._lock:
            total = self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            by_type = self._conn.execute(
                "SELECT memory_type, COUNT(*) FROM memories GROUP BY memory_type"
            ).fetchall()
            scopes = self._conn.execute(
                "SELECT COUNT(*) FROM (SELECT DISTINCT player_id, npc_id FROM memories)"
            ).fetchone()[0]
            npcs = self._conn.execute(
                "SELECT npc_id, COUNT(*) FROM memories GROUP BY npc_id"
            ).fetchall()
        return {
            "total_memories": int(total),
            "by_type": {row[0]: int(row[1]) for row in by_type},
            "by_npc": {row[0]: int(row[1]) for row in npcs},
            "scope_count": int(scopes),
            "db_path": str(self.db_path),
        }

    # ---------------- 玩家画像 ----------------
    def upsert_profile_facts(
        self, player_id: str, npc_id: str, facts: Dict[str, Any], confidence: float = 0.7
    ) -> int:
        """写入/覆盖玩家画像事实，返回写入条数"""
        if not facts:
            return 0
        now = datetime.now().isoformat()
        rows = [
            (player_id, npc_id, str(key), str(value), float(confidence), now)
            for key, value in facts.items()
            if str(key).strip() and str(value).strip()
        ]
        if not rows:
            return 0
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO player_profiles
                    (player_id, npc_id, fact_key, fact_value, confidence, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(player_id, npc_id, fact_key)
                DO UPDATE SET fact_value=excluded.fact_value,
                              confidence=excluded.confidence,
                              updated_at=excluded.updated_at
                """,
                rows,
            )
            self._conn.commit()
        return len(rows)

    def get_profile(self, player_id: str, npc_id: str) -> Dict[str, str]:
        """读取玩家画像，按更新时间倒序（新的在前）"""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT fact_key, fact_value FROM player_profiles
                 WHERE player_id=? AND npc_id=?
                 ORDER BY updated_at DESC
                """,
                (player_id, npc_id),
            ).fetchall()
        return {row["fact_key"]: row["fact_value"] for row in rows}

    # ---------------- 会话状态 ----------------
    def increment_turn(self, player_id: str, npc_id: str) -> int:
        """轮数 +1 并返回累计轮数"""
        now = datetime.now().isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO session_state (player_id, npc_id, turn_count, updated_at)
                VALUES (?, ?, 1, ?)
                ON CONFLICT(player_id, npc_id)
                DO UPDATE SET turn_count = turn_count + 1, updated_at = excluded.updated_at
                """,
                (player_id, npc_id, now),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT turn_count FROM session_state WHERE player_id=? AND npc_id=?",
                (player_id, npc_id),
            ).fetchone()
        return int(row["turn_count"]) if row else 1

    def get_session_state(self, player_id: str, npc_id: str) -> Dict[str, Any]:
        """读取会话状态（累计轮数、上次固化轮数）"""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT turn_count, last_consolidated_turn, last_consolidated_at
                  FROM session_state WHERE player_id=? AND npc_id=?
                """,
                (player_id, npc_id),
            ).fetchone()
        if not row:
            return {"turn_count": 0, "last_consolidated_turn": 0, "last_consolidated_at": None}
        return {
            "turn_count": int(row["turn_count"]),
            "last_consolidated_turn": int(row["last_consolidated_turn"]),
            "last_consolidated_at": row["last_consolidated_at"],
        }

    def mark_consolidated(self, player_id: str, npc_id: str, turn_count: int) -> None:
        """记录「已固化到第几轮」，避免重复摘要同一批记忆"""
        now = datetime.now().isoformat()
        with self._lock:
            self._conn.execute(
                """
                UPDATE session_state
                   SET last_consolidated_at = ?, last_consolidated_turn = ?
                 WHERE player_id=? AND npc_id=?
                """,
                (now, int(turn_count), player_id, npc_id),
            )
            self._conn.commit()

    # ---------------- 内部工具 ----------------
    @staticmethod
    def _row_to_item(row: sqlite3.Row) -> MemoryItem:
        """数据库行 -> MemoryItem"""
        try:
            metadata = json.loads(row["metadata"] or "{}")
        except (json.JSONDecodeError, TypeError):
            metadata = {}
        return MemoryItem(
            id=row["id"],
            content=row["content"],
            memory_type=row["memory_type"],
            importance=float(row["importance"]),
            timestamp=datetime.fromisoformat(row["timestamp"]),
            last_access_at=(
                datetime.fromisoformat(row["last_access_at"])
                if row["last_access_at"]
                else None
            ),
            access_count=int(row["access_count"]),
            metadata=metadata,
        )

    def close(self) -> None:
        """关闭连接（测试收尾 / 服务关闭时调用）"""
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass


# ---- MemoryStore 全局单例：整个进程共用一个 SQLite 连接 ----
_store_instance: Optional[MemoryStore] = None
_store_lock = threading.Lock()


def get_memory_store(db_path: Optional[Path] = None) -> MemoryStore:
    """获取全局唯一的 MemoryStore（双重检查锁，避免并发重复创建）"""
    global _store_instance
    if _store_instance is None:
        with _store_lock:
            if _store_instance is None:
                _store_instance = MemoryStore(db_path)
    return _store_instance


# ===========================================================================
# 管理层：MemoryManager
# ===========================================================================
# 记忆摘要器的类型签名：
#   输入一批待压缩的记忆，输出 {"summaries": [{"content":..,"importance":..}],
#                              "facts": {"key": "value"}}
# 由 src/agents/summarizer.py 提供基于 LLM 的实现；
# 单元测试里可以传入 None，此时自动降级为「规则摘要」，无需任何大模型。
SummarizerFn = Callable[[List[MemoryItem]], Dict[str, Any]]


class MemoryManager:
    """分层记忆管理器（限定在某一对「玩家 × NPC」的会话范围内）。

    一次对话只操作一个 (player_id, npc_id) 作用域，因此本类实例很轻量：
    它只持有作用域 id 与共享的 MemoryStore，真正的数据都在 SQLite 里。
    这样设计的好处是「跨进程重启后记忆仍在」，且天然做到多玩家/多 NPC 隔离。
    """

    def __init__(
        self,
        player_id: str,
        npc_id: str,
        config: Optional[MemoryConfig] = None,
        store: Optional[MemoryStore] = None,
        summarizer: Optional[SummarizerFn] = None,
        user_id: Optional[str] = None,
        enable_working: bool = True,
        enable_episodic: bool = True,
        enable_semantic: bool = True,
    ):
        """
        Args:
            player_id: 玩家 ID（记忆隔离的第一维度）
            npc_id: NPC 编号（记忆隔离的第二维度）
            config: 记忆配置，默认从 .env 读取
            store: 持久化层，默认使用全局单例
            summarizer: 记忆摘要器；为 None 时固化过程使用规则摘要（不需要大模型）
            user_id: 兼容框架命名；不传则等于 npc_id
            enable_working / enable_episodic / enable_semantic: 分层开关
                （对应框架 MemoryManager 的 enable_xxx 参数）
        """
        self.player_id = player_id
        self.npc_id = npc_id
        self.user_id = user_id or npc_id
        self.config = config or MemoryConfig.from_settings()
        self.store = store or get_memory_store()
        self.summarizer = summarizer

        self.enable_working = enable_working
        self.enable_episodic = enable_episodic
        self.enable_semantic = enable_semantic

        # 记录当前已启用的层，便于日志与调试
        self.memory_types: Dict[str, bool] = {
            MemoryType.WORKING: enable_working,
            MemoryType.EPISODIC: enable_episodic,
            MemoryType.SEMANTIC: enable_semantic,
        }

        # 检索后端懒加载：只有真的需要稠密检索时才加载 embedding 模型，
        # 避免纯词法模式（离线测试）被模型下载拖慢。
        self._embedder = None
        self._embedder_ready = False

    # ==================== 检索后端 ====================
    @property
    def embedder(self):
        if not self._embedder_ready:
            self._embedder_ready = True
            try:
                from src.retrieval.embedder import get_embedder

                self._embedder = get_embedder()
            except Exception as exc:  # noqa: BLE001 embedding 不可用不能拖垮主流程
                self._embedder = None
                log_warning(f"[记忆检索] embedding 后端加载失败，降级为词法检索：{exc}")
        return self._embedder

    @property
    def effective_retrieval_mode(self) -> str:
        """实际生效的检索模式（处理 auto 与降级）。"""
        mode = (settings.RETRIEVAL_MODE or "tfidf").strip().lower()
        if mode == "auto":
            mode = "hybrid" if self.embedder is not None else "bm25"
        if mode in {"dense", "hybrid"} and self.embedder is None:
            mode = "bm25" if mode == "hybrid" else "tfidf"
        if mode not in {"tfidf", "bm25", "dense", "hybrid"}:
            mode = "tfidf"
        return mode

    def _dense_scores(self, query: str, candidates: Sequence[MemoryItem]) -> List[float]:
        """计算查询与候选记忆的稠密语义相似度。"""
        embedder = self.embedder
        if embedder is None:
            return [0.0] * len(candidates)

        try:
            vectors = self._ensure_vectors(candidates, embedder)
            query_vec = embedder.embed_query(query)
            from src.retrieval.embedder import cosine

            return [
                cosine(query_vec, vectors.get(item.id)) if item.id in vectors else 0.0
                for item in candidates
            ]
        except Exception as exc:  # noqa: BLE001
            log_warning(f"[记忆检索] 稠密打分失败，本轮降级为词法：{exc}")
            return [0.0] * len(candidates)

    def _bm25_scores(self, query: str, candidates: Sequence[MemoryItem]) -> List[float]:
        try:
            from src.retrieval.bm25 import BM25

            return BM25([item.content for item in candidates]).scores(query)
        except Exception as exc:  # noqa: BLE001
            log_warning(f"[记忆检索] BM25 打分失败：{exc}")
            return [0.0] * len(candidates)

    def _apply_rerank(
        self,
        query: str,
        candidates: Sequence[MemoryItem],
        fused_values: List[float],
    ) -> Tuple[List[float], Dict[int, float]]:
        """对融合后的前 N 条做 Cross-Encoder 重排。

        返回:
            (新的 relevance 列表, {候选下标: 原始 rerank 分数})

        没被重排的候选 relevance 置 0：它们本来就在 Top-N 之外，
        而最终只取 Top-5，所以不会影响结果；这样也避免把两套分数
        混在一起导致量纲不一致。
        """
        from src.retrieval.rerank import get_reranker

        reranker = get_reranker()
        if reranker is None:
            return fused_values, {}

        order = sorted(
            range(len(candidates)),
            key=lambda i: fused_values[i],
            reverse=True,
        )[: max(1, settings.RERANK_CANDIDATES)]
        try:
            raw_scores = reranker.score(
                query, [candidates[i].content for i in order]
            )
        except Exception as exc:  # noqa: BLE001
            log_warning(f"[记忆检索] rerank 失败，沿用融合分数：{exc}")
            return fused_values, {}

        raw_map = {idx: float(score) for idx, score in zip(order, raw_scores)}
        lo, hi = min(raw_scores), max(raw_scores)
        new_values = [0.0] * len(candidates)
        for idx, score in raw_map.items():
            new_values[idx] = (score - lo) / (hi - lo) if hi - lo > 1e-9 else 0.0
        return new_values, raw_map

    def _ensure_vectors(
        self,
        candidates: Sequence[MemoryItem],
        embedder,
    ) -> Dict[str, np.ndarray]:
        """确保候选记忆都有当前模型的向量，返回 {memory_id: vector}。

        这是「懒索引」：老数据（本次改造前写入的记忆）没有向量，
        第一次被检索时批量补算，之后直接读库。这样不需要数据迁移脚本。
        """
        model = embedder.model_id
        ids = [item.id for item in candidates]
        vectors = self.store.get_vectors(ids, model)

        missing = [item for item in candidates if item.id not in vectors]
        if missing:
            try:
                arr = embedder.embed_documents([item.content for item in missing])
                pairs = [(item.id, arr[i]) for i, item in enumerate(missing)]
                self.store.upsert_vectors(pairs, model)
                vectors.update({item.id: arr[i] for i, item in enumerate(missing)})
            except Exception as exc:  # noqa: BLE001
                log_warning(f"[记忆检索] 补算记忆向量失败：{exc}")
        return vectors

    def _index_memory(self, item: MemoryItem) -> None:
        """记忆写入时同步生成向量（best-effort，失败不影响写入）。"""
        if self.effective_retrieval_mode not in {"dense", "hybrid"}:
            return
        embedder = self.embedder
        if embedder is None:
            return
        try:
            vector = embedder.embed_query(item.content)
            self.store.upsert_vectors([(item.id, vector)], embedder.model_id)
        except Exception as exc:  # noqa: BLE001
            log_warning(f"[记忆检索] 记忆向量写入失败（将在检索时补算）：{exc}")

    # ==================== 轮次 ====================
    def begin_turn(self) -> int:
        """开始新的一轮对话，返回累计轮数。

        轮数落在 SQLite 里而不是内存里，这样服务重启后依然能继续累加，
        「每 N 轮固化一次」的节奏不会因为重启而重置。
        """
        return self.store.increment_turn(self.player_id, self.npc_id)

    @property
    def turn_count(self) -> int:
        """当前累计轮数（只读）"""
        return int(self.store.get_session_state(self.player_id, self.npc_id)["turn_count"])

    # ==================== 写入 ====================
    def add_memory(
        self,
        content: str,
        memory_type: str = MemoryType.WORKING,
        importance: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
        auto_classify: bool = True,
    ) -> Optional[str]:
        """添加一条记忆，返回记忆 id。

        Args:
            content: 记忆内容（原始的玩家消息或 NPC 回复，不带角色前缀）
            memory_type: working / episodic / semantic
            importance: 重要性 0~1；传 None 且 auto_classify=True 时自动评估
            metadata: 附加信息，约定包含 speaker / player_id / npc_id / turn 等
            auto_classify: 是否在 importance 为 None 时自动评估重要性

        Returns:
            记忆 id；若该层被禁用或内容为空则返回 None
        """
        content = (content or "").strip()
        if not content:
            return None
        if not self.memory_types.get(memory_type, False):
            return None  # 该层被显式关闭

        if importance is None:
            importance = self.estimate_importance(content) if auto_classify else 0.5
        importance = max(0.0, min(1.0, float(importance)))

        item = MemoryItem(
            content=content,
            memory_type=memory_type,
            importance=importance,
            metadata={
                "player_id": self.player_id,
                "npc_id": self.npc_id,
                **(metadata or {}),
            },
        )
        self.store.insert_memory(item, self.player_id, self.npc_id)
        # 稠密检索需要向量；词法模式会直接跳过，不产生额外开销
        self._index_memory(item)

        # 短期记忆超出容量时，顺手做一次维护（过期清理 + 容量淘汰）
        if memory_type == MemoryType.WORKING:
            self._enforce_working_capacity()

        return item.id

    def add_exchange(
        self,
        player_message: str,
        npc_reply: str,
        turn: int,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Optional[str], Optional[str]]:
        """把「玩家说的一句 + NPC 回的一句」作为一个来回整体写入短期记忆。

        这样写的好处：检索时能成对召回，NPC 能看到「我问了什么、它答了什么」，
        而不是只看到零散的半句话。
        """
        base_meta = {
            "turn": turn,
            "speaker": "player",
            **(extra_metadata or {}),
        }
        player_id = self.add_memory(player_message, MemoryType.WORKING, metadata=base_meta)
        npc_id = self.add_memory(
            npc_reply,
            MemoryType.WORKING,
            metadata={**base_meta, "speaker": self.npc_id, "reply_to": player_message},
        )
        return player_id, npc_id

    # ==================== 检索 ====================
    def retrieve_memories(
        self,
        query: str,
        limit: Optional[int] = None,
        memory_types: Optional[Sequence[str]] = None,
        min_importance: Optional[float] = None,
    ) -> List[MemoryItem]:
        """检索与 query 最相关的记忆。

        方法名与参数命名对齐框架第 8 章的 MemoryManager.retrieve_memories。

        Args:
            query: 查询文本（通常就是玩家这一轮说的话）
            limit: 返回条数上限，默认取 config.retrieval_limit
            memory_types: 参与检索的记忆类型，默认 working + episodic
            min_importance: 最低重要性过滤，默认取 config.importance_threshold

        Returns:
            按 final_score 降序排列的 MemoryItem 列表（score/score_detail 已填充）
        """
        limit = limit or self.config.retrieval_limit
        min_importance = (
            self.config.importance_threshold if min_importance is None else min_importance
        )
        types = list(memory_types) if memory_types else [
            t for t in (MemoryType.WORKING, MemoryType.EPISODIC)
            if self.memory_types.get(t)
        ]
        if not types:
            return []

        candidates = self.store.fetch_memories(
            self.player_id,
            self.npc_id,
            memory_types=types,
            min_importance=min_importance,
            limit=self.config.max_candidates,
        )

        # 短期记忆的 TTL 过期判断（长期情景记忆不过期）
        now = datetime.now()
        ttl = timedelta(minutes=self.config.working_memory_ttl_minutes)
        candidates = [
            item
            for item in candidates
            if not (
                item.memory_type == MemoryType.WORKING and (now - item.timestamp) > ttl
            )
        ]
        if not candidates:
            return []

        # 空查询 = 「列出最近的记忆」（第 15 章用 query="" 做记忆列表接口），
        # 此时不做相关度打分，直接按时间倒序返回。
        query = (query or "").strip()
        if not query:
            return candidates[:limit]

        # ---- 构造本轮的 TF-IDF 语料：把所有候选记忆当作文档集 ----
        doc_tokens: List[List[str]] = [tokenize(item.content) for item in candidates]
        idf = build_idf(doc_tokens)
        query_tokens = tokenize_unique(query)
        query_vector = tfidf_vector(query_tokens, idf)

        vector_scores = [
            cosine_similarity(query_vector, tfidf_vector(tokens, idf))
            for tokens in doc_tokens
        ]
        keyword_scores = [
            keyword_coverage(query_tokens, set(tokens), idf) for tokens in doc_tokens
        ]
        base_scores = [
            v * self.config.vector_weight + k * self.config.keyword_weight
            for v, k in zip(vector_scores, keyword_scores)
        ]

        mode = self.effective_retrieval_mode
        dense_values: Optional[List[float]] = None
        bm25_values: Optional[List[float]] = None
        fused_values: List[float] = base_scores

        if mode in {"dense", "hybrid"}:
            dense_values = self._dense_scores(query, candidates)
        if mode in {"bm25", "hybrid"}:
            bm25_values = self._bm25_scores(query, candidates)

        if mode == "hybrid" and dense_values is not None and bm25_values is not None:
            from src.retrieval.hybrid import min_max

            weights = {
                "dense": settings.HYBRID_DENSE_WEIGHT,
                "bm25": settings.HYBRID_BM25_WEIGHT,
                "tfidf": settings.HYBRID_TFIDF_WEIGHT,
            }
            total_weight = sum(weights.values()) or 1.0
            fused = (
                min_max(dense_values) * weights["dense"]
                + min_max(bm25_values) * weights["bm25"]
                + min_max(base_scores) * weights["tfidf"]
            ) / total_weight
            fused_values = [float(x) for x in fused]
        elif mode == "dense" and dense_values is not None:
            fused_values = [max(0.0, float(x)) for x in dense_values]
        elif mode == "bm25" and bm25_values is not None:
            from src.retrieval.hybrid import min_max

            fused_values = [float(x) for x in min_max(bm25_values)]

        # 可选：Cross-Encoder 重排。只重排融合后的前 N 条，控制延迟。
        rerank_raw: Dict[int, float] = {}
        if settings.RERANK_ENABLED and len(candidates) > 1:
            fused_values, rerank_raw = self._apply_rerank(query, candidates, fused_values)

        scored: List[MemoryItem] = []
        for i, item in enumerate(candidates):
            # 1) 相关度：tfidf / bm25 / dense / hybrid 四选一
            relevance = fused_values[i]

            # 2) 时间衰减
            time_decay = self._calculate_time_decay(item, now)

            # 3) 重要性权重（区间 [0.8, 1.2]）
            importance_weight = (
                self.config.importance_weight_base
                + item.importance * self.config.importance_weight_scale
            )

            # 4) 最终打分：(相关度 × 时间衰减) × 重要性权重
            final_score = relevance * time_decay * importance_weight

            item.score = final_score
            detail: Dict[str, float] = {
                "vector_score": vector_scores[i],
                "keyword_score": keyword_scores[i],
                "base_relevance": base_scores[i],
                "relevance": relevance,
                "time_decay": time_decay,
                "importance_weight": importance_weight,
            }
            if dense_values is not None:
                detail["dense_score"] = dense_values[i]
            if bm25_values is not None:
                detail["bm25_score"] = bm25_values[i]
            if i in rerank_raw:
                detail["rerank_score"] = rerank_raw[i]
            item.score_detail = detail
            if final_score > 0:
                scored.append(item)

        scored.sort(key=lambda x: x.score, reverse=True)

        # 相关性兜底：如果没有任何一条在词面上命中（例如玩家问「刚才我说了什么」，
        # 而记忆里恰好没有可匹配的词项），就退回到最近的几条短期记忆。
        # 这保证「刚刚说过的话」永远还在上下文里，对话不会因为措辞差异而断片。
        if not scored and self.config.use_recent_fallback:
            recent = [i for i in candidates if i.memory_type == MemoryType.WORKING]
            for item in recent:
                item.score = 0.0
                item.score_detail = {"fallback": 1.0}
            return recent[: min(limit, len(recent))]

        results = scored[:limit]

        # 命中即更新访问计数（体现「哪些记忆经常被想起」）
        self.store.touch_memories([item.id for item in results])
        return results

    def _calculate_time_decay(self, item: MemoryItem, now: Optional[datetime] = None) -> float:
        """时间衰减：越久远的记忆权重越低。

        第 8 章给出了函数名但未给出公式，本项目采用半衰期式幂衰减：
            time_decay = max(min_time_decay, decay_factor ** (age_hours / half_life))
        """
        age_hours = item.age_hours(now)
        decay = self.config.decay_factor ** (
            age_hours / max(self.config.time_decay_half_life_hours, 1e-6)
        )
        return max(self.config.min_time_decay, min(1.0, decay))

    # ==================== 玩家画像 ====================
    def get_profile(self) -> Dict[str, str]:
        """读取 NPC 眼中「这个玩家是谁」的画像事实"""
        if not self.enable_semantic:
            return {}
        return self.store.get_profile(self.player_id, self.npc_id)

    def update_profile(self, facts: Dict[str, Any], confidence: float = 0.7) -> int:
        """写入/更新玩家画像"""
        if not self.enable_semantic or not facts:
            return 0
        return self.store.upsert_profile_facts(
            self.player_id, self.npc_id, facts, confidence
        )

    # ==================== 重要性评估 ====================
    def estimate_importance(self, content: str) -> float:
        """启发式重要性评估（框架第 8 章未定义自动规则，这是本项目的补充实现）。

        规则从 0.5 起步，命中以下条件依次加分，最后裁剪到 [0.1, 1.0]：
          - 文本较长（>=50 / >=100 字）：信息量更大
          - 玩家主动报出身份信息 / 强承诺 / 偏好 / 强调措辞 / 任务线索
          - 含疑问句：玩家在提问，值得记住他关心什么
        """
        score = 0.5
        length = len(content)

        if length >= 50:
            score += 0.10
        if length >= 100:
            score += 0.10

        for keywords, delta in _IMPORTANCE_RULES:
            if any(kw in content for kw in keywords):
                score += delta

        if "?" in content or "？" in content:
            score += 0.05

        return max(0.1, min(1.0, score))

    # ==================== 记忆固化 ====================
    def should_consolidate(self, every_n_turns: int) -> bool:
        """判断是否该触发记忆固化。

        两个触发条件（满足任一即触发）：
          1. 距上次固化又过了 N 轮对话
          2. 短期记忆条数超过容量上限（不固化就会被容量淘汰丢掉）
        """
        state = self.store.get_session_state(self.player_id, self.npc_id)
        turns_since = state["turn_count"] - state["last_consolidated_turn"]
        if turns_since >= max(1, every_n_turns):
            return True
        working_count = self.store.count_memories(
            self.player_id, self.npc_id, MemoryType.WORKING
        )
        return working_count > self.config.working_memory_capacity

    def consolidate(self, force: bool = False) -> Dict[str, Any]:
        """记忆固化：把一批短期记忆压缩成长期情景记忆 + 玩家画像事实。

        这是本项目「对对话内容做摘要存储」的核心实现，也是需求里
        「记忆管理器」最关键的职责。

        流程：
          1. 取出该作用域下的短期记忆（时间升序）
          2. 保留最近 keep_recent 条不动（保证当前对话连贯）
          3. 其余交给 summarizer 压缩成摘要；失败则降级为规则摘要
          4. 摘要写入 episodic，抽取的事实写入玩家画像
          5. 删除已被压缩的短期记忆，并记录固化轮次

        Args:
            force: True 时忽略「是否到阈值」直接固化（供接口手动触发/答辩演示）
        """
        if not (self.enable_working and self.enable_episodic):
            return {"consolidated": False, "reason": "记忆层未启用"}

        state = self.store.get_session_state(self.player_id, self.npc_id)
        if not force and not self.should_consolidate(self._consolidate_interval):
            return {"consolidated": False, "reason": "未达到固化条件"}

        # 取全部短期记忆（时间倒序 -> 反转成时间升序，符合对话发生顺序）
        working = self.store.fetch_memories(
            self.player_id,
            self.npc_id,
            memory_types=[MemoryType.WORKING],
            min_importance=0.0,
            limit=self.config.max_candidates,
        )
        working.reverse()

        keep = max(0, self.config.consolidate_keep_recent)
        if len(working) <= keep:
            return {"consolidated": False, "reason": "待压缩的短期记忆不足"}

        to_compress = working[:-keep] if keep else working

        # ---- 调用摘要器（LLM）或降级为规则摘要 ----
        summary_payload = self._summarize(to_compress)
        summaries = summary_payload.get("summaries", [])
        facts = summary_payload.get("facts", {})
        used_llm = summary_payload.get("used_llm", False)

        # ---- 写入长期情景记忆 ----
        written = 0
        for entry in summaries:
            content = str(entry.get("content", "")).strip()
            if not content:
                continue
            importance = float(
                entry.get("importance", self.config.consolidate_importance_threshold)
            )
            # 低于阈值的摘要直接丢弃，避免长期记忆被琐碎内容灌满
            if importance < self.config.consolidate_importance_threshold:
                continue
            self.add_memory(
                content,
                memory_type=MemoryType.EPISODIC,
                importance=importance,
                metadata={
                    "speaker": "summary",
                    "source": "consolidation",
                    "used_llm": used_llm,
                    "compressed_count": len(to_compress),
                    "turn_range": [
                        to_compress[0].metadata.get("turn"),
                        to_compress[-1].metadata.get("turn"),
                    ],
                },
            )
            written += 1

        # ---- 写入玩家画像 ----
        fact_count = self.update_profile(facts) if facts else 0

        # ---- 删除已压缩的短期记忆，并记录固化进度 ----
        self.store.delete_memories([item.id for item in to_compress])
        self.store.mark_consolidated(self.player_id, self.npc_id, state["turn_count"])

        log_consolidate(
            self.npc_id,
            self.player_id,
            summary_count=written,
            facts=[f"{k}={v}" for k, v in list(facts.items())[:5]],
        )

        return {
            "consolidated": True,
            "compressed_short_term": len(to_compress),
            "new_long_term": written,
            "profile_facts": fact_count,
            "used_llm": used_llm,
        }

    # 固化间隔（由 npc_agent 在构造时用 .env 的值覆盖）
    _consolidate_interval: int = 5

    def set_consolidate_interval(self, every_n_turns: int) -> None:
        """设置「每多少轮触发一次固化」（来自 .env 的 CONSOLIDATE_EVERY_N_TURNS）"""
        self._consolidate_interval = max(1, int(every_n_turns))

    def _summarize(self, memories: List[MemoryItem]) -> Dict[str, Any]:
        """把一批短期记忆压缩成摘要 + 玩家事实。

        优先使用注入的 summarizer（基于大模型）；任何异常都降级为规则摘要，
        保证「摘要失败不会中断对话流程」。
        """
        if self.summarizer is not None:
            try:
                payload = self.summarizer(memories)
                if isinstance(payload, dict) and payload.get("summaries"):
                    payload["used_llm"] = True
                    return payload
                log_warning("[记忆固化] 摘要器返回内容为空，降级为规则摘要")
            except Exception as exc:
                log_warning(f"[记忆固化] 大模型摘要失败（{exc}），降级为规则摘要")

        return self._rule_based_summary(memories)

    def _rule_based_summary(self, memories: List[MemoryItem]) -> Dict[str, Any]:
        """规则摘要（降级方案）：不调用大模型，直接拼接受压内容。

        质量不如 LLM 摘要，但胜在绝不会失败、不消耗 token，
        也能在断网/无 API Key 的场景下让记忆流程完整跑通。
        """
        if not memories:
            return {"summaries": [], "facts": {}, "used_llm": False}

        # 拼接对话内容，单条截断，总长控制在一个合理范围内
        pieces: List[str] = []
        for item in memories:
            speaker = "玩家" if item.speaker == "player" else "NPC"
            pieces.append(f"{speaker}：{truncate(item.content, 80, '')}")
        joined = " / ".join(pieces)
        joined = truncate(joined, 400)

        # 重要性取这批记忆的最大值（最有价值的信息决定摘要价值）
        max_importance = max(item.importance for item in memories)

        return {
            "summaries": [
                {
                    "content": f"（对话摘要·规则降级）{joined}",
                    "importance": max_importance,
                }
            ],
            "facts": {},
            "used_llm": False,
        }

    # ==================== 遗忘 ====================
    def forget_memories(
        self,
        strategy: str = ForgetStrategy.IMPORTANCE_BASED,
        threshold: Optional[float] = None,
        max_age_days: int = 30,
        memory_type: Optional[str] = None,
    ) -> int:
        """按策略遗忘记忆，返回删除条数。

        方法名与参数对齐框架第 8 章：forget_memories(strategy, threshold, max_age_days)

        三种策略（第 8 章只给了语义描述，未给具体算法，这里给出本项目的实现）：
          - importance_based: 删除重要性低于阈值的记忆
          - time_based:       删除超过 max_age_days 天的记忆
          - capacity_based:   条数超过上限时，删除「重要性×时间衰减」得分最低的
        """
        threshold = self.config.importance_threshold if threshold is None else threshold
        now = datetime.now()
        removed = 0

        # 统一先取候选集（这里含低重要性记忆，所以 min_importance 传 0）
        candidates = self.store.fetch_memories(
            self.player_id,
            self.npc_id,
            memory_types=[memory_type] if memory_type else None,
            min_importance=0.0,
            limit=self.config.max_candidates,
        )

        if strategy == ForgetStrategy.IMPORTANCE_BASED:
            doomed = [item for item in candidates if item.importance < threshold]

        elif strategy == ForgetStrategy.TIME_BASED:
            deadline = now - timedelta(days=max_age_days)
            doomed = [item for item in candidates if item.timestamp < deadline]

        elif strategy == ForgetStrategy.CAPACITY_BASED:
            # 只对长期情景记忆做容量控制；短期记忆由 _enforce_working_capacity 管
            episodic = [i for i in candidates if i.memory_type == MemoryType.EPISODIC]
            overflow = len(episodic) - self.config.max_episodic_capacity
            if overflow <= 0:
                doomed = []
            else:
                # 保留价值 = 重要性 × 时间衰减（越新越重要越该留）
                episodic.sort(
                    key=lambda i: i.importance * self._calculate_time_decay(i, now)
                )
                doomed = episodic[:overflow]
        else:
            log_warning(f"[记忆遗忘] 未知策略 {strategy}，跳过")
            return 0

        removed = self.store.delete_memories([item.id for item in doomed])
        log_forget(self.npc_id, strategy, removed)
        return removed

    def run_maintenance(self) -> Dict[str, int]:
        """日常维护：TTL 过期清理 + 重要性遗忘 + 容量淘汰。

        在每次对话结束后顺手调用，成本很低（都是本地 SQLite 操作）。
        """
        stats: Dict[str, int] = {}

        # 1) 短期记忆 TTL 过期
        deadline = datetime.now() - timedelta(minutes=self.config.working_memory_ttl_minutes)
        working = self.store.fetch_memories(
            self.player_id,
            self.npc_id,
            memory_types=[MemoryType.WORKING],
            min_importance=0.0,
            limit=self.config.max_candidates,
        )
        expired = [i for i in working if i.timestamp < deadline]
        if expired:
            stats["expired_working"] = self.store.delete_memories([i.id for i in expired])

        # 2) 低重要性记忆
        stats["forgotten_importance"] = self.forget_memories(
            ForgetStrategy.IMPORTANCE_BASED,
            threshold=self.config.importance_threshold,
            memory_type=MemoryType.EPISODIC,  # 短期记忆不因重要性低被删，只按 TTL/容量
        )

        # 3) 长期记忆容量淘汰
        stats["forgotten_capacity"] = self.forget_memories(
            ForgetStrategy.CAPACITY_BASED, memory_type=MemoryType.EPISODIC
        )

        return {k: v for k, v in stats.items() if v}

    def _enforce_working_capacity(self) -> int:
        """短期记忆容量控制：条数超上限时删掉最旧的。

        注意这里**不按重要性删**——短期记忆的价值就是「刚刚说过」，
        删掉最新的话会直接让对话断片，所以严格按时间顺序淘汰最旧的。
        """
        working = self.store.fetch_memories(
            self.player_id,
            self.npc_id,
            memory_types=[MemoryType.WORKING],
            min_importance=0.0,
            limit=self.config.max_candidates,
        )
        overflow = len(working) - self.config.working_memory_capacity
        if overflow <= 0:
            return 0
        # fetch 是时间倒序，末尾就是最旧的
        oldest = working[-overflow:]
        return self.store.delete_memories([item.id for item in oldest])

    # ==================== 查询 / 清空 ====================
    def get_all_memories(
        self, limit: int = 20, memory_type: Optional[str] = None
    ) -> List[MemoryItem]:
        """列出记忆（不做相关度打分，按时间倒序），供调试接口使用"""
        return self.store.fetch_memories(
            self.player_id,
            self.npc_id,
            memory_types=[memory_type] if memory_type else None,
            min_importance=0.0,
            limit=limit,
        )

    def clear_memory_type(self, memory_type: Optional[str] = None) -> int:
        """清空指定类型的记忆；memory_type 为 None 时清空全部。

        方法名对齐第 15 章对框架 API 的实际调用。
        """
        return self.store.delete_by_type(self.player_id, self.npc_id, memory_type)

    def reset_scope(self) -> int:
        """清空该作用域的**全部**数据：记忆 + 玩家画像 + 会话轮次计数。

        与 clear_memory_type() 的区别：
            clear_memory_type(None) 只删 memories 表里的行，
            玩家的画像和轮次计数会留下来；
            而 reset_scope() 是一次彻底的"从此素不相识"，用于测试隔离，
            或答辩演示前把状态重置到"初次见面"。

        Returns:
            被删除的记忆条数（不含画像与计数）
        """
        removed = self.store.count_memories(self.player_id, self.npc_id)
        self.store.delete_scope_everything(self.player_id, self.npc_id)
        return removed

    def get_memory_stats(self) -> Dict[str, Any]:
        """当前作用域的记忆统计。

        说明：框架第 8 章只在工具层暴露 stats 动作，未定义 MemoryManager
        上的方法名，这里命名为 get_memory_stats 并提供 get_stats 别名。
        """
        state = self.store.get_session_state(self.player_id, self.npc_id)
        working = self.store.count_memories(self.player_id, self.npc_id, MemoryType.WORKING)
        episodic = self.store.count_memories(self.player_id, self.npc_id, MemoryType.EPISODIC)
        return {
            "player_id": self.player_id,
            "npc_id": self.npc_id,
            "working_count": working,
            "episodic_count": episodic,
            "profile_fact_count": len(self.get_profile()),
            "working_capacity": self.config.working_memory_capacity,
            "episodic_capacity": self.config.max_episodic_capacity,
            "turn_count": state["turn_count"],
            "last_consolidated_turn": state["last_consolidated_turn"],
        }

    # 别名：方便调用方按框架文档里的 get_stats 习惯使用
    get_stats = get_memory_stats

    def format_context(self, memories: List[MemoryItem], max_items: int = 6) -> str:
        """把检索结果格式化成给大模型看的「记忆上下文」文本。

        输出形如：
            【你记得的事】
            - (刚才) 玩家：我叫李雷，是个游侠
            - (3天前) 玩家提到他父亲叫赵铁山
        """
        if not memories:
            return ""

        lines: List[str] = []
        now = datetime.now()
        for item in memories[:max_items]:
            # 用相对时间描述，比绝对时间戳更自然，也更省 token
            age_hours = item.age_hours(now)
            if age_hours < 1:
                when = "刚才"
            elif age_hours < 24:
                when = f"{int(age_hours)}小时前"
            else:
                when = f"{int(age_hours / 24)}天前"

            speaker = "玩家" if item.speaker == "player" else "你"
            source = "（你之前的回忆）" if item.memory_type == MemoryType.EPISODIC else ""
            lines.append(f"- ({when}) {speaker}：{item.content}{source}")

        return "\n".join(lines)

    def format_profile(self) -> str:
        """把玩家画像格式化成提示词片段"""
        profile = self.get_profile()
        if not profile:
            return ""
        return "\n".join(f"- {key}：{value}" for key, value in profile.items())


# ===========================================================================
# 便捷函数：给「只想知道某玩家与某 NPC 的记忆概况」的调用方用
# ===========================================================================
def describe_scope(player_id: str, npc_id: str) -> Dict[str, Any]:
    """不构造完整管理器，直接查询某个作用域的记忆概况"""
    manager = MemoryManager(player_id=player_id, npc_id=npc_id)
    return manager.get_memory_stats()
