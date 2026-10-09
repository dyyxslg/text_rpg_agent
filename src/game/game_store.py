"""
玩法状态持久化层（独立 SQLite 库）

====================================================================
职责
====================================================================
只负责「按 player_id 存取玩法状态」这一件事，不含任何规则判断：

  - affinity    好感度：某玩家在某个 NPC 心里的分值（0~100）
  - clue_state  线索：某玩家已经拿到的线索
  - dice_log    判定流水：每一次掷骰的完整结果

任务进度、场景是否解锁这些都**不存表** —— 它们是由上面三张表推导出来的
（见 quests.py 的说明）。这样做的好处是「玩家做过什么」只有一份真相源，
不会出现「任务面板说完成了、但线索还没拿到」这种自相矛盾的状态。

====================================================================
并发安全（照搬 MemoryStore 的成熟做法）
====================================================================
FastAPI 会在线程池里并发调用同步逻辑，而 sqlite3 的连接对象默认不允许跨线程。
这里的处理与 `src/agents/memory_manager.py` 的 MemoryStore 完全一致：

  - `check_same_thread=False` 允许跨线程复用同一个连接；
  - 安全性由一把 `threading.RLock` 保证 —— 所有数据库操作都必须先拿到锁；
  - 开 WAL 模式，让读和写可以并行，避免 "database is locked"。

不另起炉灶是有意的：一个项目里两套存储用同一种并发方案，
读代码的人（和答辩时的评委）不必重新理解一遍。
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.utils.config import settings
from src.utils.logger import log_info

# 好感度取值范围。定在这里而不是散落各处，避免出现「有的地方夹到 1~100、
# 有的地方夹到 0~99」这种不一致。
AFFINITY_MIN = 0
AFFINITY_MAX = 100


class GameStore:
    """玩法状态的 SQLite 持久化层"""

    _SCHEMA = """
    -- 好感度：某玩家在某个 NPC 心里的分值
    -- 只存 value，不存 level —— 「0-30 冷淡 / 31-60 中立 / 61-100 友好」这个分档
    -- 规则写在 affinity.py 里按值现算，避免分档规则改了以后表里还留着旧档位。
    CREATE TABLE IF NOT EXISTS affinity (
        player_id  TEXT NOT NULL,
        npc_id     TEXT NOT NULL,
        value      INTEGER NOT NULL DEFAULT 50,
        updated_at TEXT NOT NULL,
        PRIMARY KEY (player_id, npc_id)
    );

    -- 线索：玩家已经解锁的线索。没解锁过的线索不在这里出现。
    CREATE TABLE IF NOT EXISTS clue_state (
        player_id   TEXT NOT NULL,
        clue_id     TEXT NOT NULL,
        source_npc  TEXT,
        unlocked_at TEXT NOT NULL,
        PRIMARY KEY (player_id, clue_id)
    );

    -- 判定流水：每一次掷骰都记一笔。
    -- 这张表是「骰子事件能被 NPC 记住」之外的第二份凭据：
    -- 线索/任务的解锁条件里有一种就是「曾对某 NPC 达成过某档判定」，
    -- 靠查这张表来判断，而不是靠把状态再存一遍。
    CREATE TABLE IF NOT EXISTS dice_log (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        player_id     TEXT NOT NULL,
        npc_id        TEXT NOT NULL,
        action        TEXT NOT NULL DEFAULT '',
        action_type   TEXT NOT NULL DEFAULT '',
        roll          INTEGER NOT NULL,
        modifier      INTEGER NOT NULL DEFAULT 0,
        total         INTEGER NOT NULL,
        dc            INTEGER NOT NULL,
        outcome       TEXT NOT NULL,
        affinity_delta INTEGER NOT NULL DEFAULT 0,
        created_at    TEXT NOT NULL
    );

    -- 条件求值时的典型查询是「这个玩家对某个 NPC 有没有达成过某档判定」，
    -- 因此按 (player_id, npc_id, action_type) 建索引。
    CREATE INDEX IF NOT EXISTS idx_dice_scope
        ON dice_log(player_id, npc_id, action_type);
    """

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path or self.default_path())
        # 目录可能还不存在（首次运行），先建出来，否则 sqlite3.connect 会报
        # "unable to open database file"，而且报错信息完全看不出是缺目录。
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path), check_same_thread=False, timeout=15.0
        )
        # 让查询结果能按列名取值（row["value"]），可读性远好于 row[2]
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(self._SCHEMA)
            self._conn.commit()

    @staticmethod
    def default_path() -> Path:
        """默认库路径：data/game/game_state.db（与记忆库 data/memory/ 并列）"""
        return Path(settings.DATA_DIR) / "game" / "game_state.db"

    # =====================================================================
    # 好感度
    # =====================================================================
    def get_affinity(self, player_id: str, npc_id: str, default: int = 50) -> int:
        """读好感度；没记录过就返回 default（默认 50 = 中立起步）"""
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM affinity WHERE player_id=? AND npc_id=?",
                (player_id, npc_id),
            ).fetchone()
        return int(row["value"]) if row else int(default)

    def set_affinity(self, player_id: str, npc_id: str, value: int) -> int:
        """写好感度（自动夹到 0~100），返回夹紧后的值"""
        value = max(AFFINITY_MIN, min(AFFINITY_MAX, int(value)))
        now = datetime.now().isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO affinity (player_id, npc_id, value, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(player_id, npc_id)
                DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                """,
                (player_id, npc_id, value, now),
            )
            self._conn.commit()
        return value

    def all_affinity(self, player_id: str) -> Dict[str, int]:
        """该玩家对全部 NPC 的好感度（只含已有记录的；没记录的由调用方补默认值）"""
        with self._lock:
            rows = self._conn.execute(
                "SELECT npc_id, value FROM affinity WHERE player_id=?",
                (player_id,),
            ).fetchall()
        return {row["npc_id"]: int(row["value"]) for row in rows}

    # =====================================================================
    # 线索
    # =====================================================================
    def unlocked_clue_ids(self, player_id: str) -> List[str]:
        """该玩家已解锁的线索 id 列表"""
        with self._lock:
            rows = self._conn.execute(
                "SELECT clue_id FROM clue_state WHERE player_id=? ORDER BY unlocked_at",
                (player_id,),
            ).fetchall()
        return [row["clue_id"] for row in rows]

    def unlock_clue(self, player_id: str, clue_id: str, source_npc: str = "") -> bool:
        """解锁一条线索。返回 True 表示这次是新解锁的（False = 早就有了）。

        幂等：重复解锁不会报错、也不会覆盖首次解锁时间 ——
        首次解锁时间在界面上是「你什么时候听说的」，不该被后来的重复判定冲掉。
        """
        now = datetime.now().isoformat()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO clue_state (player_id, clue_id, source_npc, unlocked_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(player_id, clue_id) DO NOTHING
                """,
                (player_id, clue_id, source_npc, now),
            )
            self._conn.commit()
            return cur.rowcount > 0

    # =====================================================================
    # 判定流水
    # =====================================================================
    def log_dice(
        self,
        player_id: str,
        npc_id: str,
        action: str,
        action_type: str,
        roll: int,
        modifier: int,
        total: int,
        dc: int,
        outcome: str,
        affinity_delta: int = 0,
    ) -> int:
        """记一笔判定，返回自增 id"""
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO dice_log
                    (player_id, npc_id, action, action_type, roll, modifier,
                     total, dc, outcome, affinity_delta, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    player_id, npc_id, action, action_type, roll, modifier,
                    total, dc, outcome, affinity_delta, datetime.now().isoformat(),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def best_outcome(
        self, player_id: str, npc_id: Optional[str] = None, action_type: Optional[str] = None
    ) -> List[str]:
        """取出该玩家（可限定 NPC / 行动类型）历史上达成过的全部判定档位。

        返回的是档位字符串列表，交给 conditions.py 去比大小 ——
        「历史上有没有达成过 ≥ 优秀成功」这种条件，用列表 + 档位排序来判断，
        比写一串 SQL 的 IN/>= 更容易读懂，也免得把档位顺序写进 SQL 里。
        """
        sql = "SELECT outcome FROM dice_log WHERE player_id=?"
        params: List[Any] = [player_id]
        if npc_id:
            sql += " AND npc_id=?"
            params.append(npc_id)
        if action_type:
            sql += " AND action_type=?"
            params.append(action_type)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [row["outcome"] for row in rows]

    def recent_dice(
        self, player_id: str, npc_id: Optional[str] = None, limit: int = 10
    ) -> List[Dict[str, Any]]:
        """最近若干条判定记录（接口展示 / 调试用，新的在前）"""
        sql = "SELECT * FROM dice_log WHERE player_id=?"
        params: List[Any] = [player_id]
        if npc_id:
            sql += " AND npc_id=?"
            params.append(npc_id)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(int(limit))
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    # =====================================================================
    # 重置与统计
    # =====================================================================
    def reset_player(self, player_id: str) -> Dict[str, int]:
        """清空某玩家的玩法状态，返回各表删除条数。

        ★ 只删玩法库里的三张表，**绝不碰记忆库** ——
          记忆该由 /api/memory 的接口去管，两边不能互相越权。
        """
        removed: Dict[str, int] = {}
        with self._lock:
            for table in ("affinity", "clue_state", "dice_log"):
                cur = self._conn.execute(
                    f"DELETE FROM {table} WHERE player_id=?", (player_id,)
                )
                removed[table] = cur.rowcount
            self._conn.commit()
        return removed

    def stats(self, player_id: Optional[str] = None) -> Dict[str, Any]:
        """统计信息：给了 player_id 就报该玩家的，否则报全库的"""
        where, params = ("", []) if not player_id else (" WHERE player_id=?", [player_id])
        out: Dict[str, Any] = {"db_path": str(self.db_path)}
        with self._lock:
            for table in ("affinity", "clue_state", "dice_log"):
                row = self._conn.execute(
                    f"SELECT COUNT(*) AS n FROM {table}{where}", params
                ).fetchone()
                out[table] = int(row["n"])
            if player_id:
                row = self._conn.execute(
                    "SELECT COUNT(DISTINCT player_id) AS n FROM affinity"
                ).fetchone()
                out["player_scopes"] = int(row["n"])
        return out

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None  # type: ignore[assignment]


# ===========================================================================
# 全局单例（双重检查锁，与 deps.get_store / get_character_store 同一套路）
# ===========================================================================
#
# 为什么用双重检查锁而不是 functools.lru_cache：见 src/api/deps.py 顶部
# 那段说明 —— lru_cache 在并发首次调用时可能构造多次，
# 对 SQLite 来说就是真的开出两个连接。
_game_store: Optional[GameStore] = None
_game_store_lock = threading.Lock()


def get_game_store(path: Optional[Path] = None) -> GameStore:
    """获取全局唯一的玩法状态库"""
    global _game_store
    if _game_store is None:  # 第一次检查：无锁快路径
        with _game_store_lock:
            if _game_store is None:  # 第二次检查：持锁，防止并发重复构造
                _game_store = GameStore(path)
                log_info(f"[玩法] 状态库就绪：{_game_store.db_path}")
    return _game_store


def reset_game_store() -> None:
    """丢弃单例（仅供测试：换库或重开时用）"""
    global _game_store
    with _game_store_lock:
        if _game_store is not None:
            _game_store.close()
        _game_store = None
