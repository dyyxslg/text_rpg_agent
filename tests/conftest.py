"""pytest 全局配置。

必须在导入 src.* 之前设置环境变量：config.settings 在模块导入时就会
读取 .env 与环境变量，晚一步设置就不生效。
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 用独立的临时记忆库，避免污染真实存档
_TMP = Path(tempfile.mkdtemp(prefix="rpg_agent_test_"))
os.environ.setdefault("MEMORY_DB_PATH", str(_TMP / "test_memory.db"))
os.environ.setdefault("LLM_MOCK", "true")
os.environ.setdefault("RETRIEVAL_MODE", "hybrid")
os.environ.setdefault("EMBEDDING_BACKEND", "hash")
os.environ.setdefault("ENABLE_TOOL_CALLING", "true")
os.environ.setdefault("GUARDRAILS_ENABLED", "true")
os.environ.setdefault("LOG_LEVEL", "WARNING")

import pytest  # noqa: E402


@pytest.fixture()
def tmp_db(tmp_path: Path):
    from src.agents.memory_manager import MemoryStore

    store = MemoryStore(tmp_path / "memory.db")
    yield store
    store.close()
