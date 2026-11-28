"""记忆混合检索测试：向量落库、混合打分、隔离、模型失效。"""

from __future__ import annotations

from src.agents.memory_manager import MemoryManager, MemoryType
from src.utils.config import settings


def _seed(mm: MemoryManager):
    mm.add_memory("玩家想打一把进山打猎用的短刀，太重的拿不动", MemoryType.WORKING, importance=0.9)
    mm.add_memory("老板娘说今年的麦酒涨价了，一壶要多两个铜板", MemoryType.WORKING, importance=0.5)
    mm.add_memory("村子北边的矿洞上个月塌了，死了两个人", MemoryType.WORKING, importance=0.8)


def test_vectors_are_stored_and_reused(tmp_db):
    mm = MemoryManager("p1", "npc_blacksmith", store=tmp_db)
    _seed(mm)

    assert mm.effective_retrieval_mode in {"hybrid", "bm25"}
    stats = tmp_db.vector_stats()
    assert stats["total_vectors"] == 3
    assert stats["dim"] > 0

    results = mm.retrieve_memories("我想找件趁手的家伙上山打猎", limit=3)
    assert results
    assert "短刀" in results[0].content
    assert "dense_score" in results[0].score_detail
    assert "bm25_score" in results[0].score_detail


def test_retrieval_is_isolated_by_player_and_npc(tmp_db):
    mm = MemoryManager("p1", "npc_blacksmith", store=tmp_db)
    _seed(mm)

    other_player = MemoryManager("p2", "npc_blacksmith", store=tmp_db)
    other_npc = MemoryManager("p1", "npc_tavern", store=tmp_db)
    assert other_player.retrieve_memories("短刀") == []
    assert other_npc.retrieve_memories("短刀") == []


def test_vector_model_mismatch_is_ignored(tmp_db):
    mm = MemoryManager("p1", "npc_blacksmith", store=tmp_db)
    _seed(mm)
    ids = [item.id for item in mm.get_all_memories()]
    assert len(ids) == 3
    # 换模型名后旧向量不应被误用（读取时按 model 过滤）
    assert tmp_db.get_vectors(ids, "some-other-model") == {}
    assert len(tmp_db.get_vectors(ids, mm.embedder.model_id)) == 3


def test_deleting_memory_cascades_vectors(tmp_db):
    mm = MemoryManager("p1", "npc_blacksmith", store=tmp_db)
    _seed(mm)
    mm.clear_memory_type(MemoryType.WORKING)
    assert tmp_db.vector_stats()["total_vectors"] == 0


def test_tfidf_mode_still_works(tmp_db, monkeypatch):
    monkeypatch.setattr(settings, "RETRIEVAL_MODE", "tfidf")
    mm = MemoryManager("p1", "npc_blacksmith", store=tmp_db)
    _seed(mm)
    results = mm.retrieve_memories("打猎用的刀", limit=3)
    assert results
    assert "短刀" in results[0].content
    assert "dense_score" not in results[0].score_detail


def test_rerank_can_reorder_results(tmp_db, monkeypatch):
    """交叉编码器打分应能覆盖融合排序，且分数进入 score_detail。"""
    from src.retrieval import rerank as rerank_module

    class FakeReranker:
        model_id = "fake-reranker"

        def score(self, query, documents):
            return [10.0 if "麦酒" in doc else 0.0 for doc in documents]

    monkeypatch.setattr(settings, "RERANK_ENABLED", True)
    monkeypatch.setattr(rerank_module, "get_reranker", lambda *a, **k: FakeReranker())

    mm = MemoryManager("p1", "npc_blacksmith", store=tmp_db)
    _seed(mm)
    results = mm.retrieve_memories("我想喝点东西", limit=3)
    assert results
    assert "麦酒" in results[0].content
    assert "rerank_score" in results[0].score_detail
