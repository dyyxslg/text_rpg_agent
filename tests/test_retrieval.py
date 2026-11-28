"""检索层测试：BM25、哈希向量、融合、指标。"""

from __future__ import annotations

import numpy as np

from src.retrieval.bm25 import BM25
from src.retrieval.embedder import HashingEmbedder, cosine
from src.retrieval.hybrid import min_max, rrf_fuse
from src.retrieval.metrics import evaluate, ndcg_at_k, recall_at_k, reciprocal_rank


DOCS = [
    "玩家想打一把进山打猎用的短刀",
    "老板娘说今年的麦酒涨价了",
    "北边的矿洞上个月塌了",
]


def test_bm25_ranks_keyword_match_first():
    scores = BM25(DOCS).scores("打猎用的刀")
    assert scores[0] == max(scores)
    assert scores[0] > 0


def test_bm25_handles_empty_query():
    assert BM25(DOCS).scores("") == [0.0, 0.0, 0.0]


def test_hashing_embedder_is_deterministic_and_normalized():
    emb = HashingEmbedder(dim=128)
    a = emb.embed_query("玩家叫李雷")
    b = emb.embed_query("玩家叫李雷")
    assert np.allclose(a, b)
    assert abs(float(np.linalg.norm(a)) - 1.0) < 1e-5
    assert emb.embed_documents(["a", "b"]).shape == (2, 128)


def test_cosine_bounds():
    emb = HashingEmbedder()
    v = emb.embed_query("短刀")
    assert 0.99 < cosine(v, v) <= 1.0


def test_min_max_and_rrf():
    assert list(min_max([1, 2, 3])) == [0.0, 0.5, 1.0]
    fused = rrf_fuse([[0.9, 0.1, 0.0], [0.0, 0.1, 0.9]])
    assert fused[0] > fused[1] and fused[2] > fused[1]


def test_metrics_known_values():
    ranked = ["a", "b", "c", "d"]
    relevant = ["a", "c"]
    assert recall_at_k(ranked, relevant, 1) == 0.5
    assert recall_at_k(ranked, relevant, 3) == 1.0
    assert reciprocal_rank(ranked, relevant) == 1.0
    assert 0 < ndcg_at_k(ranked, relevant, 3) < 1

    summary = evaluate({"q": ranked}, {"q": relevant})
    assert summary["recall@5"] == 1.0
    assert summary["mrr@10"] == 1.0
