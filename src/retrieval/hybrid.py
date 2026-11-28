"""混合检索：BM25 词法 + Dense 语义的分数融合。

====================================================================
为什么是「混合」而不是「直接换向量库」
====================================================================
单一路径各有盲区：

  - BM25 / TF-IDF：精确词命中强，但玩家换个说法（「短刀」→「兵器」）
    就召回不到，中文尤其明显；
  - Dense embedding：语义泛化强，但对专有名词、编号、精确短语
    反而不如词法检索稳定，且模型可能把「老张」和「老王」编码得很近。

混合检索让两者互补。融合方式有两种常见做法：

  1. **分数加权**（weighted sum）：各自 min-max 归一化后加权；
     实现简单，但归一化对离群分数敏感；
  2. **RRF（Reciprocal Rank Fusion）**：只看名次不看分数，
     `score = Σ 1/(k + rank)`。对分数量纲不敏感，工业界更常用。

本模块两种都提供；记忆检索默认用加权（因为还要乘时间衰减与重要性，
分数需要保持在可解释的 0~1 量级），评测脚本里两种都跑，用数据选。

====================================================================
可解释性
====================================================================
每条结果的 score_detail 都保留 lexical / dense / fused 三个分量，
方便解释「这条记忆为什么被召回」，也方便做消融实验。
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from src.retrieval.embedder import cosine
from src.utils.text_utils import build_idf, cosine_similarity, keyword_coverage, tokenize, tokenize_unique, tfidf_vector


# ===========================================================================
# 归一化与融合
# ===========================================================================
def min_max(scores: Sequence[float]) -> np.ndarray:
    arr = np.asarray(list(scores), dtype=np.float32)
    if arr.size == 0:
        return arr
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-9:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def weighted_fuse(
    components: Dict[str, Sequence[float]],
    weights: Dict[str, float],
) -> np.ndarray:
    """把多路分数各自 min-max 归一化后加权求和。"""
    total: np.ndarray | None = None
    for name, scores in components.items():
        weight = float(weights.get(name, 0.0))
        if weight <= 0:
            continue
        part = min_max(scores) * weight
        total = part if total is None else total + part
    if total is None:
        size = len(next(iter(components.values()))) if components else 0
        return np.zeros(size, dtype=np.float32)
    return total


def rrf_fuse(score_arrays: Sequence[Sequence[float]], k: int = 60) -> np.ndarray:
    """Reciprocal Rank Fusion：只按名次融合，不依赖分数尺度。"""
    if not score_arrays:
        return np.zeros(0, dtype=np.float32)
    n = len(score_arrays[0])
    total = np.zeros(n, dtype=np.float32)
    for scores in score_arrays:
        arr = np.asarray(scores, dtype=np.float32)
        order = np.argsort(-arr)
        for rank, idx in enumerate(order, start=1):
            total[idx] += 1.0 / (k + rank)
    return total


# ===========================================================================
# 词法评分：TF-IDF + 关键词覆盖
# ===========================================================================
def lexical_scores(query: str, documents: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    """返回 (tfidf_vector_scores, keyword_coverage_scores)。

    与 memory_manager 原打分口径一致：
        base_relevance = vector_score * 0.7 + keyword_score * 0.3
    这里拆开返回，便于消融实验与混合融合。
    """
    if not documents:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    doc_tokens = [tokenize(doc) for doc in documents]
    idf = build_idf(doc_tokens)
    query_tokens = tokenize_unique(query)
    query_vec = tfidf_vector(query_tokens, idf)

    vector_scores = np.array(
        [cosine_similarity(query_vec, tfidf_vector(tokens, idf)) for tokens in doc_tokens],
        dtype=np.float32,
    )
    keyword_scores = np.array(
        [keyword_coverage(query_tokens, set(tokens), idf) for tokens in doc_tokens],
        dtype=np.float32,
    )
    return vector_scores, keyword_scores


def lexical_base(vector_scores: np.ndarray, keyword_scores: np.ndarray) -> np.ndarray:
    return vector_scores * 0.7 + keyword_scores * 0.3


# ===========================================================================
# 稠密评分
# ===========================================================================
def dense_scores(query: str, documents: Sequence[str], embedder) -> np.ndarray:
    """查询与每篇文档的余弦相似度。embedder 为 None 时返回全零。"""
    if embedder is None or not documents:
        return np.zeros(len(documents), dtype=np.float32)

    doc_vectors = embedder.embed_documents(documents)
    query_vector = embedder.embed_query(query)
    return np.array(
        [cosine(query_vector, doc_vectors[i]) for i in range(len(documents))],
        dtype=np.float32,
    )
