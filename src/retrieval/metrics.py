"""检索评测指标：Recall@K / MRR / nDCG@K。

====================================================================
为什么需要这些指标
====================================================================
「感觉检索变准了」不是工程结论。做检索改造（TF-IDF → 混合检索）时，
必须能用一组带标注的查询回答两个问题：

  1. 相关记忆有没有被召回？      → Recall@K
  2. 相关记忆排得够不够靠前？    → MRR / nDCG@K

指标定义：
  - Recall@K：前 K 条里命中的相关文档数 / 全部相关文档数
  - MRR：第一个相关结果的名次倒数的平均（越接近 1 越好）
  - nDCG@K：按名次折损的增益，gain=1 表示相关，折损 log2(rank+1)
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence


def recall_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    rel = set(relevant)
    if not rel:
        return 0.0
    hit = len(set(ranked[:k]) & rel)
    return hit / len(rel)


def reciprocal_rank(ranked: Sequence[str], relevant: Iterable[str], k: int = 10) -> float:
    rel = set(relevant)
    for i, doc_id in enumerate(ranked[:k], start=1):
        if doc_id in rel:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    rel = set(relevant)
    if not rel:
        return 0.0
    dcg = 0.0
    for i, doc_id in enumerate(ranked[:k], start=1):
        if doc_id in rel:
            dcg += 1.0 / math.log2(i + 1)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(rel), k) + 1))
    return dcg / ideal if ideal > 0 else 0.0


def evaluate(
    rankings: Dict[str, List[str]],
    qrels: Dict[str, List[str]],
    k_values: Sequence[int] = (1, 3, 5),
) -> Dict[str, float]:
    """对多组查询汇总指标。

    Args:
        rankings: {query_id: [按相关性降序排列的文档 id]}
        qrels:    {query_id: [相关文档 id]}
    """
    result: Dict[str, float] = {}
    n = len(qrels)
    if n == 0:
        return result

    for k in k_values:
        result[f"recall@{k}"] = sum(
            recall_at_k(rankings.get(qid, []), rel, k) for qid, rel in qrels.items()
        ) / n

    result["mrr@10"] = sum(
        reciprocal_rank(rankings.get(qid, []), rel, 10) for qid, rel in qrels.items()
    ) / n

    result["ndcg@5"] = sum(
        ndcg_at_k(rankings.get(qid, []), rel, 5) for qid, rel in qrels.items()
    ) / n

    return {key: round(value, 4) for key, value in result.items()}
