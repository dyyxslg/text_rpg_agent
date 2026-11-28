"""记忆检索离线评测：TF-IDF vs BM25 vs Dense vs Hybrid。

用法（在项目根目录执行）：

    python -m eval.retrieval_eval
    python -m eval.retrieval_eval --embedding hash
    python -m eval.retrieval_eval --json eval/results/retrieval_eval.json

评测集在 eval/dataset.json：48 条游戏记忆 + 26 条查询，
查询分为词法型（精确关键词）、语义型（换一种说法）、混合型三类，
相关文档由人工标注。

这个脚本解决的问题是「改造后到底好了多少」：
  - TF-IDF：原版词法打分（基线）
  - BM25：词频饱和 + 长度归一化的词法打分
  - Dense：纯本地 BGE 向量语义检索
  - Hybrid：BM25 + Dense + TF-IDF 加权融合（线上默认）
  - Hybrid-RRF：按名次融合，对分数尺度不敏感

输出 Recall@1/3/5、MRR@10、nDCG@5，并给出分类别（词法/语义/混合）
的对比，方便在简历和答辩里用具体数字说明收益。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

# 允许直接 `python eval/retrieval_eval.py` 运行
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from src.retrieval.bm25 import BM25
from src.retrieval.embedder import get_embedder, reset_embedder
from src.retrieval.hybrid import lexical_base, lexical_scores, min_max, rrf_fuse
from src.retrieval.metrics import evaluate
from src.retrieval.rerank import get_reranker, reset_reranker as reset_reranker_model
from src.utils.config import settings


def load_dataset(path: Path) -> tuple[List[dict], List[dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["memories"], data["queries"]


def rank_ids(scores: np.ndarray, doc_ids: List[str]) -> List[str]:
    order = np.argsort(-scores)
    return [doc_ids[i] for i in order]


def build_rankings(
    memories: List[dict],
    queries: List[dict],
    embedder,
    weights,
    reranker=None,
    rerank_candidates: int = 20,
) -> Dict[str, Dict[str, List[str]]]:
    doc_ids = [m["id"] for m in memories]
    texts = [m["text"] for m in memories]

    # 预计算所有查询的分数矩阵
    modes = ["tfidf", "bm25", "dense", "hybrid", "hybrid_rrf"]
    if reranker is not None:
        modes.append("hybrid_rerank")
    per_mode: Dict[str, Dict[str, List[str]]] = {mode: {} for mode in modes}

    bm25_index = BM25(texts)
    doc_vectors = embedder.embed_documents(texts) if embedder is not None else None

    for q in queries:
        qid, query = q["id"], q["query"]

        vec_scores, kw_scores = lexical_scores(query, texts)
        tfidf_scores = lexical_base(vec_scores, kw_scores)
        bm25_scores = np.asarray(bm25_index.scores(query), dtype=np.float32)

        if doc_vectors is not None:
            qvec = embedder.embed_query(query)
            dense_scores = np.asarray(doc_vectors @ qvec, dtype=np.float32)
        else:
            dense_scores = np.zeros(len(texts), dtype=np.float32)

        per_mode["tfidf"][qid] = rank_ids(tfidf_scores, doc_ids)
        per_mode["bm25"][qid] = rank_ids(bm25_scores, doc_ids)
        per_mode["dense"][qid] = rank_ids(dense_scores, doc_ids)

        hybrid = (
            min_max(dense_scores) * weights["dense"]
            + min_max(bm25_scores) * weights["bm25"]
            + min_max(tfidf_scores) * weights["tfidf"]
        ) / (sum(weights.values()) or 1.0)
        per_mode["hybrid"][qid] = rank_ids(hybrid, doc_ids)

        rrf = rrf_fuse([bm25_scores, dense_scores, tfidf_scores])
        per_mode["hybrid_rrf"][qid] = rank_ids(rrf, doc_ids)

        if reranker is not None:
            order = list(np.argsort(-hybrid))
            top = order[: max(1, rerank_candidates)]
            rest = [i for i in order if i not in set(top)]
            scores = reranker.score(query, [texts[i] for i in top])
            reranked = [top[j] for j in np.argsort(-np.asarray(scores))]
            per_mode["hybrid_rerank"][qid] = [doc_ids[i] for i in reranked + rest]

    return per_mode


def evaluate_by_type(
    rankings: Dict[str, List[str]], queries: List[dict]
) -> Dict[str, Dict[str, float]]:
    result: Dict[str, Dict[str, float]] = {}
    for qtype in ("lexical", "semantic", "mixed"):
        subset = {q["id"]: q["relevant"] for q in queries if q["type"] == qtype}
        if subset:
            result[qtype] = evaluate(rankings, subset)
    return result


def format_table(rows: List[tuple]) -> str:
    header = f"{'模式':<12}{'Recall@1':>10}{'Recall@3':>10}{'Recall@5':>10}{'MRR@10':>10}{'nDCG@5':>10}"
    lines = [header, "-" * len(header)]
    for name, metrics in rows:
        lines.append(
            f"{name:<12}{metrics['recall@1']:>10.3f}{metrics['recall@3']:>10.3f}"
            f"{metrics['recall@5']:>10.3f}{metrics['mrr@10']:>10.3f}{metrics['ndcg@5']:>10.3f}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="记忆检索离线评测")
    parser.add_argument("--dataset", default=str(Path(__file__).parent / "dataset.json"))
    parser.add_argument("--embedding", default="auto", choices=["auto", "fastembed", "hash"])
    parser.add_argument("--json", dest="json_path", default="")
    parser.add_argument("--no-rerank", action="store_true", help="跳过 cross-encoder 重排")
    parser.add_argument("--rerank-model", default=settings.RERANK_MODEL)
    parser.add_argument("--rerank-candidates", type=int, default=20)
    args = parser.parse_args()

    reset_embedder()
    reset_reranker_model()
    started = time.perf_counter()
    embedder = get_embedder(args.embedding)
    memories, queries = load_dataset(Path(args.dataset))

    reranker = None
    if not args.no_rerank:
        print(f"加载 cross-encoder：{args.rerank_model}（首次约 570MB）...")
        reranker = get_reranker(args.rerank_model)

    weights = {
        "dense": settings.HYBRID_DENSE_WEIGHT,
        "bm25": settings.HYBRID_BM25_WEIGHT,
        "tfidf": settings.HYBRID_TFIDF_WEIGHT,
    }

    print("=" * 78)
    print("记忆检索离线评测")
    print("=" * 78)
    print(f"记忆条数：{len(memories)}    查询条数：{len(queries)}")
    print(f"Embedding：{getattr(embedder, 'model_id', 'none')}    "
          f"权重：dense={weights['dense']} bm25={weights['bm25']} tfidf={weights['tfidf']}")
    print()

    rankings = build_rankings(
        memories,
        queries,
        embedder,
        weights,
        reranker=reranker,
        rerank_candidates=args.rerank_candidates,
    )
    qrels = {q["id"]: q["relevant"] for q in queries}

    mode_order = ["tfidf", "bm25", "dense", "hybrid", "hybrid_rrf"]
    if reranker is not None:
        mode_order.append("hybrid_rerank")

    rows = []
    summary: Dict[str, Dict[str, float]] = {}
    for mode in mode_order:
        metrics = evaluate(rankings[mode], qrels)
        summary[mode] = metrics
        rows.append((mode, metrics))

    print(format_table(rows))

    # 分类别对比：语义型查询最能体现向量检索的价值
    print()
    print("分类别看 Recall@5 / MRR@10：")
    print(f"{'模式':<12}{'词法 R@5':>12}{'词法 MRR':>12}{'语义 R@5':>12}{'语义 MRR':>12}{'混合 R@5':>12}{'混合 MRR':>12}")
    print("-" * 84)
    by_type: Dict[str, Dict[str, Dict[str, float]]] = {}
    for mode in mode_order:
        detail = evaluate_by_type(rankings[mode], queries)
        by_type[mode] = detail
        cells = []
        for qtype in ("lexical", "semantic", "mixed"):
            d = detail.get(qtype, {})
            cells.append(f"{d.get('recall@5', 0):>12.3f}{d.get('mrr@10', 0):>12.3f}")
        print(f"{mode:<12}" + "".join(cells))

    # 基线提升幅度
    base = summary["tfidf"]
    best = summary["hybrid"]
    print()
    print("Hybrid 相对 TF-IDF 基线：")
    for key in ("recall@1", "recall@5", "mrr@10", "ndcg@5"):
        delta = best[key] - base[key]
        pct = (delta / base[key] * 100) if base[key] else 0.0
        print(f"  {key:<10} {base[key]:.3f} → {best[key]:.3f}   "
              f"({delta:+.3f}, {pct:+.1f}%)")

    if "hybrid_rerank" in summary:
        reranked = summary["hybrid_rerank"]
        print()
        print(f"Cross-Encoder 重排相对 Hybrid（Top-1 重点看）：")
        for key in ("recall@1", "recall@3", "recall@5", "mrr@10", "ndcg@5"):
            delta = reranked[key] - best[key]
            pct = (delta / best[key] * 100) if best[key] else 0.0
            print(f"  {key:<10} {best[key]:.3f} → {reranked[key]:.3f}   "
                  f"({delta:+.3f}, {pct:+.1f}%)")

    elapsed = time.perf_counter() - started
    print()
    print(f"评测耗时：{elapsed:.2f}s")

    if args.json_path:
        out = Path(args.json_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset": str(Path(args.dataset).name),
            "memory_count": len(memories),
            "query_count": len(queries),
            "embedding": getattr(embedder, "model_id", "none"),
            "weights": weights,
            "rerank_model": getattr(reranker, "model_id", None),
            "rerank_candidates": args.rerank_candidates,
            "summary": summary,
            "by_type": by_type,
            "elapsed_seconds": round(elapsed, 2),
        }
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"结果已写入：{out}")


if __name__ == "__main__":
    main()
