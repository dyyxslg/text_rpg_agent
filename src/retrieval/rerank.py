"""Cross-Encoder 重排（Rerank）。

====================================================================
为什么召回之后还要重排
====================================================================
BM25 / 向量检索都是「双塔」结构：query 和 document 分别编码，
只在最后算一次相似度。优点是快、可离线建索引；缺点是 query 和
document 之间**没有逐词交互**，对「换一种说法的长问题」容易排不准。

Cross-Encoder 把 (query, document) 拼在一起送进模型，让注意力在
两者之间充分交互，再输出一个相关性分数。它很慢（每个候选一次前向），
所以典型用法是：

    召回 Top-20（BM25/向量/混合） → Cross-Encoder 重排 → 取 Top-5

本项目用 fastembed 的 ONNX 版 BGE reranker，不需要 PyTorch/GPU。
模型首次下载约 570MB（int8 版），之后常驻内存。

====================================================================
可降级
====================================================================
reranker 是**可选增强**：模型下载失败、内存不足、离线环境时
get_reranker() 返回 None，调用方继续使用召回分数，主链路不中断。
"""

from __future__ import annotations

import os
import threading
from typing import List, Optional, Sequence

from src.utils.config import settings
from src.utils.logger import log_info, log_warning


class CrossEncoderReranker:
    """BGE / Jina 系列的 ONNX 交叉编码器。"""

    def __init__(self, model_name: str, cache_dir: Optional[str] = None):
        # 国内网络默认走 HF 镜像；用户显式设置时不覆盖
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model_id = f"cross-encoder:{model_name}"
        self._model = TextCrossEncoder(model_name=model_name, cache_dir=cache_dir)

    def score(self, query: str, documents: Sequence[str]) -> List[float]:
        """返回每个 (query, document) 的相关性分数，越大越相关。"""
        if not documents:
            return []
        return [float(x) for x in self._model.rerank(query, list(documents))]


_reranker: Optional[CrossEncoderReranker] = None
_reranker_lock = threading.Lock()
_reranker_failed = False


def get_reranker(model_name: Optional[str] = None) -> Optional[CrossEncoderReranker]:
    """获取全局 reranker；失败返回 None（调用方继续用召回分数）。"""
    global _reranker, _reranker_failed

    if _reranker is not None:
        return _reranker
    if _reranker_failed:
        return None

    name = model_name or settings.RERANK_MODEL
    with _reranker_lock:
        if _reranker is not None:
            return _reranker
        if _reranker_failed:
            return None
        try:
            cache_dir = str(settings.PROJECT_ROOT / "data" / "models")
            _reranker = CrossEncoderReranker(name, cache_dir=cache_dir)
            log_info(f"[检索] 已加载 cross-encoder 重排模型：{_reranker.model_id}")
            return _reranker
        except Exception as exc:  # noqa: BLE001 重排失败不能拖垮检索
            _reranker_failed = True
            log_warning(f"[检索] 重排模型不可用，跳过 rerank：{exc}")
            return None


def reset_reranker() -> None:
    global _reranker, _reranker_failed
    with _reranker_lock:
        _reranker = None
        _reranker_failed = False


def rerank_scores(
    query: str,
    documents: Sequence[str],
    model_name: Optional[str] = None,
) -> Optional[List[float]]:
    """便捷函数：重排一组文档，模型不可用返回 None。"""
    reranker = get_reranker(model_name)
    if reranker is None:
        return None
    try:
        return reranker.score(query, documents)
    except Exception as exc:  # noqa: BLE001
        log_warning(f"[检索] rerank 推理失败：{exc}")
        return None
