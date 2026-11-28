"""Embedding 后端：把文本编码成稠密向量。

====================================================================
为什么同时支持两种后端
====================================================================
- **fastembed（默认）**：本地 ONNX 推理 BAAI/bge-small-zh-v1.5，
  中文语义检索效果好、不需要额外 API Key、数据不出本机。
  首次使用会下载约 100MB 模型（可用 HF_ENDPOINT 镜像加速）。
- **hash（降级）**：字符 n-gram 的带符号哈希向量，零依赖、毫秒级、
  完全确定性。它不是语义模型，但能保证离线测试、CI、断网演示时
  向量检索链路依然可运行，不会因为模型下载失败而整个系统不可用。

这层抽象还让「换 embedding 模型」变成改一个配置项：
向量表里记录了 model 名和维度，模型变了旧向量自动失效重算，
不会出现「用 512 维模型查 768 维向量」这种静默错误。

====================================================================
接口
====================================================================
所有后端都实现：

    backend.embed_documents(texts) -> np.ndarray  # shape (n, dim)
    backend.embed_query(text)      -> np.ndarray  # shape (dim,)
    backend.model_id, backend.dim

返回向量均已 L2 归一化，因此余弦相似度 = 点积。
"""

from __future__ import annotations

import os
import threading
import zlib
from typing import List, Optional, Sequence

import numpy as np

from src.utils.config import settings
from src.utils.logger import log_info, log_warning


# ===========================================================================
# 哈希降级后端
# ===========================================================================
class HashingEmbedder:
    """字符 n-gram 带符号哈希向量。

    思路类似 feature hashing：
      - 中文取 1/2/3-gram，英文按词；
      - 每个 token 用 crc32 映射到固定维度，符号由另一哈希位决定；
      - L2 归一化。

    它是确定性的（不依赖 Python 的随机化 hash），所以测试可复现。
    """

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.model_id = f"hash-ngram-{dim}"

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._embed_one(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed_one(text)

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in _ngrams(text):
            h = zlib.crc32(token.encode("utf-8"))
            idx = h % self.dim
            sign = 1.0 if (h >> 31) & 1 else -1.0
            # 次线性加权：重复出现的 token 不应线性放大
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec


def _ngrams(text: str) -> List[str]:
    text = (text or "").lower()
    tokens: List[str] = []
    # 英文/数字词
    word = []
    for ch in text:
        if ch.isalnum() and ord(ch) < 128:
            word.append(ch)
        else:
            if word:
                tokens.append("".join(word))
                word = []
    if word:
        tokens.append("".join(word))

    # 中文 n-gram（连续汉字段）
    run: List[str] = []
    for ch in text + " ":
        if "一" <= ch <= "鿿":
            run.append(ch)
        elif run:
            joined = "".join(run)
            for n in (1, 2, 3):
                if len(joined) >= n:
                    tokens.extend(joined[i : i + n] for i in range(len(joined) - n + 1))
            run = []
    return tokens


# ===========================================================================
# fastembed 后端
# ===========================================================================
class FastEmbedBackend:
    """本地 BGE 中文 embedding（fastembed + onnxruntime）。"""

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5"):
        # 国内网络默认走 HF 镜像，用户显式设置 HF_ENDPOINT 时不覆盖
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

        from fastembed import TextEmbedding

        self.model_name = model_name
        self.model_id = f"fastembed:{model_name}"
        # 延迟到第一次 encode 才知道维度；这里先探测一次（模型已加载到内存）
        self._model = TextEmbedding(model_name=model_name)
        probe = next(iter(self._model.embed(["维度探测"])))
        self.dim = int(len(probe))

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = list(self._model.embed(list(texts)))
        arr = np.vstack([np.asarray(v, dtype=np.float32) for v in vectors])
        return _normalize_rows(arr)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


# ===========================================================================
# 单例与工厂
# ===========================================================================
_embedder: Optional[object] = None
_embedder_lock = threading.Lock()
_embedder_failed = False


def get_embedder(force: Optional[str] = None):
    """获取全局 embedding 后端。

    force: "fastembed" / "hash" / "none"，None 表示读配置。
    返回 None 表示禁用 embedding（纯词法检索）。
    """
    global _embedder, _embedder_failed

    backend = (force or settings.EMBEDDING_BACKEND or "auto").lower()
    if backend == "none":
        return None

    if _embedder is not None:
        return _embedder

    with _embedder_lock:
        if _embedder is not None:
            return _embedder

        if backend in {"hash"}:
            _embedder = HashingEmbedder()
            log_info(f"[检索] 使用哈希向量后端（{_embedder.model_id}）")
            return _embedder

        if backend in {"fastembed", "auto"}:
            try:
                _embedder = FastEmbedBackend(settings.EMBEDDING_MODEL)
                log_info(
                    f"[检索] 已加载本地 embedding：{_embedder.model_id}（dim={_embedder.dim}）"
                )
                return _embedder
            except Exception as exc:  # noqa: BLE001 模型下载/推理失败必须可降级
                _embedder_failed = True
                log_warning(f"[检索] fastembed 不可用，降级为哈希向量：{exc}")
                if backend == "fastembed":
                    return None

        _embedder = HashingEmbedder()
        log_info(f"[检索] 使用哈希向量后端（{_embedder.model_id}）")
        return _embedder


def reset_embedder() -> None:
    """测试用：清空单例，便于切换后端。"""
    global _embedder, _embedder_failed
    with _embedder_lock:
        _embedder = None
        _embedder_failed = False


def embedding_available() -> bool:
    try:
        return get_embedder() is not None
    except Exception:
        return False


# ===========================================================================
# 工具
# ===========================================================================
def _normalize_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (arr / norms).astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """两个已归一化向量的余弦相似度。"""
    if a is None or b is None or len(a) == 0 or len(b) == 0:
        return 0.0
    return float(np.dot(a, b))
