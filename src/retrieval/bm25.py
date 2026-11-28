"""BM25 词法检索（Okapi BM25）。

====================================================================
为什么在 TF-IDF 之外还要 BM25
====================================================================
两者都是词袋模型，但 BM25 有两项 TF-IDF 没有的修正：

  1. **词频饱和**（k1）—— 一个词出现 10 次并不比出现 2 次相关 5 倍，
     BM25 用 `tf*(k1+1)/(tf+k1)` 让词频收益递减；
  2. **文档长度归一化**（b）—— 长文档天然更容易命中查询词，
     BM25 按文档长度与平均长度的比值做惩罚。

在「记忆条目长短不一」的场景里（一句寒暄 vs 一段史诗事件），
这两项修正比朴素 TF-IDF 更稳。实现只用 Python 标准库 + math，
不引入 rank_bm25 之类的依赖。

参数取业界常用默认值：k1=1.5，b=0.75。
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Sequence

from src.utils.text_utils import tokenize


class BM25:
    """对一组文档建索引，并对查询打分。"""

    def __init__(
        self,
        documents: Sequence[str],
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.k1 = k1
        self.b = b
        self.doc_tokens: List[List[str]] = [tokenize(doc) for doc in documents]
        self.doc_len: List[int] = [len(tokens) for tokens in self.doc_tokens]
        self.avgdl: float = (
            sum(self.doc_len) / len(self.doc_len) if self.doc_len else 0.0
        )

        # 文档频率
        df: Counter = Counter()
        for tokens in self.doc_tokens:
            df.update(set(tokens))
        n = len(self.doc_tokens)
        # 平滑 IDF，避免负值（出现在超过一半文档里的词）
        self.idf: Dict[str, float] = {
            term: math.log(1.0 + (n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

        # 每篇文档的词频
        self.tf: List[Counter] = [Counter(tokens) for tokens in self.doc_tokens]

    def scores(self, query: str) -> List[float]:
        """返回查询对每篇文档的 BM25 分数（长度 = 文档数）。"""
        query_terms = tokenize(query)
        result = [0.0] * len(self.doc_tokens)
        if not query_terms or not self.doc_tokens:
            return result

        for i, tf in enumerate(self.tf):
            dl = self.doc_len[i] or 1
            score = 0.0
            for term in query_terms:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / (self.avgdl or 1.0))
                score += idf * (freq * (self.k1 + 1.0)) / denom
            result[i] = score
        return result
