"""
文本处理工具：零依赖的中英文分词 + TF-IDF 相似度

为什么不用 jieba？
    记忆检索需要给「记忆内容」和「玩家当前问题」算相关度。中文必须分词，
    但 jieba 会引入额外依赖和词典加载开销（首次加载几百毫秒）。
    本模块采用「英文/数字按词切 + 中文按字符 bigram 切」的方案：
      - 完全不依赖第三方库，启动即用
      - 中文 bigram 能覆盖绝大多数「李雷」「打猎」「银子」这类双字关键词
      - 缺点：会产生「在村」这类跨词边界的无意义片段，
        但这些片段的文档频率(df)很高，会被 IDF 自动压低权重

与框架第 8 章的对齐关系：
    第 8 章的 WorkingMemory 词法检索公式为
        base_relevance = vector_score * 0.7 + keyword_score * 0.3
    其中 vector_score 文档明确说明是「TF-IDF 词项向量余弦相似度」
    （不是稠密语义向量），keyword_score 是关键词匹配分。
    本模块提供的 cosine_similarity() 与 keyword_coverage()
    正好分别对应这两项，因此我们无需任何 embedding 模型即可复现该公式。
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Set

# ---------------------------------------------------------------------------
# 正则与常量
# ---------------------------------------------------------------------------
# 汉字范围：基本区 + 扩展 A 区
_CJK_RUN_RE = re.compile(r"[一-鿿㐀-䶿]+")
# 拉丁字母/数字/下划线，按词整体切分
_LATIN_RE = re.compile(r"[a-z0-9_]+")

# 最小停用词表：只收录完全没有实义的虚词与代词。
# 刻意保持精简——像「不」「上」「里」这些词在对话里有实义
# （例如「不知道」「村口老槐树底下」），过滤掉反而会损失检索信号。
_STOPWORDS: Set[str] = {
    "的", "了", "是", "在", "和", "与", "也", "都", "就", "很",
    "而", "及", "着", "过", "呢", "吧", "啊", "吗", "呀", "哦", "嗯",
    "我", "你", "他", "她", "它", "们", "这", "那", "个",
    "a", "an", "the", "is", "are", "of", "to", "and", "or", "in", "on",
}


# ---------------------------------------------------------------------------
# 分词
# ---------------------------------------------------------------------------
def normalize(text: str) -> str:
    """文本归一化。

    NFKC 会把全角字母/数字/标点转成半角（例如「ＡＢＣ１２３」->「ABC123」），
    再统一转小写，保证「Python」「ｐｙｔｈｏｎ」「PYTHON」能匹配到同一个词。
    """
    if not text:
        return ""
    return unicodedata.normalize("NFKC", text).lower()


def tokenize(text: str) -> List[str]:
    """把一段文本切成词项列表（本模块最核心的函数）。

    规则：
      1. 英文/数字：按完整单词切（python、3d、hello_world）
      2. 中文：对每段连续汉字，同时产出
         - 所有 2-gram 字符组合：'我在村口' -> ['我在','在村','村口']
         - 所有单字：           '我在村口' -> ['我','在','村','口']
         单字的作用是兜住「剑」「银」这类单字查询（bigram 匹配不到），
         其噪音由 IDF 自然抑制。
      3. 去掉停用词（只过滤单字/单词级别的停用词）
    """
    text = normalize(text)
    if not text:
        return []

    tokens: List[str] = []

    # 1) 英文/数字词
    for word in _LATIN_RE.findall(text):
        if word not in _STOPWORDS:
            tokens.append(word)

    # 2) 中文：bigram + 单字
    for run in _CJK_RUN_RE.findall(text):
        # bigram
        if len(run) >= 2:
            for i in range(len(run) - 1):
                tokens.append(run[i : i + 2])
        # 单字（过滤停用词）
        for ch in run:
            if ch not in _STOPWORDS:
                tokens.append(ch)

    return tokens


def tokenize_unique(text: str) -> List[str]:
    """分词并去重，保持首次出现顺序（用于关键词覆盖率计算）"""
    seen: Set[str] = set()
    result: List[str] = []
    for token in tokenize(text):
        if token not in seen:
            seen.add(token)
            result.append(token)
    return result


# ---------------------------------------------------------------------------
# TF-IDF
# ---------------------------------------------------------------------------
def term_frequencies(tokens: Sequence[str]) -> Dict[str, float]:
    """计算词频，并使用「次线性 TF」：tf = 1 + ln(count)。

    次线性 TF 可以避免某个词在长文本里出现很多次就主导整个向量
    （例如 NPC 反复说「打铁」不应该让「打铁」权重无限膨胀）。
    """
    counts = Counter(tokens)
    return {term: 1.0 + math.log(count) for term, count in counts.items()}


def build_idf(documents: Sequence[Sequence[str]]) -> Dict[str, float]:
    """根据语料计算每个词的 IDF 权重。

    使用平滑公式（与 scikit-learn 一致）：
        idf(t) = ln((1 + N) / (1 + df(t))) + 1
    其中 N 为文档总数，df(t) 为包含该词的文档数。
    +1 保证即使某词出现在所有文档里，权重也不会变成 0。

    Args:
        documents: 已分好词的文档列表（本项目里每个记忆条目算一篇文档）

    Returns:
        {词: idf 权重}
    """
    n_docs = len(documents)
    if n_docs == 0:
        return {}

    df: Counter = Counter()
    for tokens in documents:
        df.update(set(tokens))  # 用 set 保证「文档是否包含该词」只算一次

    return {
        term: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0
        for term, freq in df.items()
    }


def tfidf_vector(tokens: Sequence[str], idf: Dict[str, float]) -> Dict[str, float]:
    """把分词结果转成 L2 归一化的 TF-IDF 向量。

    归一化之后，两个向量的点积就是余弦相似度，
    因此 cosine_similarity() 可以直接做点积，无需再除以模长。

    语料里没出现过的词（idf 缺失）按「训练语料外的新词」处理：
    给它一个高于平均的默认权重，避免新信息被直接忽略。
    """
    tf = term_frequencies(tokens)
    # 未见词的默认 idf：取已有 idf 的最大值，或退化为 1.0
    default_idf = max(idf.values()) if idf else 1.0

    vector = {term: freq * idf.get(term, default_idf) for term, freq in tf.items()}

    norm = math.sqrt(sum(w * w for w in vector.values()))
    if norm > 0:
        vector = {term: w / norm for term, w in vector.items()}
    return vector


def cosine_similarity(vec_a: Dict[str, float], vec_b: Dict[str, float]) -> float:
    """两个已归一化 TF-IDF 向量的余弦相似度（直接点积），范围 [0, 1]。

    对应第 8 章公式里的 vector_score。
    """
    if not vec_a or not vec_b:
        return 0.0
    # 遍历较短的向量以减少比较次数
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    return sum(weight * vec_b.get(term, 0.0) for term, weight in vec_a.items())


def keyword_coverage(
    query_tokens: Iterable[str],
    doc_tokens: Set[str],
    idf: Dict[str, float],
    default_idf: float = 1.0,
) -> float:
    """关键词匹配分：查询词在文档中被覆盖的比例（按 IDF 加权）。

    定义（第 8 章未给出具体公式，这里采用可解释的「查询覆盖率」）：
        score = sum(idf[t] for t in query if t in doc) / sum(idf[t] for t in query)

    含义：玩家提问里的关键词，有多少被这条记忆覆盖到了。
    稀有词（idf 高，如「赵铁山」「银子」）命中时贡献更大，
    常见词（idf 低，如「什么」）命中时贡献很小。

    对应第 8 章公式里的 keyword_score。
    """
    query_terms = set(query_tokens)
    if not query_terms:
        return 0.0

    total = sum(idf.get(t, default_idf) for t in query_terms)
    if total <= 0:
        return 0.0

    hit = sum(idf.get(t, default_idf) for t in query_terms if t in doc_tokens)
    return hit / total


# ---------------------------------------------------------------------------
# 其他小工具
# ---------------------------------------------------------------------------
def truncate(text: str, limit: int = 100, suffix: str = "...") -> str:
    """按字符数截断文本（用于日志与摘要降级）"""
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit] + suffix


def jaccard_similarity(tokens_a: Iterable[str], tokens_b: Iterable[str]) -> float:
    """杰卡德相似度，作为辅助指标（集合交并比）"""
    set_a, set_b = set(tokens_a), set(tokens_b)
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def extract_key_terms(text: str, top_k: int = 8, idf: Dict[str, float] | None = None) -> List[str]:
    """抽取文本里最具信息量的词项（按 IDF 排序，越稀有越靠前）。

    用于日志展示与「规则摘要」降级方案，不是检索主路径。
    """
    tokens = tokenize_unique(text)
    if not tokens:
        return []

    terms = [t for t in tokens if len(t) >= 2]  # 优先保留多字词，可读性更好
    if not terms:
        terms = tokens

    if idf:
        terms.sort(key=lambda t: idf.get(t, 0.0), reverse=True)
    return terms[:top_k]
