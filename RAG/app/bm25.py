"""BM25 检索（纯 Python 实现，零外部依赖）。

为什么要 BM25：
TF-IDF 余弦按「词频 × 逆文档频率」线性加权，缺少词频饱和与长度归一，
长文档天然占优。BM25 对词频做饱和（k1）并惩罚过长文档（b），在关键词
匹配场景通常比裸 TF-IDF 更稳。

与 TF-IDF 的 char_wb n-gram 不同，BM25 这里按「英文/数字整词 + 中文逐字」
切词，两路排序互补；W10 用 RRF（倒数排名融合）合并，不需要两路分数可比。

已知取舍：
- 中文逐字切，丢掉了词组与语序信息；同义词仍不识别
- 只适合作为词法第二路，语义召回仍依赖后续 dense / 重排
"""
from __future__ import annotations

import math
import re
from collections import Counter

# 英文/数字/下划线取整词，中文按单字切
_TOKEN_RE = re.compile(r'[A-Za-z0-9_]+|[\u4e00-\u9fff]')


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25:
    """BM25Okapi 的简化实现。"""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.n_docs = len(docs)
        self.doc_freqs = [Counter(d) for d in docs]
        self.doc_len = [len(d) for d in docs]
        self.avgdl = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0

        df = Counter()
        for d in docs:
            for tok in set(d):
                df[tok] += 1
        # 加 1 的平滑形式，避免 df 接近 N 时 idf 为负
        self.idf = {
            tok: math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for tok, freq in df.items()
        }

    def scores(self, query_tokens: list[str]) -> list[float]:
        """返回每个文档对查询的 BM25 分数。"""
        avgdl = self.avgdl or 1.0
        result = []
        for i in range(self.n_docs):
            freq = self.doc_freqs[i]
            dl = self.doc_len[i]
            score = 0.0
            for tok in query_tokens:
                tf = freq.get(tok)
                if not tf:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * dl / avgdl)
                score += self.idf.get(tok, 0.0) * tf * (self.k1 + 1) / denom
            result.append(score)
        return result
