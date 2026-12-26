"""混合检索：TF-IDF(char 2-3 gram) + BM25，RRF 倒数排名融合。

W07 验收要求：返回文本 + 来源，重复导入无重复。
W10 加第二路 BM25 与 RRF 融合，50 题对照见 RAG/eval/compare_hybrid.json：
recall@1 从 0.8462 提到 0.8974、recall@5 从 0.9487 提到 0.9744。

为什么用 RRF（倒数排名融合）而不是分数加权：
TF-IDF 余弦与 BM25 分数纲量不同、不可直接相加；RRF 只依赖两个排名列表
（score = Σ 1/(K + 名次)），无需调权重，对两路的绝对值不敏感。

Hit.score 现在是融合分，量级约 1/(60+名次)（0.01~0.03），
不再是余弦相似度，不能拿旧的余弦阈值去卡它。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bm25 import BM25, tokenize
from embed import INDEX_PATH, load_index

RRF_K = 60          # RRF 平滑常数，沿用检索文献常用值
CANDIDATE_N = 20    # 每路先取前 N 个候选参与融合

# BM25 结果缓存：索引文件未变（mtime 相同）就复用，避免每次请求重建
_bm25_cache: dict = {}


@dataclass
class Hit:
    id: str
    score: float
    text: str
    page: int
    order: int
    doc_id: str = ''
    doc_name: str = ''


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    """cos(a,b)，手动写一遍而不是用 sklearn.metrics.pairwise.cosine_similarity，
    因为 W07 验收要求能讲清余弦相似度是什么。"""
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(a @ b / (na * nb))


def _get_bm25(chunks: list[dict]) -> BM25:
    key = INDEX_PATH.stat().st_mtime_ns
    if _bm25_cache.get('key') == key:
        return _bm25_cache['bm25']
    bm25 = BM25([tokenize(c['text']) for c in chunks])
    _bm25_cache.update(key=key, bm25=bm25)
    return bm25


def _top_indices(scores: list[float], candidate_n: int) -> list[int]:
    """按分数降序取前 N 个，过滤掉非正值。"""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    return [i for i in order if scores[i] > 0][:candidate_n]


def search(query: str, top_k: int = 5) -> list[Hit]:
    data = load_index()
    vectorizer: object = data['vectorizer']
    matrix: np.ndarray = data['matrix']
    chunks: list[dict] = data['chunks']

    # 第一路：TF-IDF 余弦（字面 2-3 gram）
    q = vectorizer.transform([query]).toarray()[0]
    tfidf_scores = [_cosine(q, row) for row in matrix]

    # 第二路：BM25（英文整词 + 中文单字）
    bm25_scores = _get_bm25(chunks).scores(tokenize(query))

    # RRF 融合：两路各取前 N 名，按名次累加倒数
    fused: dict[int, float] = {}
    for ranking in (_top_indices(tfidf_scores, CANDIDATE_N),
                    _top_indices(bm25_scores, CANDIDATE_N)):
        for rank, idx in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (RRF_K + rank)

    order = sorted(fused, key=lambda i: -fused[i])[:top_k]
    return [
        Hit(
            id=chunks[i]['id'],
            score=fused[i],
            text=chunks[i]['text'],
            page=chunks[i]['page'],
            order=chunks[i]['order'],
            doc_id=chunks[i].get('doc_id', ''),
            doc_name=chunks[i].get('doc_name', chunks[i].get('doc_id', '')),
        )
        for i in order
    ]


if __name__ == '__main__':
    # 冒烟测试：断言写在运行时，避免「注释说命中、实际不命中」的注释过期问题
    cases = [
        ('重写 equals 必须重写什么方法', 12),
        ('finally 块里能写 return 吗', 21),
        ('表名不能用什么形式的名词', 27),
    ]
    passed = 0
    for q, want in cases:
        hits = search(q, top_k=2)
        top_page = hits[0].page if hits else None
        ok = top_page == want
        passed += ok
        print(f"\nQ: {q}")
        print(f"  期望 page {want}  Top1 page {top_page}  {'PASS' if ok else 'FAIL'}")
        for h in hits:
            print(f'  [{h.score:.4f}] {h.doc_name} page={h.page} id={h.id[:10]}... {h.text[:50]}...')
    print(f'\n冒烟测试 {passed}/{len(cases)} PASS')
