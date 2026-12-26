"""W10 对照实验：TF-IDF / BM25 / 两路 RRF 融合。

用法（仓库根目录）：
    python RAG/eval/run_hybrid_eval.py

产物：
    compare_hybrid.json —— 三种检索在同一份 questions.json、同一索引上的
    recall@1 / recall@k / MRR 对照。

口径校验：本脚本的 tfidf 行应与 run_eval.py 产出的 baseline_tfidf.json
完全一致；不一致说明索引或环境变了，先排查再谈提升。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import sklearn

BASE = Path(__file__).resolve().parent
APP = BASE.parent / 'app'
sys.path.insert(0, str(APP))

from bm25 import BM25, tokenize  # noqa: E402
from embed import load_index  # noqa: E402
from index import _cosine  # noqa: E402

QUESTIONS = BASE / 'questions.json'
REPORT = BASE / 'compare_hybrid.json'
RRF_K = 60  # RRF 平滑常数，常用 60


def _ranked(items: list[tuple[int, float]]) -> list[int]:
    """按分数降序返回下标，过滤掉非正值。"""
    return [i for i, s in sorted(items, key=lambda x: -x[1]) if s > 0]


def main(top_k: int = 5, candidate_n: int = 20) -> None:
    data = json.loads(QUESTIONS.read_text(encoding='utf-8'))
    index = load_index()
    vectorizer = index['vectorizer']
    matrix = index['matrix']
    chunks = index['chunks']

    bm25 = BM25([tokenize(c['text']) for c in chunks])
    n_docs = len(chunks)

    def tfidf_rank(question: str) -> list[int]:
        q = vectorizer.transform([question]).toarray()[0]
        scores = [_cosine(q, matrix[i]) for i in range(n_docs)]
        return _ranked(list(enumerate(scores)))

    def bm25_rank(question: str) -> list[int]:
        scores = bm25.scores(tokenize(question))
        return _ranked(list(enumerate(scores)))

    def rrf_rank(question: str) -> list[int]:
        fused: dict[int, float] = {}
        for ranking in (tfidf_rank(question)[:candidate_n], bm25_rank(question)[:candidate_n]):
            for rank, idx in enumerate(ranking, start=1):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (RRF_K + rank)
        return sorted(fused, key=lambda i: -fused[i])

    retrievers = {
        'tfidf': tfidf_rank,
        'bm25': bm25_rank,
        'hybrid_rrf': rrf_rank,
    }

    rows = []
    for q in data['questions']:
        for name, fn in retrievers.items():
            t0 = time.perf_counter()
            ranking = fn(q['question'])
            cost_ms = round((time.perf_counter() - t0) * 1000, 1)
            pages = [chunks[i]['page'] for i in ranking[:top_k]]
            rows.append({
                'retriever': name,
                'id': q['id'],
                'type': q['type'],
                'question': q['question'],
                'expected_pages': q['source_pages'],
                'hit_pages': pages,
                'cost_ms': cost_ms,
            })

    summary = {}
    for name in retrievers:
        subset = [r for r in rows if r['retriever'] == name]
        answerable = [r for r in subset if r['type'] != 'unanswerable']
        n = len(answerable)
        ranks = []
        for r in answerable:
            want = set(r['expected_pages'])
            rank = next((i + 1 for i, p in enumerate(r['hit_pages']) if p in want), None)
            ranks.append(rank)
        summary[name] = {
            'answerable_count': n,
            'recall@1': round(sum(1 for rk in ranks if rk == 1) / n, 4),
            f'recall@{top_k}': round(sum(1 for rk in ranks if rk) / n, 4),
            'mrr': round(sum(1.0 / rk for rk in ranks if rk) / n, 4),
            'avg_cost_ms': round(sum(r['cost_ms'] for r in subset) / len(subset), 1),
        }

    doc_ids = [d['doc_id'] for d in index.get('documents', [])]
    report = {
        'meta': {
            'created': time.strftime('%Y-%m-%d %H:%M:%S'),
            'top_k': top_k,
            'candidate_n': candidate_n,
            'rrf_k': RRF_K,
            'bm25': 'k1=1.5 b=0.75, tokenize=英文整词+中文单字',
            'doc_id': index.get('doc_id') or (doc_ids[0] if len(doc_ids) == 1 else doc_ids),
            'note': '命中判定为 page 级：Top-k 中任一块的 page 属于 source_pages 即算命中',
            'env': {
                'python': sys.version.split()[0],
                'numpy': np.__version__,
                'sklearn': sklearn.__version__,
            },
        },
        'summary': summary,
        'details': rows,
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    print(f"{'检索器':<12}{'recall@1':<10}{'recall@' + str(top_k):<12}{'MRR':<10}{'平均耗时ms':<12}")
    print('-' * 60)
    for name, s in summary.items():
        print(f"{name:<12}{s['recall@1']:<10}{s[f'recall@{top_k}']:<12}"
              f"{s['mrr']:<10}{s['avg_cost_ms']:<12}")
    print(f'\n报告已保存：{REPORT}')
    print('对照提示：tfidf 行应与 baseline_tfidf.json 一致，否则先排查口径。')


if __name__ == '__main__':
    main()
