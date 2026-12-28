"""对照实验：BGE dense / dense+BM25 RRF，对比已有稀疏检索。

口径与 run_hybrid_eval.py 完全一致（同一份 questions.json、同一套 chunks、
page 级命中判定、top_k=5），因此可以直接并表。

用法（仓库根目录）：
    python RAG/eval/run_dense_eval.py
    python RAG/eval/run_dense_eval.py --no-instruction   # 查询不加检索指令

依赖：transformers + torch（仅本实验需要，生产链路仍只用 TF-IDF/BM25）。
模型：local_models/bge-small-zh-v1.5（本地目录，不联网下载）。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

BASE = Path(__file__).resolve().parent
APP = BASE.parent / 'app'
sys.path.insert(0, str(APP))

from bm25 import BM25, tokenize  # noqa: E402
from embed import load_index  # noqa: E402

MODEL_DIR = BASE.parents[1] / 'local_models' / 'bge-small-zh-v1.5'
INSTRUCTION = '为这个句子生成表示以用于检索相关文章：'
TOP_K = 5
CANDIDATE_N = 20
RRF_K = 60


def encode(texts: list[str], tok, model, batch_size: int = 16,
           max_length: int = 512) -> np.ndarray:
    """BGE 的 pooling 是 CLS + 归一化（见 1_Pooling/config.json）。"""
    out = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        inp = tok(batch, padding=True, truncation=True,
                  max_length=max_length, return_tensors='pt')
        with torch.no_grad():
            hidden = model(**inp).last_hidden_state[:, 0]
        out.append(torch.nn.functional.normalize(hidden, dim=-1).numpy())
    return np.vstack(out)


def summarize(rows: list[dict], name: str) -> dict:
    subset = [r for r in rows if r['retriever'] == name]
    answerable = [r for r in subset if r['type'] != 'unanswerable']
    n = len(answerable)
    ranks = []
    for r in answerable:
        want = set(r['expected_pages'])
        ranks.append(next((i + 1 for i, p in enumerate(r['hit_pages']) if p in want), None))
    return {
        'answerable_count': n,
        'recall@1': round(sum(1 for rk in ranks if rk == 1) / n, 4),
        f'recall@{TOP_K}': round(sum(1 for rk in ranks if rk) / n, 4),
        'mrr': round(sum(1.0 / rk for rk in ranks if rk) / n, 4),
        'avg_cost_ms': round(sum(r['cost_ms'] for r in subset) / len(subset), 1),
    }


def main(use_instruction: bool = True, out_path: Path | None = None) -> None:
    data = json.loads((BASE / 'questions.json').read_text(encoding='utf-8'))
    questions = data['questions']
    chunks = load_index()['chunks']

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModel.from_pretrained(MODEL_DIR)
    model.eval()

    t0 = time.perf_counter()
    doc_embs = encode([c['text'] for c in chunks], tokenizer, model)
    index_cost_ms = round((time.perf_counter() - t0) * 1000, 1)
    print(f'建 dense 索引：{len(chunks)} 块，耗时 {index_cost_ms}ms')

    bm25 = BM25([tokenize(c['text']) for c in chunks])

    rows = []
    for q in questions:
        qtext = q['question']
        doc_query = (INSTRUCTION + qtext) if use_instruction else qtext

        t0 = time.perf_counter()
        q_emb = encode([doc_query], tokenizer, model)[0]
        scores = doc_embs @ q_emb
        dense_rank = list(np.argsort(-scores))
        dense_ms = round((time.perf_counter() - t0) * 1000, 1)
        rows.append({
            'retriever': 'dense_bge',
            'id': q['id'], 'type': q['type'], 'question': qtext,
            'expected_pages': q['source_pages'],
            'hit_pages': [chunks[i]['page'] for i in dense_rank[:TOP_K]],
            'cost_ms': dense_ms,
        })

        t1 = time.perf_counter()
        bm25_scores = np.asarray(bm25.scores(tokenize(qtext)), dtype=float)
        bm25_rank = [int(i) for i in np.argsort(-bm25_scores) if bm25_scores[i] > 0]
        bm25_ms = round((time.perf_counter() - t1) * 1000, 1)

        fused: dict[int, float] = {}
        for ranking in (dense_rank[:CANDIDATE_N], bm25_rank[:CANDIDATE_N]):
            for rank, idx in enumerate(ranking, start=1):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (RRF_K + rank)
        order = sorted(fused, key=lambda i: -fused[i])
        rows.append({
            'retriever': 'dense_bm25_rrf',
            'id': q['id'], 'type': q['type'], 'question': qtext,
            'expected_pages': q['source_pages'],
            'hit_pages': [chunks[i]['page'] for i in order[:TOP_K]],
            'cost_ms': round(dense_ms + bm25_ms, 1),
        })

    names = ['dense_bge', 'dense_bm25_rrf']
    summary = {name: summarize(rows, name) for name in names}

    report = {
        'meta': {
            'created': time.strftime('%Y-%m-%d %H:%M:%S'),
            'model': str(MODEL_DIR.relative_to(BASE.parents[1])),
            'pooling': 'CLS + L2 norm',
            'query_instruction': INSTRUCTION if use_instruction else None,
            'top_k': TOP_K, 'candidate_n': CANDIDATE_N, 'rrf_k': RRF_K,
            'chunk_count': len(chunks),
            'dense_index_cost_ms': index_cost_ms,
            'note': 'page 级命中判定，与 compare_hybrid.json 同口径；'
                    'cost_ms 为单题检索耗时（不含建索引）',
        },
        'summary': summary,
        'details': rows,
    }
    out = out_path or (BASE / 'compare_dense.json')
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    print(f"\n{'检索器':<16}{'recall@1':<10}{'recall@5':<10}{'MRR':<10}{'平均耗时ms':<10}")
    print('-' * 60)
    for name in names:
        s = summary[name]
        print(f"{name:<16}{s['recall@1']:<10}{s['recall@5']:<10}"
              f"{s['mrr']:<10}{s['avg_cost_ms']:<10}")
    print(f'\n报告已保存：{out}')


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='BGE dense / dense+BM25 对照实验')
    parser.add_argument('--no-instruction', action='store_true',
                        help='查询不加检索指令（对比用）')
    parser.add_argument('--out', type=str, default=None)
    args = parser.parse_args()
    main(use_instruction=not args.no_instruction,
         out_path=Path(args.out) if args.out else None)
