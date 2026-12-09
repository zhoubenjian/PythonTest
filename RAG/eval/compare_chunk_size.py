"""切块长度对比实验：同一份 PDF、同一套 50 题，只改 max_chars。

不写 RAG/data/index.pkl，全程内存中完成，避免污染生产索引。

用法：
    python RAG/eval/compare_chunk_size.py

输出：
    RAG/eval/compare_chunk_size.json
    stdout 打印对比表

overlap 固定为 max_chars 的 1/6（500->80，与当前生产参数一致）。
"""
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / 'app'))

from chunk import build_chunks, clean_pages, find_repeated_lines, load_pages  # noqa: E402
from embed import vectorize  # noqa: E402
from parse import PDF_PATH  # noqa: E402
from sklearn.metrics.pairwise import cosine_similarity  # noqa: E402

QUESTIONS = BASE / 'eval' / 'questions.json'
OUT = BASE / 'eval' / 'compare_chunk_size.json'
SIZES = (300, 500, 800)


def evaluate(chunks, matrix, vectorizer, questions, top_k=5):
    answerable = [q for q in questions if q['type'] != 'unanswerable']
    n = len(answerable)
    hit1 = hit5 = 0
    rr = 0.0
    lengths = [len(c['text']) for c in chunks]

    for q in answerable:
        sims = cosine_similarity(vectorizer.transform([q['question']]), matrix)[0]
        order = sims.argsort()[::-1][:top_k]
        pages = [chunks[i]['page'] for i in order]
        want = set(q['source_pages'])
        rank = next((i + 1 for i, p in enumerate(pages) if p in want), None)
        if rank == 1:
            hit1 += 1
        if rank:
            hit5 += 1
            rr += 1.0 / rank

    return {
        'chunk_count': len(chunks),
        'avg_chunk_len': round(sum(lengths) / len(lengths), 1),
        'max_chunk_len': max(lengths),
        'recall@1': round(hit1 / n, 4),
        f'recall@{top_k}': round(hit5 / n, 4),
        'mrr': round(rr / n, 4),
    }


def main() -> None:
    raw = load_pages(PDF_PATH)
    pages = clean_pages(raw, find_repeated_lines(raw))
    questions = json.loads(QUESTIONS.read_text(encoding='utf-8'))['questions']

    results = {}
    for size in SIZES:
        overlap = size // 6
        chunks = build_chunks(pages, max_chars=size, overlap=overlap)
        vectorizer, matrix = vectorize(chunks)
        rows = [c['page'] for c in chunks]
        metrics = evaluate(chunks, matrix, vectorizer, questions)
        metrics['overlap'] = overlap
        metrics['dim'] = matrix.shape[1]
        metrics['page_span'] = f'{min(rows)}-{max(rows)}'
        results[str(size)] = metrics
        print(f"size={size:<4} overlap={overlap:<3} 块数={metrics['chunk_count']:<4} "
              f"均长={metrics['avg_chunk_len']:<6} 最长={metrics['max_chunk_len']:<4} "
              f"R@1={metrics['recall@1']:<7} R@5={metrics['recall@5']:<7} MRR={metrics['mrr']}")

    report = {
        'meta': {
            'note': '只改 max_chars，overlap 固定为 max_chars/6；评测 top_k=5，'
                    '命中判定为 page 级（与 run_eval.py 一致）',
            'sizes': list(SIZES),
        },
        'results': results,
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\n报告已保存：{OUT}')


if __name__ == '__main__':
    main()
