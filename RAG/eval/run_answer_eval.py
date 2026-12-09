"""答案层端到端评测：拒答率、误拒率、引用是否指向正确页码。

与 run_eval.py 的分工：
- run_eval.py       只评检索层，不调模型，快且零成本
- 本脚本           评完整链路（检索 + 生成 + 引用 + 拒答），会真实调用 API

用法（cwd 任意）：
    python RAG/eval/run_answer_eval.py

输出：RAG/eval/baseline_answer.json
成本：50 题 × 1 次 chat 调用，约 3 万 token，人民币几分钱。
"""
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / 'app'))

from answer import answer_question  # noqa: E402

QUESTIONS = BASE / 'eval' / 'questions.json'
OUT = BASE / 'eval' / 'baseline_answer.json'


def main(top_k: int = 3, out_path: Path | None = None) -> dict:
    data = json.loads(QUESTIONS.read_text(encoding='utf-8'))
    questions = data['questions']

    details = []
    for q in questions:
        r = answer_question(q['question'], top_k=top_k)
        pages = [c['page'] for c in r['citations']]

        cited_gold = None
        if q['type'] != 'unanswerable':
            cited_gold = bool(set(pages) & set(q['source_pages']))

        details.append({
            'id': q['id'],
            'type': q['type'],
            'question': q['question'],
            'expected_pages': q['source_pages'],
            'answer': r['answer'],
            'citations': pages,
            'refused': r['refused'],
            'invalid': r['invalid'],
            'top1_score': round(r['top1_score'], 4),
            'latency_ms': r['latency_ms'],
            'cited_gold': cited_gold,
        })

        print(f"{q['id']:4} {q['type'][:5]:5} refused={str(r['refused']):5} "
              f"cites={len(pages)} top1={r['top1_score']:.4f} "
              f"latency={r['latency_ms']}ms")

    ans = [d for d in details if d['type'] != 'unanswerable']
    un = [d for d in details if d['type'] == 'unanswerable']
    refused_un = sum(1 for d in un if d['refused'])
    answered_ans = sum(1 for d in ans if not d['refused'])
    cited_ans = sum(1 for d in ans if d['cited_gold'])

    summary = {
        'top_k': top_k,
        'answerable_count': len(ans),
        'unanswerable_count': len(un),
        'refusal_rate': round(refused_un / len(un), 4),
        'false_refusal_rate': round(1 - answered_ans / len(ans), 4),
        'citation_gold_rate': round(cited_ans / len(ans), 4),
        'avg_latency_ms': round(sum(d['latency_ms'] for d in details) / len(details), 1),
        'max_latency_ms': max(d['latency_ms'] for d in details),
    }

    report = {
        'meta': {
            'created': datetime.now().isoformat(timespec='seconds'),
            'env': {
                'python': platform.python_version(),
                'answers_source': 'answer.py (TF-IDF top_k 检索 + DeepSeek 生成)',
            },
            'note': 'refusal_rate 越高越好，false_refusal_rate 越低越好；'
                    'citation_gold_rate 表示答案引用里至少有一条指向 gold 页码的占比。',
        },
        'summary': summary,
        'details': details,
    }
    OUT = out_path or (BASE / 'eval' / (
        'baseline_answer.json' if top_k == 3 else f'baseline_answer_top{top_k}.json'))
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    print('-' * 70)
    for k, v in summary.items():
        print(f'{k}: {v}')
    print(f'\n报告已保存：{OUT}')
    return summary


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='答案层端到端评测')
    parser.add_argument('--top-k', type=int, default=3, help='检索返回的块数，默认 3')
    parser.add_argument('--out', type=str, default=None, help='报告输出路径，默认按 top-k 命名')
    args = parser.parse_args()
    main(top_k=args.top_k, out_path=Path(args.out) if args.out else None)
