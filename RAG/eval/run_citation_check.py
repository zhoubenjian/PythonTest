"""引用一致性校验（LLM-as-judge）。

为什么需要：规则层（answer.py 的 _should_refuse）只保证「引用编号合法」，
不保证「引用的块真的支撑答案」——模型可能给出合法编号，但内容不支持结论。
本脚本用裁判模型对已作答题目逐题判定，量化引用支撑率。

判定标准（三档）：
    supported   引用块直接支撑答案的关键结论（可同义改写，不可超出资料）
    partial     部分结论有支撑、部分没有
    unsupported 关键结论在引用块中找不到依据
只在 supported 时才计入「支撑」，partial 单独报出，避免宽松放水。

数据来源：RAG/eval/baseline_answer_hybrid_top5.json（复用其中的答案，
不再重新生成），引用证据从 Top-5 检索结果里按引用页码回取。
复现：python RAG/eval/run_citation_check.py
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
APP_DIR = EVAL_DIR.parent / 'app'
sys.path.insert(0, str(APP_DIR))

from answer import call_llm  # noqa: E402
from index import search  # noqa: E402

JUDGE_SYSTEM = (
    '你是严格的评审员，判断「答案」是否被「引用的资料」直接支撑。\n'
    '规则：\n'
    '1. 逐句看答案中的事实结论，是否能在引用资料中找到对应内容；\n'
    '2. 同义改写、合并表述可以接受，但不能超出资料内容做推断；\n'
    '3. 只要有一个关键结论在资料中找不到依据，判 unsupported；\n'
    '4. 部分结论有依据、部分没有，判 partial；\n'
    '5. 答案中类似 [1] 的编号可忽略。\n'
    '只输出一个 JSON：{"verdict":"supported|partial|unsupported","reason":"不超过40字"}'
)

VERDICTS = ('unsupported', 'partial', 'supported')


def judge(question: str, answer: str, evidence: list[dict]) -> tuple[str, str]:
    """调裁判模型给出 verdict + reason。"""
    ev_lines = []
    for e in evidence:
        ev_lines.append(f'（第 {e["page"]} 页）{e["text"]}')
    user = (
        f'【问题】{question}\n\n'
        f'【答案】{answer}\n\n'
        f'【引用的资料】\n' + '\n---\n'.join(ev_lines)
    )
    messages = [
        {'role': 'system', 'content': JUDGE_SYSTEM},
        {'role': 'user', 'content': user},
    ]
    # 网络抖动/读超时重试（call_llm 只重试 Timeout，连接中断不会重试）
    raw = None
    for i in range(3):
        try:
            raw = call_llm(messages).strip()
            break
        except Exception as e:  # noqa: BLE001
            if i == 2:
                return 'invalid', f'judge 调用失败: {type(e).__name__}'
            time.sleep(2 * (i + 1))
    if raw is None:
        return 'invalid', 'judge 调用失败'
    # 容错解析：先尝试 JSON，再退化为关键词匹配（unsupported 必须在 supported 前判断）
    try:
        m = re.search(r'\{.*\}', raw, re.S)
        obj = json.loads(m.group(0)) if m else {}
        verdict = str(obj.get('verdict', '')).lower().strip()
        reason = str(obj.get('reason', '')).strip()
        if verdict in VERDICTS:
            return verdict, reason
    except Exception:
        pass
    low = raw.lower()
    for v in VERDICTS:
        if v in low:
            return v, raw[:80]
    return 'invalid', raw[:120]


def main() -> int:
    baseline = json.loads(
        (EVAL_DIR / 'baseline_answer_hybrid_top5.json').read_text(encoding='utf-8'))
    details = baseline['details']
    out_path = EVAL_DIR / 'citation_check.json'

    # 支持断点续跑：已判过的题直接复用（避免长时间跑批被网络中断白跑）
    results = []
    if out_path.exists():
        try:
            old = json.loads(out_path.read_text(encoding='utf-8'))
            results = [r for r in old.get('details', []) if r.get('verdict') in VERDICTS]
        except Exception:
            results = []
    done_ids = {r['id'] for r in results}

    skipped = []
    for d in details:
        # 只对「可答且未拒答」的题做一致性判定；拒答题本来就不该给结论
        if d['type'] == 'unanswerable' or d['refused']:
            skipped.append({'id': d['id'], 'reason': '不可答' if d['type'] == 'unanswerable' else '已拒答'})
            continue
        if d['id'] in done_ids:
            continue
        cited_pages = set(d.get('citations') or [])
        # 引用证据按页码从 Top-5 检索块里回取（可能同页多块，全带进去）
        hits = search(d['question'], top_k=5)
        evidence = [
            {'page': h.page, 'text': h.text}
            for h in hits if h.page in cited_pages
        ]
        verdict, reason = judge(d['question'], d['answer'], evidence)
        results.append({
            'id': d['id'],
            'question': d['question'],
            'answer': d['answer'],
            'citations': sorted(cited_pages),
            'verdict': verdict,
            'reason': reason,
        })
        print(f"{d['id']} {verdict:<11} {d['question'][:26]}  | {reason[:38]}", flush=True)
        # 每判完一题就落盘一次，网络中断后可续跑
        out_path.write_text(json.dumps(
            {'meta': {'created': time.strftime('%Y-%m-%dT%H:%M:%S')},
             'details': results}, ensure_ascii=False, indent=2), encoding='utf-8')
        time.sleep(0.2)

    n = len(results)
    cnt = {v: sum(1 for r in results if r['verdict'] == v) for v in VERDICTS}
    cnt['invalid'] = sum(1 for r in results if r['verdict'] == 'invalid')
    summary = {
        'judged': n,
        'supported': cnt['supported'],
        'partial': cnt['partial'],
        'unsupported': cnt['unsupported'],
        'invalid': cnt['invalid'],
        'support_rate': round(cnt['supported'] / n, 4) if n else None,
        'supported_plus_partial_rate': round((cnt['supported'] + cnt['partial']) / n, 4) if n else None,
    }
    out = {
        'meta': {
            'created': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'source': 'baseline_answer_hybrid_top5.json',
            'method': 'LLM-as-judge（DeepSeek），逐题判断引用块是否支撑答案',
            'note': 'supported 才算通过；partial 单独列出，避免宽松放水。',
        },
        'summary': summary,
        'skipped': skipped,
        'details': results,
    }
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\n=== summary ===')
    print(json.dumps(summary, ensure_ascii=False))
    print('saved ->', out_path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
