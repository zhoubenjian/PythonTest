"""调用 LLM 生成带引用的答案。

本文件只负责三件事：
1. 调用：发请求、区分可重试与不可重试的失败
2. 解析：把答案里的 [n] 映射回真实来源（页码 + 块 ID）
3. 容错：模型偶尔会引用不存在的编号，不能因此崩掉

检索和 prompt 组装不在这里。验收：python RAG/app/answer.py
（会真实调用 1～2 次 API，费用可忽略）
"""
from __future__ import annotations

import re
import time

import requests

from config import API_BASE, API_KEY, MODEL, TIMEOUT
from index import search
from prompt import build_prompt

CHAT_URL = f'{API_BASE}/chat/completions'

# 不再用检索分数做硬拒答。
#
# 检索已改为 TF-IDF + BM25 的 RRF 融合，Hit.score 是 1/(60+名次) 量级的
# 排名分，与旧的余弦相似度不可比。且旧阈值本就不灵：50 题实测可答题
# Top-1 最低 0.058、无答案题最低 0.097，原阈值 0.05 从未真正拦住任何一题。
# 真正的拒答交给引用校验（见 _should_refuse）；检索无候选时才直接拒答。


def _should_refuse(answer: str, citations: list[dict]) -> bool:
    """判定答案是否应视为「无依据」，两种情况都算：

    1. 没有任何可追溯的引用 —— 指不回任何块的回答不可信。
    2. 答案开头就声明「资料中未找到」—— 模型常会一边说找不到、一边引用
       若干块来解释「这些资料讲的是别的内容」，此时 citations 非空，
       但实际没有任何依据，必须判拒答（实测 q44/q49 就是这个形态）。

    为什么不用检索分数：50 题实测可答题最低 0.058、无答案题最高 0.1491，
    区间完全交织；检索改融合排序后分数纲量更不可比，故一律以引用校验为准。
    为什么不看答案中间的「未找到」：模型会先说明「直接规定较少」再给出
    部分有效回答（q19），中间匹配会误伤。
    """
    if not citations:
        return True
    return answer.lstrip().startswith(('资料中未找到', '资料中没有找到'))


def call_llm(messages: list[dict], retries: int = 2) -> str:
    """
    调用 chat/completions，返回回答正文。
    """
    # 1. 拼 headers：Bearer 鉴权 + JSON 类型
    headers = {
        'Authorization': f'Bearer {API_KEY}',
        'Content-Type': 'application/json',
    }

    # 2. 拼 payload：model / messages / stream=False
    payload = {
        'model': MODEL,
        'messages': messages,
        'stream': False,
    }

    # 3. POST 请求，CHAT_URL 是文件顶部定义好的常量
    last_err = None
    for i in range(retries + 1):
        try:
            resp = requests.post(
                url=CHAT_URL,
                headers=headers,
                json=payload,
                timeout=TIMEOUT,
            )
        except requests.Timeout as e:
            last_err = e
            if i < retries:
                time.sleep(0.5 * 2 ** i)
                continue
            raise

        if resp.status_code in (401, 403):
            raise requests.HTTPError(
                f'HTTP {resp.status_code}：鉴权失败，不重试。响应：{resp.text[:300]}',
                response=resp,
            )

        if resp.status_code == 429 or resp.status_code >= 500:
            last_err = requests.HTTPError(
                f'HTTP {resp.status_code}：可重试错误',
                response=resp,
            )
            if i < retries:
                time.sleep(0.5 * 2 ** i)
                continue
            raise last_err

        if not resp.ok:
            raise requests.HTTPError(
                f'HTTP {resp.status_code}: {resp.text[:500]}',
                response=resp,
            )

        choices = resp.json().get('choices') or []
        if not choices:
            raise RuntimeError(f'空响应: {resp.text[:300]}')
        return choices[0].get('message', {}).get('content', '')

    raise last_err


def extract_citations(answer: str, used_hits: list) -> tuple[list[dict], list[int]]:
    """从答案里解析 [n] 引用，映射回真实来源。

    返回：
        citations：[{'index': 2, 'page': 12, 'id': '...', 'text': '...'}, ...]
                   index 是编号，page/id/text 来自 used_hits[index-1]
        invalid：  越界编号列表，例如只有 3 块却引用了 [5]
                   （不抛异常——模型输出不可控，这里必须容错）
    """
    citations = []
    invalid = []

    # 正则提取所有的 [n]
    nums = [int(n) for n in re.findall(r'\[(\d+)\]', answer)]

    # 保留首次出现顺序，去重
    seen = []
    for n in nums:
        if n not in seen:
            seen.append(n)

    # 检查越界
    for n in seen:
        if n < 1 or n > len(used_hits):
            invalid.append(n)
            continue
        hit = used_hits[n - 1]
        citations.append({
            'index': n,
            'page': hit.page,
            'id': hit.id,
            'doc_id': getattr(hit, 'doc_id', ''),
            'doc_name': getattr(hit, 'doc_name', ''),
            'text': hit.text[:80],
        })

    return citations, invalid


def answer_question(question: str, top_k: int = 5) -> dict:
    """完整链路：检索 -> 组装 -> 生成 -> 解析引用。

    top_k 默认 5 的依据（RAG/eval/baseline_answer*.json，50 题）：
        k=3  误拒率 12.8%，引用命中 89.7%，平均延迟 1127ms
        k=5  误拒率 10.3%，引用命中 92.3%，平均延迟  870ms
        k=10 误拒率  5.1%，引用命中 94.9%，平均延迟  982ms
    k=3 -> 5 收益明显且成本几乎不变；k=10 再降 2 道误拒，但上下文翻倍。
    典型失败模式：答案块被同页其他块挤到第 4 名，k=3 时被截掉，
    模型只能拒答（实测 q42）。

    返回：
        {'answer': str, 'citations': [...], 'invalid': [...],
         'refused': bool, 'latency_ms': int}
    """
    hits = search(question, top_k=top_k)
    # top1 现在是 RRF 融合分，仅用于日志观察，不参与拒答判定
    top1 = hits[0].score if hits else 0.0

    # 没有任何候选块才直接拒答；有候选就交给模型 + 引用校验
    if not hits:
        return {'answer': '资料中未找到相关内容。', 'citations': [], 'invalid': [],
                'refused': True, 'latency_ms': 0, 'top1_score': top1}

    prompt = build_prompt(question, hits)
    if prompt['refuse']:
        return {'answer': '资料中未找到相关内容。', 'citations': [], 'invalid': [],
                'refused': True, 'latency_ms': 0, 'top1_score': top1}

    started = time.perf_counter()
    answer = call_llm(prompt['messages'])
    latency_ms = int((time.perf_counter() - started) * 1000)

    citations, invalid = extract_citations(answer, prompt['used_hits'])
    refused = _should_refuse(answer, citations)
    if refused:
        # 拒答就不该再挂引用：否则接口会返回「已拒答 + N 条引用」的自相矛盾结果
        # （模型说「资料中未找到」却又引了若干块来解释这些块讲的是别的内容）
        citations = []
    return {'answer': answer, 'citations': citations, 'invalid': invalid,
            'refused': refused,
            'latency_ms': latency_ms, 'top1_score': top1}


if __name__ == '__main__':
    # 验收：一条可答题 + 一条无答案题
    ok = 0

    print('=== 可答题 ===')
    r1 = answer_question('重写 equals 必须重写什么方法')
    print(f"answer: {r1['answer'][:120]}")
    print(f"citations: {[(c['index'], c['page']) for c in r1['citations']]}")
    print(f"invalid: {r1['invalid']}  latency: {r1['latency_ms']}ms")
    assert r1['answer'].strip(), '答案为空'
    assert r1['citations'], '没有解析到任何引用'
    assert not r1['invalid'], f"出现越界引用：{r1['invalid']}"
    ok += 1

    print('\n=== 无答案题 ===')
    r2 = answer_question('Redis 的持久化有哪几种方式')
    print(f"answer: {r2['answer'][:120]}")
    print(f"refused: {r2['refused']}  invalid: {r2['invalid']}")
    assert r2['refused'] or '未找到' in r2['answer'], '无答案题没有拒答'
    ok += 1

    print('\n=== 无答案题（引用校验拒答）===')
    r3 = answer_question('Kafka 消费积压应该怎么处理')
    print(f"answer: {r3['answer']}  refused: {r3['refused']}  "
          f"top1: {r3['top1_score']:.4f}  latency: {r3['latency_ms']}ms")
    assert r3['refused'], '无答案题未触发拒答'
    ok += 1

    print('\n=== 拒答不变式 ===')
    for r in (r2, r3):
        assert not (r['refused'] and r['citations']), '拒答却带引用'
    print('PASS：refused => citations 为空')

    print(f'\n验收 PASS {ok}/3')