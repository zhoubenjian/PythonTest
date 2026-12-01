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


def call_llm(messages: list[dict], retries: int = 2) -> str:
    """调用 chat/completions，返回回答正文。

    TODO 1：构造 headers（Bearer 鉴权 + JSON 类型）
    TODO 2：构造 payload（model / messages / stream=False），POST 到 CHAT_URL，
            必须带 timeout=TIMEOUT，否则请求可能永久挂住
    TODO 3：按状态码分流
            - 429 限流、5xx 服务端错误：可重试，退避（如 1s、2s）后重试，
              最多 retries 次；用尽仍失败则抛出
            - 401 鉴权失败、400 参数错误：不可重试，直接抛错并把响应体带上
    TODO 4：从 response['choices'][0]['message']['content'] 取正文并返回
    """
    raise NotImplementedError('call_llm 未实现')


def extract_citations(answer: str, used_hits: list) -> tuple[list[dict], list[int]]:
    """从答案里解析 [n] 引用，映射回真实来源。

    返回：
        citations：[{'index': 2, 'page': 12, 'id': '...', 'text': '...'}, ...]
                   index 是编号，page/id/text 来自 used_hits[index-1]
        invalid：  越界编号列表，例如只有 3 块却引用了 [5]

    TODO 5：用正则找出答案里所有 [n]，按首次出现顺序去重
    TODO 6：编号不在 1..len(used_hits) 范围内的放进 invalid，
            不要抛异常——模型输出不可控，这里必须容错
    """
    raise NotImplementedError('extract_citations 未实现')


def answer_question(question: str, top_k: int = 3) -> dict:
    """完整链路：检索 -> 组装 -> 生成 -> 解析引用。

    返回：
        {'answer': str, 'citations': [...], 'invalid': [...],
         'refused': bool, 'latency_ms': int}
    """
    hits = search(question, top_k=top_k)
    prompt = build_prompt(question, hits)
    if prompt['refuse']:
        return {'answer': '资料中未找到相关内容。', 'citations': [], 'invalid': [],
                'refused': True, 'latency_ms': 0}

    started = time.perf_counter()
    answer = call_llm(prompt['messages'])
    latency_ms = int((time.perf_counter() - started) * 1000)

    citations, invalid = extract_citations(answer, prompt['used_hits'])
    return {'answer': answer, 'citations': citations, 'invalid': invalid,
            'refused': False, 'latency_ms': latency_ms}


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

    print(f'\n验收 PASS {ok}/2')
