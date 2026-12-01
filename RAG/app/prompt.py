"""上下文组装：把检索命中的块拼成 LLM 可用的 prompt。

为什么单独成文件：
- 引用是否可信，取决于「编号」和「原文」的对应关系，这一层必须能单独验证
- W10 调 Top-k、W11 算 token 成本，都要改这里，因此要和检索逻辑解耦

约定：
- 编号从 1 开始，和模型引用习惯一致
- 每段上下文都带页码，方便答案里写「见第 X 页」
- 超预算时**整块丢弃后续块**，不截半句——半句会破坏语义完整性

验收：python RAG/app/prompt.py
"""
from __future__ import annotations

MAX_CONTEXT_CHARS = 3000


def format_context(hits: list, max_chars: int = MAX_CONTEXT_CHARS) -> tuple[str, list]:
    """把 hits 拼成带编号的上下文文本。

    期望格式（每块一段）：

        [1]（第 12 页）
        重写 equals 时，必须重写 hashCode...

        [2]（第 12 页）
        ...

    返回：
        context： 拼好的文本
        used_hits：实际进入上下文的 hits，顺序与编号一致
                   （答案里的 [2] 可以用 used_hits[1] 反查页码和原文）

    TODO 1：给每个块生成编号行，编号从 1 开始，格式严格为 `[n]（第 X 页）`
    TODO 2：累计字符数超过 max_chars 时停止追加，但**至少保留第一块**
    TODO 3：返回 (context, used_hits)
    """
    # 存每段完整块文本
    context_parts = []
    # 存实际用了哪些 hit
    used_hits = []

    total = 0
    for n, hit in enumerate(hits, start=1):
        # 1. 拼单个文本（编号 + 换行 + 正文）
        block = f'[{n}]（第 {hit.page} 页）\n{hit.text}'
        sep = 2 if context_parts else 0

        # 2. 预算检查（从第二块开始）
        if used_hits and total + sep + len(block) > max_chars:
            break

        # 3. 没超，加入
        context_parts.append(block)
        used_hits.append(hit)
        total += sep + len(block)

    # 4. 块与块之间用空行隔开
    context = '\n\n'.join(context_parts)
    return context, used_hits


def build_messages(question: str, context: str) -> list[dict]:
    """组装 OpenAI 兼容格式的 messages。

    返回形如：
        [
            {'role': 'system', 'content': ...},
            {'role': 'user', 'content': ...},
        ]

    TODO 4：system 消息必须同时约束三件事
            - 只依据给定资料回答，不要用模型自身知识补充
            - 每个结论后标注引用编号，如 [1]
            - 资料中找不到时，明确回答「资料中未找到」，不要猜测
    TODO 5：user 消息里同时给出资料和问题，并说明资料是编号列表
    """
    system_content = '你是一个问答助手，只能依据给定资料回答，不能用模型自身知识补充。'\
                     '每个结论后标注引用编号如 [1]。'\
                     '资料中找不到时回答「资料中未找到」，不要猜测。'

    user_content = f'以下是编号资料列表：\n\n{context}\n\n问题：{question}'

    return [
        {'role': 'system', 'content': system_content},
        {'role': 'user', 'content': user_content},
    ]


def build_prompt(question: str, hits: list,
                 max_chars: int = MAX_CONTEXT_CHARS) -> dict:
    """编排入口：hits -> context -> messages。

    返回：
        {'messages': [...], 'used_hits': [...], 'context': str, 'refuse': bool}

    没有任何块进入上下文时返回 refuse=True，上层据此直接拒答，
    连模型都不调用，省一次请求和 token。
    """
    context, used_hits = format_context(hits, max_chars=max_chars)
    if not used_hits:
        return {'messages': [], 'used_hits': [], 'context': '', 'refuse': True}
    messages = build_messages(question, context)
    return {'messages': messages, 'used_hits': used_hits,
            'context': context, 'refuse': False}


if __name__ == '__main__':
    import re

    from index import search

    q = '重写 equals 必须重写什么方法'
    hits = search(q, top_k=3)
    assert hits, '检索无结果，先运行 build_index.py'

    out = build_prompt(q, hits, max_chars=3000)
    ctx = out['context']
    used = out['used_hits']

    # 1. 编号连续，且数量与 used_hits 一致
    nums = [int(n) for n in re.findall(r'^\[(\d+)\]', ctx, re.M)]
    assert nums == list(range(1, len(used) + 1)), f'编号不连续：{nums}'

    # 2. 每段带页码，且页码与 used_hits 一一对应
    pages = [int(p) for p in re.findall(r'第 (\d+) 页', ctx)]
    assert pages == [h.page for h in used], f'页码不匹配：{pages}'

    # 3. 预算收紧时必须丢弃后面的块
    tight = build_prompt(q, hits, max_chars=120)
    assert len(tight['used_hits']) < len(used), '截断未生效'

    # 4. system 必须包含三条关键约束
    sys_msg = out['messages'][0]['content']
    for kw in ('资料', '引用', '未找到'):
        assert kw in sys_msg, f'system 缺少约束关键词：{kw}'

    print(f"验收 PASS：{len(used)} 块，context {len(ctx)} 字，"
          f"截断后 {len(tight['used_hits'])} 块")