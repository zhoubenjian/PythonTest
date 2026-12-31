"""W06-2：切块、元数据与稳定 ID

三个概念先说清楚，写代码时就知道每一步为什么存在：

  切块   ：一页 1000～1500 字，直接整页塞进模型既超上下文又稀释相似度，
           所以要切成小段。切点必须落在语义边界（段落 > 句子），
           切在句子中间是最典型的错误。
  元数据 ：块必须知道自己从哪来（doc_id + page），否则回答无法给出处。
  稳定 ID：同一份文档重新导入，块 ID 必须不变。否则重复导入就变成重复索引。

产出结构：
    {'id': 'a1b2c3d4e5f6', 'doc_id': 'ali_java_manual',
     'page': 3, 'order': 2, 'text': '...'}

验收（__main__ 里已写好，别改）：
  - 所有块 id 唯一
  - 每块 text 非空，且除超长段外不超过 MAX_CHARS
  - 同一输入连续两次构建，id 序列完全一致
  - 页码都在有效范围内
"""
import hashlib
import re
from page import Page
from typing import TypedDict

from parse import PDF_PATH, assert_text_layer, clean_pages, find_repeated_lines, load_pages

DOC_ID = 'ali_java_manual'
MAX_CHARS = 500
OVERLAP = 80


class Chunk(TypedDict):
    id: str
    doc_id: str
    doc_name: str
    page: int
    order: int
    text: str


def _split_by_punct(
        para: str,
        max_chars: int
) -> list[str]:
    """把一个超长段落按句号/分号/问号/感叹号切成不超过 max_chars 的句子。"""
    sentences = re.split(r'(?<=[。！？；;])\s*', para)
    sentences = [s.strip() for s in sentences if s.strip()]
    result = []
    buf = ''
    for s in sentences:
        if len(s) > max_chars:
            if buf:
                result.append(buf.strip())
                buf = ''
            for i in range(0, len(s), max_chars):
                result.append(s[i:i + max_chars].strip())
        elif len(buf) + len(s) <= max_chars:
            buf = (buf + s).strip()
        else:
            if buf:
                result.append(buf.strip())
            if len(s) <= max_chars:
                buf = s
            else:
                buf = s[:max_chars].strip()
                result.append(buf)
                buf = s[max_chars:].strip()
    if buf:
        result.append(buf.strip())
    return result


RULE_RE = re.compile(r'\d+\s*[\.、]\s*【(?:强制|推荐|参考)】')
CODE_MARKERS = ('//', '{', '}')


def _is_code_heavy(block: str) -> bool:
    """用代码特征符号的密度判断这个块是否被示例代码主导。"""
    return sum(block.count(m) for m in CODE_MARKERS) >= 3


def _split_code_heavy(block: str) -> list[str]:
    """代码占比高的块，在最后一条规约处二次切开。

    动机来自 badcase q24（「单行代码的字符数上限」）：规则句
    「7.【强制】单行字符数限制不超过120个」位于块尾，前面 78% 是注释与
    代码示例，整块向量被代码 token 摊薄，TF-IDF/BM25/RRF 三路都召不回。
    这里只在病症出现的块上动刀，不改变其余块的切法。
    """
    if len(block) < 200 or not _is_code_heavy(block):
        return [block]
    mid = len(block) // 2
    cut = None
    for m in RULE_RE.finditer(block):
        if m.start() >= mid:
            cut = m.start()
    if cut is None:
        return [block]
    head, tail = block[:cut].strip(), block[cut:].strip()
    if len(head) < 80 or len(tail) < 60:
        return [block]
    return [head, tail]


def split_text(
        text: str,
        max_chars: int = MAX_CHARS,
        overlap: int = OVERLAP,
) -> list[str]:
    """把一页文本切成若干段。

    实测事实（必看，照原提示「按空行切」写只会得到整页一块）：
      这份 PDF 没有空行分段——整份文档 \\n\\n 出现 0 次；
      1235 行平均 34.7 字、最长 95 字，仅 42% 的行以标点结尾。
      每个 \\n 只是排版换行，不是段落边界。

    因此切分按这个顺序来：
      1. 页内换行先拼成文本流：中文排版换行直接去掉 \\n；
         若 \\n 两侧都是 ASCII 字母或数字，补一个空格（防英文单词粘连）
      2. 按 。！？； 切句
      3. 贪心合并句子，累积长度不超过 max_chars
      4. 单句本身超长时才硬切
    max_chars 只约束正文长度；overlap 是额外附加到下一块开头的重复前缀，
    所以最终块长上限是 max_chars + overlap，不视为越界。
    overlap 起点优先对齐句子边界，避免从词语中间开始。
    """
    if not text.strip():
        return []

    # 页内换行归一化：英文/数字之间的换行补空格，其余视为排版换行直接去掉
    text = re.sub(r'(?<=[A-Za-z0-9])\n(?=[A-Za-z0-9])', ' ', text)
    text = re.sub(r'\n+', '', text)

    if len(text) > max_chars:
        expanded = _split_by_punct(text, max_chars)
    else:
        expanded = [text.strip()]

    blocks = []
    buf = ''
    for seg in expanded:
        if len(buf) + len(seg) <= max_chars:
            buf = (buf + seg).strip() if buf else seg
        else:
            if buf:
                blocks.append(buf)
            buf = seg
            if len(buf) > max_chars:
                blocks.append(buf[:max_chars].strip())
                buf = buf[max_chars:].strip()
    if buf:
        blocks.append(buf)

    if not blocks:
        return []

    # 对代码主导的块做二次切分，让被夹在块尾的规约正文另起一块
    split_blocks = []
    for blk in blocks:
        split_blocks.extend(_split_code_heavy(blk))
    flags = [_is_code_heavy(b) for b in split_blocks]

    overlapped = [split_blocks[0]]
    for i in range(1, len(split_blocks)):
        if flags[i] or flags[i - 1]:
            # 代码块与正文块之间不加 overlap：否则等于把代码重新塞回规则句前面
            overlapped.append(split_blocks[i])
            continue
        prev = split_blocks[i - 1]
        if len(prev) > overlap:
            tail = prev[-overlap:]
            m = re.search(r'[。！？；]', tail)
            # 只在句子边界后仍有足够内容时才对齐，否则退回硬切
            if m and len(tail) - m.end() >= overlap // 2:
                prev_tail = tail[m.end():]
            else:
                prev_tail = tail
        else:
            # 上一块本身比 overlap 还短时，不再整块复制：否则同一段文本会在
            # 相邻两个块里各出现一次，白占一个索引位（q24 二次切分后曾触发）
            prev_tail = ''
        overlapped.append((prev_tail + split_blocks[i]).strip())

    return overlapped


def make_chunk_id(
        doc_id: str,
        page: int,
        order: int,
) -> str:
    """生成稳定 ID。

    关键设计：只依赖 (doc_id, page, 页内序号)，不依赖正文。
      好处 —— 改切块参数只影响新增的块，老块 ID 不变，可以增量更新；
      代价 —— 如果某一页前面的块被合并，后面块的 order 会整体前移，ID 就变了。
    先用这个方案，等 W07 做重复导入时验证是否够用。
    """
    # 不用 Python 内置 hash()：它带随机盐，进程重启后结果就变；
    # 这里要确定性（同一三元组永远同一 ID），所以用 hashlib.sha1 取前 12 位
    return hashlib.sha1(f'{doc_id}:{page}:{order}'.encode()).hexdigest()[:12]


def build_chunks(
        pages: list[Page],
        doc_id: str = DOC_ID,
        max_chars: int = MAX_CHARS,
        overlap: int = OVERLAP,
        doc_name: str | None = None,
) -> list[Chunk]:
    """把页列表转成块列表。max_chars/overlap 可覆盖，供切块长度对比实验使用。"""
    chunks = []
    doc_name = doc_name or doc_id
    for page_info in pages:
        page_num = page_info['page']
        text = page_info['text']
        if not text.strip():
            continue
        segments = split_text(text, max_chars=max_chars, overlap=overlap)
        for order, seg in enumerate(segments):
            chunk = {
                'id': make_chunk_id(doc_id, page_num, order),
                'doc_id': doc_id,
                'doc_name': doc_name,
                'page': page_num,
                'order': order,
                'text': seg,
            }
            chunks.append(chunk)
    return chunks


if __name__ == '__main__':
    raw = load_pages(PDF_PATH)
    pages = clean_pages(raw, find_repeated_lines(raw))
    assert_text_layer(pages)

    chunks = build_chunks(pages)

    print(f'块数: {len(chunks)}')
    print(f'字符总数: {sum(len(c["text"]) for c in chunks)}')
    print('--- 示例块 ---')
    for c in chunks[:2]:
        print({k: (v[:60] + '...' if k == 'text' else v) for k, v in c.items()})

    # ===== 验收，不要改 =====
    ids = [c['id'] for c in chunks]
    assert len(ids) == len(set(ids)), '存在重复 id'
    assert all(c['text'].strip() for c in chunks), '存在空块'
    over = [c for c in chunks if len(c['text']) > MAX_CHARS * 2]
    assert not over, f'存在异常超长块 {len(over)} 个，检查切分逻辑'
    assert all(1 <= c['page'] <= len(pages) for c in chunks), '页码越界'

    again = build_chunks(pages)
    assert [c['id'] for c in again] == ids, '两次构建的 id 不一致，ID 不稳定'

    print('验收 PASS')