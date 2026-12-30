"""W06-1：PDF 解析

目标：把 PDF 变成「带页码的文本页」，并识别两类常见脏数据：
  1. 页眉页脚——在几乎每一页重复出现的短行，留着会污染检索
  2. 无文字层——扫描件，提取出来是空字符串，必须显式报错

产出结构：每页一个 dict
    {'page': 1, 'text': '本页正文（已剔除页眉页脚）'}

验收（__main__ 里已写好，别改）：
  - 页数与 PDF 实际页数一致
  - 有文字的页不少于 80%（第 1 页为封面，天然为空）
  - 扫描件能被 assert_text_layer 拦下
"""
from collections import Counter
import hashlib
from pathlib import Path
from page import Page
from document import Document
import re

import pymupdf

PDF_DIR = Path(__file__).resolve().parent.parent / 'pdf'
PDF_PATH = PDF_DIR / 'AlibabaJavaDevelopmentManual.pdf'

# 兼容 v1.0：首份语料的 doc_id 保持 ali_java_manual，已有块 ID 和评测基线不变
LEGACY_DOC_IDS = {PDF_PATH.name: 'ali_java_manual'}


def iter_pdfs(pdf_dir: str | Path = PDF_DIR) -> list[Path]:
    """返回目录下所有 PDF（按文件名排序），不存在目录时明确报错。"""
    pdf_dir = Path(pdf_dir)
    if not pdf_dir.is_dir():
        raise FileNotFoundError(f'PDF 目录不存在：{pdf_dir}')
    return sorted(
        p for p in pdf_dir.iterdir()
        if p.is_file() and p.suffix.lower() == '.pdf'
    )


def make_doc_id(pdf_path: str | Path) -> str:
    """从文件名生成稳定的 doc_id；中文/特殊字符文件名用哈希兜底。"""
    path = Path(pdf_path)
    if path.name in LEGACY_DOC_IDS:
        return LEGACY_DOC_IDS[path.name]
    slug = re.sub(r'[^a-z0-9]+', '_', path.stem.lower()).strip('_')
    if slug:
        return slug
    return 'doc_' + hashlib.sha1(path.stem.encode('utf-8')).hexdigest()[:8]


def load_documents(pdf_dir: str | Path = PDF_DIR) -> list[Document]:
    """解析目录下所有 PDF，逐文档完成噪声清洗与文字层校验。

    返回：
        [{'doc_id', 'doc_name', 'path', 'pages': [{'page', 'text'}], 'page_count'}]
    """
    pdfs = iter_pdfs(pdf_dir)
    if not pdfs:
        raise FileNotFoundError(f'PDF 目录中没有 PDF：{pdf_dir}')

    docs = []
    seen = set()
    for pdf_path in pdfs:
        doc_id = make_doc_id(pdf_path)
        if doc_id in seen:
            suffix = 2
            while f'{doc_id}_{suffix}' in seen:
                suffix += 1
            doc_id = f'{doc_id}_{suffix}'
        seen.add(doc_id)

        raw = load_pages(pdf_path)
        noise = find_repeated_lines(raw)
        pages = clean_pages(raw, noise)
        assert_text_layer(pages)
        docs.append({
            'doc_id': doc_id,
            'doc_name': pdf_path.name,
            'path': str(pdf_path),
            'pages': pages,
            'page_count': len(pages),
        })
    return docs


def _norm(line: str) -> str:
    """比对用的归一化：去空白 + 去行尾页码。

    这份 PDF 每页开头是「——禁止用于商业用途，违者必究——   3 / 35」，
    页码随页变化，所以整行精确匹配永远只出现 1 次，频次法会漏检。
    归一化掉空白和尾部 n/m 页码后才能聚成同一个噪声指纹。
    """
    # 去除字符串中所有的空白字符
    s = re.sub(r'\s+', '', line)
    # 去除字符串结尾处的“数字/数字”格式内容
    s = re.sub(r'\d+/\d+$', '', s)
    return s


def load_pages(pdf_path: str | Path) -> list[Page]:
    """解析 PDF，返回 [{'page': int, 'text': str}]，page 从 1 开始。"""
    with pymupdf.open(pdf_path) as pdf:
        pages = []
        for i in range(pdf.page_count):
            page = pdf.load_page(i)
            text = page.get_text('text')
            pages.append({'page': i + 1, 'text': text})
        return pages


def find_repeated_lines(
        pages: list[Page],
        min_ratio: float = 0.6
) -> set[str]:
    """找出在超过 min_ratio 比例的页面里都出现的短行，视为页眉页脚。"""
    counter = Counter()
    for p in pages:
        lines = {_norm(line) for line in p['text'].split('\n') if _norm(line)}
        for line in lines:
            counter[line] += 1
    threshold = len(pages) * min_ratio
    return {line for line, cnt in counter.items() if cnt >= threshold and len(line) <= 80}


def clean_pages(
        pages: list[Page],
        noise_lines: set[str]
) -> list[Page]:
    """把页眉页脚从每页文本里剔除，返回新的 pages。"""
    result = []
    for p in pages:
        lines = p['text'].split('\n')
        cleaned = [line for line in lines if _norm(line) not in noise_lines]
        result.append({'page': p['page'], 'text': '\n'.join(cleaned)})
    return result


def assert_text_layer(
        pages: list[Page],
        min_avg_chars: int = 20
) -> None:
    """确认 PDF 有文字层，否则抛 ValueError（用于识别扫描件）。"""
    total = sum(len(p['text']) for p in pages)
    avg = total / len(pages) if pages else 0
    if avg < min_avg_chars:
        raise ValueError(f'文字层平均每页 {avg:.1f} 字符，低于阈值 {min_avg_chars}，可能是扫描件')


if __name__ == '__main__':
    raw = load_pages(PDF_PATH)
    print(f'总页数: {len(raw)}')

    noise = find_repeated_lines(raw)
    print(f'疑似页眉页脚 {len(noise)} 行，例如: {sorted(noise)[:5]}')

    pages = clean_pages(raw, noise)
    assert_text_layer(pages)

    # ===== 验收，不要改 =====
    doc = pymupdf.open(PDF_PATH)
    assert len(pages) == doc.page_count, f'页数不一致: {len(pages)} vs {doc.page_count}'
    non_empty = sum(1 for p in pages if p['text'].strip())
    assert non_empty >= len(pages) * 0.8, f'有文字的页仅 {non_empty}/{len(pages)}，可能是扫描件'
    assert all(p['page'] == i + 1 for i, p in enumerate(pages)), '页码未从 1 连续编号'

    # 扫描件必须被拦下
    try:
        assert_text_layer([{'page': 1, 'text': ''}])
    except ValueError:
        pass
    else:
        raise AssertionError('空文字层应当抛 ValueError')

    print(f'--- 清洗后第 2 页前 300 字（第 1 页是封面，天然为空）---')
    print(pages[1]['text'][:300])
    print('验收 PASS')