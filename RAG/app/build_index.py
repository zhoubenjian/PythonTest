"""索引构建流水线：parse → clean → chunk → vectorize → 持久化。

单独成文件的原因：embed.py 只负责「向量化 + 存取」，
对 parse/chunk 的依赖只出现在这里，职责边界清楚。
"""
from __future__ import annotations

from chunk import build_chunks
from embed import save_index, vectorize
from parse import load_documents

VOCAB_CAP = 8000


def build() -> None:
    docs = load_documents()
    chunks = []
    documents = []
    for doc in docs:
        doc_chunks = build_chunks(
            doc['pages'],
            doc_id=doc['doc_id'],
            doc_name=doc['doc_name'],
        )
        chunks.extend(doc_chunks)
        documents.append({
            'doc_id': doc['doc_id'],
            'doc_name': doc['doc_name'],
            'page_count': doc['page_count'],
            'chunk_count': len(doc_chunks),
        })
        print(f"  {doc['doc_name']}: doc_id={doc['doc_id']}，"
              f"页数={doc['page_count']}，块数={len(doc_chunks)}")

    vectorizer, matrix = vectorize(chunks)
    path = save_index(vectorizer, matrix, chunks, documents)

    vocab_size = len(vectorizer.vocabulary_)
    truncated = '已触顶，存在低频 n-gram 被截断' if vocab_size >= VOCAB_CAP else '未截断'
    print(f'索引已保存：{path}')
    print(f'文档数={len(documents)}，块数={len(chunks)}，词表={vocab_size}'
          f'（上限 {VOCAB_CAP}，{truncated}），维度={matrix.shape[1]}，'
          f'大小={path.stat().st_size // 1024}KB')


if __name__ == '__main__':
    build()
