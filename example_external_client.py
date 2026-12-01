#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
跨项目只读访问示例
==================
演示另一个项目如何直接读取本知识库的 Chroma 库，不需要复制文件、不需要调用本项目代码。
只需要两样东西：同一个 embedding 模型 + 库目录路径。

关键约束（写错任何一条，检索结果就是噪音）：
    1. 必须用建库时的同一个模型 .models/bge-base-zh-v1.5，换成别的模型维度或语义空间不同；
    2. 必须 normalize_embeddings=True，建库时已归一化，余弦距离才有意义；
    3. collection 名固定为 kb_docs_bge_base_zh_v1.5，不要自己拼。

用法:
    python example_external_client.py "投诉处理结论时限是多久"
"""

from __future__ import annotations

import sys
from pathlib import Path

KB_ROOT = Path(r"C:\Users\TraeYoung\Documents\KnowledgeBase")
DB_DIR = KB_ROOT / "04-向量库"
MODEL_DIR = KB_ROOT / ".models" / "bge-base-zh-v1.5"
COLLECTION = "kb_docs_bge_base_zh_v1_5"


def main() -> int:
    query = sys.argv[1] if len(sys.argv) > 1 else "投诉处理结论时限是多久"

    import chromadb
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(str(MODEL_DIR))
    client = chromadb.PersistentClient(path=str(DB_DIR))
    coll = client.get_collection(COLLECTION)
    print(f"已连接 {COLLECTION} | 共 {coll.count()} 条")

    vector = model.encode([query], normalize_embeddings=True).tolist()
    res = coll.query(
        query_embeddings=vector,
        n_results=3,
        include=["documents", "metadatas", "distances"],
    )
    print(f"\n查询：{query}\n")
    for i, (meta, doc, dist) in enumerate(
        zip(res["metadatas"][0], res["documents"][0], res["distances"][0]), start=1
    ):
        print(f"{i}. [{1 - dist:.3f}] {meta['doc_title']} > {meta['heading_path']}")
        print(f"   {meta['source_file']} | {meta['content_type']} | {meta['char_count']}字")
        body = doc.split("\n\n", 1)[-1]
        print("   " + body.replace("\n", "\n   ")[:300])
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
