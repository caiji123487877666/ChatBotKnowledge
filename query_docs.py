#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
知识库混合检索
==============
向量召回（语义泛化）+ BM25 召回（术语精确匹配）+ RRF 融合。

为什么不能只用向量：客服制度里大量查询是"某环节的时限/金额是多少"，
答案藏在表格的某一行。整块编码后单行信号被其余行稀释，实测
"投诉处理结论时限是多久"的目标块只能排到第 5；而 BM25 用字符 bigram
能精确命中"投诉处理结论"，排第 1。两路召回融合后互为补足。

用法:
    py query_docs.py "投诉处理结论时限是多久" --backend local
    py query_docs.py "退货流程" --backend local --mode bm25 --type table
    py query_docs.py "单笔补偿超过多少要上报" --backend local --parent
    py query_docs.py "投诉分级" --offline --mode vector
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from collections import Counter
from pathlib import Path

from clean_docs import log
from embed_docs import (
    ApiBackend,
    LocalBackend,
    OfflineBackend,
    default_local_model,
    load_jsonl,
    model_slug,
    resolve_local_model,
)

CHUNK_DIR_NAME = "03-切块"
DB_DIR_NAME = "04-向量库"
RECALL_FACTOR = 4   # 每路召回数是最终 topk 的倍数
MIN_RECALL = 20     # 召回下限，保证融合有足够候选
RRF_K = 60          # RRF 平滑常数，取业界默认值


# --------------------------------------------------------------------------- #
# BM25：字符 bigram，不依赖分词器也能保证术语精确匹配
# --------------------------------------------------------------------------- #
def tokenize(text: str) -> list[str]:
    """中文按字符 bigram，英文数字按词整体。bigram 让"投诉处理结论"这类术语保留完整信号。"""
    tokens: list[str] = []
    for run in re.findall(r"[a-z0-9]+|[一-鿿]+", text.lower()):
        if run[0].isascii() or len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


class BM25:
    """在过滤后的候选子集上打分，保证 metadata 过滤与向量侧口径一致。"""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lengths = [sum(tf.values()) for tf in self.tfs]
        self.avgdl = sum(self.lengths) / max(len(docs), 1)
        self.df: Counter[str] = Counter()
        for tf in self.tfs:
            self.df.update(tf.keys())

    def rank(self, query: str) -> list[tuple[int, float]]:
        n = len(self.tfs)
        scores = [0.0] * n
        for term in tokenize(query):
            df = self.df.get(term, 0)
            if not df:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for i, tf in enumerate(self.tfs):
                f = tf.get(term, 0)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avgdl)
                scores[i] += idf * f * (self.k1 + 1) / denom
        return sorted(((i, s) for i, s in enumerate(scores) if s > 0), key=lambda x: -x[1])


def rrf(rankings: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    """Reciprocal Rank Fusion：只看名次不看分值，免去两路分数量纲不一致的调参。"""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for pos, cid in enumerate(ranking, start=1):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + pos)
    return fused


def accept(chunk: dict, ctype: str, doc: str) -> bool:
    if ctype and chunk["content_type"] != ctype:
        return False
    return not (doc and doc not in chunk["source_file"])


def load_parents(src: Path) -> dict[str, dict]:
    path = src / "parents.jsonl"
    return {row["parent_id"]: row for row in load_jsonl(path)} if path.exists() else {}


def build_backend(mode: str, model: str | None = None, dim: int | None = None) -> object:
    if mode == "offline":
        backend = OfflineBackend()
        log(f"[提示] 使用 {backend.name}，与真实模型检索结果不可比。")
        return backend
    if mode == "local":
        return LocalBackend(resolve_local_model(model or default_local_model()))
    import os

    return ApiBackend(model or (os.environ.get("KB_EMBED_MODEL") or "text-embedding-3-small"), dim)


def open_collection(db: Path, backend: object) -> tuple[object, str]:
    """按模型名定位 collection，避免换了后端却查到另一个库。"""
    import chromadb

    client = chromadb.PersistentClient(path=str(db))
    name = f"kb_docs_{model_slug(backend.name)}"  # type: ignore[union-attr]
    try:
        return client.get_collection(name), name
    except Exception:  # noqa: BLE001
        names = [c.name for c in client.list_collections()]
        raise SystemExit(
            f"[错误] collection {name} 不存在。现有：{names or '（空）'}\n"
            "       先运行 py embed_docs.py --backend local 建库。"
        )


def search(
    query: str,
    chunks: list[dict],
    coll: object | None,
    backend: object | None,
    mode: str = "hybrid",
    topk: int = 5,
    ctype: str = "",
    doc: str = "",
) -> list[dict]:
    """召回与融合逻辑，query_docs 与 eval_docs 共用，避免两份实现漂移。

    返回按最终名次排序的列表，每项含 rank / chunk / score / vec_rank / bm_rank。
    """
    cand = [c for c in chunks if accept(c, ctype, doc)]
    if not cand:
        raise ValueError("过滤后没有候选块，请检查 content_type / source_file 条件")
    by_id = {c["chunk_id"]: c for c in cand}
    recall = max(MIN_RECALL, topk * RECALL_FACTOR)

    vec_ids: list[str] = []
    vec_dist: dict[str, float] = {}
    if mode != "bm25":
        # Chroma 的 where 不允许多个键平铺，多个条件必须显式 $and，
        # 否则传 type + doc 两个过滤会直接报 400。
        conds: list[dict] = []
        if ctype:
            conds.append({"content_type": ctype})
        if doc:
            conds.append({"source_file": {"$contains": doc}})
        where: dict = {}
        if len(conds) == 1:
            where = conds[0]
        elif len(conds) > 1:
            where = {"$and": conds}
        res = coll.query(  # type: ignore[union-attr]
            query_embeddings=backend.encode([query]),  # type: ignore[union-attr]
            n_results=min(recall, coll.count()),  # type: ignore[union-attr]
            where=where or None,
            include=["distances"],
        )
        vec_ids = res["ids"][0]
        vec_dist = dict(zip(vec_ids, res["distances"][0]))

    bm_ids: list[str] = []
    if mode != "vector":
        bm = BM25([c["text"] for c in cand])
        bm_ids = [cand[i]["chunk_id"] for i, _ in bm.rank(query)[:recall]]

    score_of: dict[str, float]
    if mode == "hybrid":
        fused = rrf([vec_ids, bm_ids])
        order = sorted(fused, key=lambda cid: -fused[cid])[:topk]
        score_of = fused
    elif mode == "vector":
        order = vec_ids[:topk]
        score_of = {cid: 1.0 - d for cid, d in vec_dist.items()}
    else:
        order = bm_ids[:topk]
        score_of = {}

    pos_vec = {cid: i for i, cid in enumerate(vec_ids, 1)}
    pos_bm = {cid: i for i, cid in enumerate(bm_ids, 1)}
    out: list[dict] = []
    for rank, cid in enumerate(order, start=1):
        chunk = by_id.get(cid)
        if not chunk:  # 向量库与切块文件版本不一致时跳过，避免抛栈
            continue
        out.append(
            {
                "rank": rank,
                "chunk": chunk,
                "score": score_of.get(cid, 0.0),
                # 余弦相似度，供调用方设相关性门槛；bm25 模式下没有向量参与，无法给出
                "similarity": (1.0 - vec_dist[cid]) if cid in vec_dist else None,
                "vec_rank": pos_vec.get(cid),
                "bm_rank": pos_bm.get(cid),
            }
        )
    return out


def main() -> int:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="向量 + BM25 混合检索")
    parser.add_argument("query", help="查询语句")
    parser.add_argument("--db", default=str(base / DB_DIR_NAME))
    parser.add_argument("--src", default=str(base / CHUNK_DIR_NAME))
    parser.add_argument("--model", default=None)
    parser.add_argument("--dim", type=int, default=None)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--type", dest="ctype", default="", help="按 content_type 过滤")
    parser.add_argument("--doc", default="", help="按 source_file 过滤")
    parser.add_argument("--parent", action="store_true", help="额外输出章级父块全文")
    parser.add_argument(
        "--backend", choices=("api", "local", "offline"), default="api",
        help="向量后端，必须与建库时一致，否则查错库",
    )
    parser.add_argument("--offline", action="store_true", help="等同于 --backend offline")
    parser.add_argument(
        "--mode", choices=("hybrid", "vector", "bm25"), default="hybrid",
        help="hybrid=向量+BM25 融合（默认），vector=纯向量，bm25=纯词项",
    )
    args = parser.parse_args()

    src = Path(args.src).resolve()
    chunks = load_jsonl(src / "chunks.jsonl")

    backend = None
    coll = None
    coll_name = ""
    if args.mode != "bm25":
        backend = build_backend("offline" if args.offline else args.backend, args.model, args.dim)
        coll, coll_name = open_collection(Path(args.db).resolve(), backend)

    try:
        hits = search(args.query, chunks, coll, backend, args.mode, args.topk, args.ctype, args.doc)
    except ValueError as exc:
        log(f"[错误] {exc}")
        return 1

    if coll is not None:
        log(f"库 {coll_name} | 向量数 {coll.count()}")  # type: ignore[union-attr]
    parents = load_parents(src) if args.parent else {}

    log(f"模式 {args.mode} | 查询：{args.query}\n")
    for hit in hits:
        chunk = hit["chunk"]
        cid = chunk["chunk_id"]
        path = " > ".join([chunk["doc_title"]] + chunk["heading_path"])
        tags = []
        if args.mode != "bm25":
            tags.append(f"vec#{hit['vec_rank'] or '-'}")
        if args.mode != "vector":
            tags.append(f"bm25#{hit['bm_rank'] or '-'}")
        log(f"{hit['rank']}. [{hit['score']:.4f}] {path}")
        log(f"   {' '.join(tags)} | {chunk['source_file']} | {chunk['content_type']} | "
            f"{chunk['char_count']}字 | id={cid}")
        body = chunk["text"].split("\n\n", 1)[-1]
        log("   " + body.replace("\n", "\n   ")[:400])
        if args.parent and chunk["parent_id"] in parents:
            p = parents[chunk["parent_id"]]
            log(f"   ── 父块 {p['chapter']}（{p['char_count']}字）──")
            log("   " + p["text"].replace("\n", "\n   ")[:600])
        log("")
    return 0


if __name__ == "__main__":
    sys.exit(main())
