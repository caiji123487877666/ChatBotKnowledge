#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
检索效果批量评测
================
读题库文件，逐题跑检索，判定 top-k 里是否召回了正确答案，输出 Recall@k、MRR
与未命中明细。用于对比不同模式 / 参数 / 模型的效果，避免"改完感觉变好了"。

题库格式（JSONL，每行一条），两种判定方式二选一：
    {"id": "q01", "q": "投诉处理结论时限是多久", "topic": "投诉处理结论", "answer": "48 小时"}
    {"id": "c01", "q": "东西买回来不想要了能退吗", "chapter": "七日无理由退货"}

判定规则：
    answer 型：某个块的正文同时包含 topic 与 answer（topic 可省），适合有明确答案值的题。
    chapter 型：某个块的标题路径包含 chapter，适合口语化、无唯一答案表述的题。
    topic/answer 照抄文档术语，BM25 天然占优；口语化题必须用 chapter 型，
    否则题库会系统性地偏爱词项检索。

用法:
    py eval_docs.py --backend local                 # 混合检索，默认 k=10
    py eval_docs.py --backend local --mode vector   # 对比纯向量
    py eval_docs.py --backend local --mode bm25
    py eval_docs.py --backend local --verbose       # 逐题打印命中名次
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from clean_docs import log
from embed_docs import load_jsonl
from query_docs import CHUNK_DIR_NAME, DB_DIR_NAME, build_backend, open_collection, search

QUESTION_FILE = "eval_questions.jsonl"


def norm(text: str) -> str:
    """抹平空白差异：文档里既有“≤100元”也有“≤48 小时”，直接比字符串会漏判。"""
    return re.sub(r"\s+", "", text)


def path_of(chunk: dict) -> str:
    return norm(" > ".join([chunk["doc_title"]] + chunk["heading_path"]))


def judge(hits: list[dict], q: dict) -> int | None:
    """返回首次命中的名次：chapter 型按标题路径判定，否则按 answer 文本判定。"""
    chapter = norm(q.get("chapter", ""))
    answer = norm(q.get("answer", ""))
    topic = norm(q.get("topic", ""))
    for hit in hits:
        chunk = hit["chunk"]
        if chapter:
            if chapter in path_of(chunk):
                return hit["rank"]
            continue
        body = norm(chunk["text"])
        if answer and answer in body and (not topic or topic in body):
            return hit["rank"]
    return None


def validate(questions: list[dict], chunks: list[dict]) -> list[str]:
    """题目自检：期望结果必须真的存在于某个块中，否则是题目写错，不是检索失败。"""
    bad: list[str] = []
    texts = [norm(c["text"]) for c in chunks]
    paths = [path_of(c) for c in chunks]
    for q in questions:
        qid = q.get("id", "?")
        chapter = norm(q.get("chapter", ""))
        if chapter:
            if not any(chapter in p for p in paths):
                bad.append(qid)
            continue
        topic, answer = norm(q.get("topic", "")), norm(q.get("answer", ""))
        if not answer or not any(answer in t and (not topic or topic in t) for t in texts):
            bad.append(qid)
    return bad


def main() -> int:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="检索效果批量评测")
    parser.add_argument("--questions", default=str(base / QUESTION_FILE), help="题库文件")
    parser.add_argument("--db", default=str(base / DB_DIR_NAME))
    parser.add_argument("--src", default=str(base / CHUNK_DIR_NAME))
    parser.add_argument("--model", default=None)
    parser.add_argument("--dim", type=int, default=None)
    parser.add_argument("--topk", type=int, default=10, help="最大召回深度，同时作为 Recall@k 的上界")
    parser.add_argument("--mode", choices=("hybrid", "vector", "bm25"), default="hybrid")
    parser.add_argument(
        "--backend", choices=("api", "local", "offline"), default="api",
        help="向量后端，必须与建库时一致",
    )
    parser.add_argument("--verbose", action="store_true", help="逐题打印命中名次")
    args = parser.parse_args()

    qpath = Path(args.questions)
    if not qpath.exists():
        log(f"[错误] 找不到题库 {qpath}，请先创建（格式见文件头注释）。")
        return 1

    questions = load_jsonl(qpath)
    chunks = load_jsonl(Path(args.src).resolve() / "chunks.jsonl")
    backend = build_backend(args.backend, args.model, args.dim)
    coll, coll_name = open_collection(Path(args.db).resolve(), backend)

    bad = validate(questions, chunks)
    if bad:
        log(f"[警告] 这些题目在切块中找不到期望答案，属于题目错误，会拉低分数：{bad}")

    ranks: list[int | None] = []
    misses: list[tuple[dict, list[dict]]] = []
    for q in questions:
        hits = search(q["q"], chunks, coll, backend, args.mode, args.topk)
        rank = judge(hits, q)
        ranks.append(rank)
        if rank is None:
            misses.append((q, hits))

    total = len(ranks)
    found = [r for r in ranks if r]
    mrr = sum(1 / r for r in found) / total if total else 0.0

    log(f"题库 {qpath.name} | {total} 题 | 后端 {args.backend} | 模式 {args.mode}")
    log(f"库 {coll_name} | 向量数 {coll.count()} | 最大召回 {args.topk}")
    log("")
    ks = sorted({1, 3, 5, args.topk})
    for k in ks:
        hit = sum(1 for r in ranks if r and r <= k)
        log(f"  Recall@{k:<2}  {hit / total:.3f}   ({hit}/{total})")
    log(f"  MRR        {mrr:.3f}")

    if args.verbose:
        log("")
        log("逐题结果：")
        for q, rank in zip(questions, ranks):
            mark = f"rank {rank}" if rank else "MISS"
            log(f"  [{mark:>8}] {q['id']} {q['q']}")

    if misses:
        log("")
        log("未命中明细：")
        for q, hits in misses:
            if hits:
                top = hits[0]["chunk"]
                desc = " > ".join([top["doc_title"]] + top["heading_path"])
            else:
                desc = "-"
            log(f"  {q['id']} {q['q']}  → top1: {desc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
