#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
知识库客户端（把这个文件复制到你的项目里用）
============================================
只依赖标准库，不需要 torch / chromadb / sentence-transformers。

前置条件：知识库项目已启动服务
    cd c:\\Users\\TraeYoung\\Documents\\KnowledgeBase
    .\\.venv\\Scripts\\python.exe search_server.py

两种调用方式:

    # 方式一：只要原文片段
    from kb_client import search
    hits = search("投诉处理结论时限是多久", topk=3)
    print(hits[0]["text"])

    # 方式二：要一段能直接喂给大模型的上下文
    from kb_client import context
    prompt = f"根据以下制度回答用户问题：\n\n{context('最多能赔客户多少钱')}"

命令行自测:
    python kb_client.py                  # 探活 + 三个场景演示
    python kb_client.py "退款审核要多久"   # 只查这一句
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


def _resolve_base() -> str:
    """服务地址发现顺序：环境变量 > .server_port > 默认 8765。

    服务端端口被占用时会自动顺延并改写 .server_port，这里读文件就能跟上。
    客户端被复制到其他项目后读不到该文件，此时用 KB_BASE_URL 环境变量指定。
    """
    env = os.environ.get("KB_BASE_URL")
    if env:
        return env.rstrip("/")
    port_file = Path(__file__).resolve().with_name(".server_port")
    if port_file.exists():
        try:
            return f"http://127.0.0.1:{int(port_file.read_text(encoding='utf-8').strip())}"
        except (ValueError, OSError):
            pass
    return "http://127.0.0.1:8765"


BASE_URL = _resolve_base()


class KBError(RuntimeError):
    """知识库不可用。调用方可以据此降级，而不是拿到一堆空结果继续跑。"""


def search(
    q: str,
    topk: int = 3,
    mode: str = "hybrid",
    ctype: str = "",
    doc: str = "",
    parent: bool = False,
    timeout: float = 30.0,
) -> list[dict]:
    """检索知识库，返回按相关度排序的块列表。

    q       自然语言问题，如 "投诉处理结论时限是多久"
    topk    返回条数
    mode    hybrid（推荐，向量 + BM25 融合）/ vector / bm25
    ctype   按块类型过滤：text / table / list
    doc     按源文件过滤，如 "01_"
    parent  True 时每条结果多带 parent_text（章级全文）

    每项字段:
        rank, score, chunk_id, doc_title, heading_path, path,
        content_type, char_count, source_file, parent_id,
        text, vec_rank, bm_rank
    """
    params: dict[str, object] = {"q": q, "topk": topk, "mode": mode}
    if ctype:
        params["type"] = ctype
    if doc:
        params["doc"] = doc
    if parent:
        params["parent"] = 1
    url = f"{BASE_URL}/search?" + urllib.parse.urlencode(params)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "ignore")
        raise KBError(f"检索失败 HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise KBError(f"连不上知识库 {BASE_URL}，请先启动 search_server.py") from exc
    return data["results"]


def context(q: str, topk: int = 3, max_chars: int = 2500) -> str:
    """把检索结果拼成可直接塞进 prompt 的上下文文本。

    默认取章级父块（parent_text）而非叶子块：叶子块为精确检索而切碎，喂模型时
    缺前后文；父块是完整一章。max_chars 控制总长度，防止撑爆模型上下文。
    """
    hits = search(q, topk=topk, parent=True)
    parts: list[str] = []
    used = 0
    for hit in hits:
        body = hit.get("parent_text") or hit["text"]
        if used + len(body) > max_chars and parts:
            break
        parts.append(f"【资料{hit['rank']}】{hit['path']}\n{body}")
        used += len(body)
    return "\n\n".join(parts)


def health(timeout: float = 5.0) -> dict:
    """探活，返回 {collection, vectors, chunks}。服务不可用时抛 KBError。"""
    try:
        with urllib.request.urlopen(f"{BASE_URL}/health", timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise KBError(f"连不上知识库 {BASE_URL}，请先启动 search_server.py") from exc


def _demo() -> int:
    info = health()
    print(f"服务正常 | {info['collection']} | 向量 {info['vectors']} 条\n")

    print("--- 场景 1：取最相关的一条原文 ---")
    hits = search("投诉处理结论时限是多久", topk=1)
    top = hits[0]
    print(f"{top['path']}")
    print(f"{top['text'][:160]}...\n")

    print("--- 场景 2：拼成给大模型的上下文 ---")
    ctx = context("最多能赔客户多少钱", topk=2)
    print(f"{len(ctx)} 字，前 200 字：")
    print(ctx[:200].replace("\n", " "), "...\n")

    print("--- 场景 3：按类型和文档过滤 ---")
    for hit in search("退款审核", topk=2, ctype="table", doc="01_"):
        print(f"{hit['rank']}. [{hit['content_type']}] {hit['path']}")
    return 0


def main() -> int:
    if len(sys.argv) > 1:
        for hit in search(sys.argv[1], topk=3, parent=True):
            print(f"{hit['rank']}. {hit['path']}")
            print(f"   {hit['content_type']} | {hit['char_count']} 字 | "
                  f"向量 {hit['vec_rank']} | BM25 {hit['bm_rank']}")
            print()
        return 0
    return _demo()


if __name__ == "__main__":
    sys.exit(main())
