#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
知识库检索 HTTP 服务
====================
把混合检索能力暴露成 HTTP 接口，供本机或其他机器的项目调用。

为什么不在对方项目里 import 本项目代码：那要求对方装上 torch + sentence-transformers
（约 1.3GB），且版本必须与建库时匹配；而每次新起进程都要重新加载 400MB 模型，
单次查询会多花数秒。做成常驻服务后，模型与索引只加载一次，每次请求约百毫秒。

用法:
    .\\.venv\\Scripts\\python.exe search_server.py              # 默认 127.0.0.1:8765
    .\\.venv\\Scripts\\python.exe search_server.py --port 9000
    .\\.venv\\Scripts\\python.exe search_server.py --host 0.0.0.0   # 允许局域网访问，注意风险

接口:
    GET  /health
    GET  /search?q=投诉处理结论时限&topk=3&mode=hybrid&type=table&doc=01_&parent=1
    POST /search   {"q": "...", "topk": 3}

    q       查询语句（必填）
    topk    返回条数，默认 5
    mode    hybrid（默认）/ vector / bm25
    type    按 content_type 过滤：text / table / list
    doc     按源文件名模糊过滤，如 01_
    parent  传 1 时额外返回章级父块全文
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from clean_docs import log
from embed_docs import load_jsonl
from query_docs import (
    CHUNK_DIR_NAME,
    DB_DIR_NAME,
    build_backend,
    load_parents,
    open_collection,
    search,
)


PORT_FILE = ".server_port"   # 记录实际监听端口，客户端靠它自动发现
MAX_PORT_TRIES = 10     # 从起始端口往后最多试这么多个


def _in_use(host: str, port: int, timeout: float = 0.3) -> bool:
    """探测端口上是否真的有人在监听。

    Windows 下 SO_REUSEADDR 允许两个进程绑定同一端口且 bind() 不报错，
    光靠 bind 失败来判断端口冲突会漏判（服务以为自己起来了，实际流量归属随机），
    所以必须主动连一下。
    """
    probe = "127.0.0.1" if host in ("0.0.0.0", "") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        return sock.connect_ex((probe, port)) == 0


def bind_port(host: str, start: int, tries: int = MAX_PORT_TRIES):
    """从 start 开始依次尝试绑定，被占用就顺延。

    端口冲突多半是上一个实例没退干净。直接报错要人去查 netstat，顺延更省事；
    但顺延后必须把实际端口写入 .server_port，否则客户端还按老端口连，
    只会看到“连不上”，比端口冲突更难排查。
    """
    last: Exception | None = None
    for offset in range(tries):
        candidate = start + offset
        if _in_use(host, candidate):
            log(f"端口 {candidate} 已被占用，尝试下一个")
            continue
        try:
            return ThreadingHTTPServer((host, candidate), Handler), candidate
        except OSError as exc:
            last = exc
            log(f"端口 {candidate} 不可用（{exc.strerror or exc}），尝试下一个")
    raise SystemExit(
        f"[错误] {start}–{start + tries - 1} 均不可用，请用 --port 指定其他端口。"
        f"最后错误：{last}"
    )


class State:
    """启动时加载一次，所有请求复用。"""

    chunks: list[dict] = []
    parents: dict[str, dict] = {}
    backend: object | None = None
    coll: object | None = None
    coll_name: str = ""


def to_payload(hit: dict, want_parent: bool) -> dict:
    chunk = hit["chunk"]
    item = {
        "rank": hit["rank"],
        "score": round(float(hit["score"]), 6),
        "chunk_id": chunk["chunk_id"],
        "doc_title": chunk["doc_title"],
        "heading_path": chunk["heading_path"],
        "path": " > ".join([chunk["doc_title"]] + chunk["heading_path"]),
        "content_type": chunk["content_type"],
        "char_count": chunk["char_count"],
        "source_file": chunk["source_file"],
        "parent_id": chunk["parent_id"],
        "text": chunk["text"],
        # 两路名次可能缺席：vector 模式下没有 bm_rank，bm25 模式下没有 vec_rank
        "vec_rank": hit.get("vec_rank"),
        "bm_rank": hit.get("bm_rank"),
        # 余弦相似度，调用方据此判断“是否真的查到了相关内容”，低于阈值应转人工
        "similarity": (round(float(hit["similarity"]), 4)
                       if hit.get("similarity") is not None else None),
    }
    if want_parent and chunk["parent_id"] in State.parents:
        item["parent_text"] = State.parents[chunk["parent_id"]]["text"]
    return item


class Handler(BaseHTTPRequestHandler):
    server_version = "KBRetriever/1.0"

    def reply(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        pass  # 关掉逐请求的访问日志，用业务日志代替

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            self.reply(
                {
                    "status": "ok",
                    "collection": State.coll_name,
                    "vectors": State.coll.count() if State.coll else 0,
                    "chunks": len(State.chunks),
                }
            )
            return
        if parsed.path == "/search":
            params = {k: v[0] for k, v in parse_qs(parsed.query).items()}
            self.handle_search(params)
            return
        self.reply({"error": "未知路径，可用 /search 与 /health"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        if urlparse(self.path).path != "/search":
            self.reply({"error": "未知路径，可用 /search"}, 404)
            return
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            params = json.loads(raw.decode("utf-8") or "{}")
        except (json.JSONDecodeError, UnicodeDecodeError):
            self.reply({"error": "请求体不是合法 JSON"}, 400)
            return
        if not isinstance(params, dict):
            self.reply({"error": "请求体必须是 JSON 对象"}, 400)
            return
        self.handle_search(params)

    def handle_search(self, params: dict) -> None:
        query = str(params.get("q") or "").strip()
        if not query:
            self.reply({"error": "缺少参数 q"}, 400)
            return
        try:
            topk = max(1, min(int(params.get("topk") or 5), 50))
        except (TypeError, ValueError):
            self.reply({"error": "topk 必须是整数"}, 400)
            return
        mode = str(params.get("mode") or "hybrid")
        if mode not in ("hybrid", "vector", "bm25"):
            self.reply({"error": "mode 只能是 hybrid / vector / bm25"}, 400)
            return
        ctype = str(params.get("type") or "")
        doc = str(params.get("doc") or "")
        want_parent = str(params.get("parent") or "").lower() in ("1", "true", "yes")

        started = time.perf_counter()
        try:
            hits = search(query, State.chunks, State.coll, State.backend, mode, topk, ctype, doc)
            items = [to_payload(hit, want_parent) for hit in hits]
        except ValueError as exc:
            self.reply({"error": str(exc)}, 400)
            return
        except Exception as exc:  # noqa: BLE001
            # 未捕获的异常会让 socketserver 直接断开连接，客户端只看到“连接被关闭”，查不到原因
            log(f"[错误] {type(exc).__name__}: {exc}")
            self.reply({"error": f"检索失败：{type(exc).__name__}: {exc}"}, 500)
            return
        cost_ms = (time.perf_counter() - started) * 1000
        log(f"{mode:<6} topk={topk:<2} {len(items):>2}条 {cost_ms:>5.0f}ms | {query}")
        self.reply(
            {
                "query": query,
                "mode": mode,
                "count": len(items),
                "elapsed_ms": round(cost_ms),
                "results": items,
            }
        )


def main() -> int:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="知识库检索 HTTP 服务")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址，默认仅本机")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--db", default=str(base / DB_DIR_NAME))
    parser.add_argument("--src", default=str(base / CHUNK_DIR_NAME))
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--backend", choices=("local", "api"), default="local",
        help="向量后端，必须与建库时一致",
    )
    args = parser.parse_args()

    src = Path(args.src).resolve()
    State.chunks = load_jsonl(src / "chunks.jsonl")
    State.parents = load_parents(src)
    State.backend = build_backend(args.backend, args.model)
    State.coll, State.coll_name = open_collection(Path(args.db).resolve(), State.backend)

    log(f"已加载 {len(State.chunks)} 个块、{len(State.parents)} 个父块")
    log(f"collection {State.coll_name} | 向量数 {State.coll.count()}")

    server, port = bind_port(args.host, args.port)
    port_file = base / PORT_FILE
    port_file.write_text(str(port), encoding="utf-8")
    log(f"服务已启动：http://{args.host}:{port}")
    if port != args.port:
        log(f"（起始端口 {args.port} 被占用，已顺延；客户端读 {PORT_FILE} 会自动跟上）")
    log("  GET  /health")
    log("  GET  /search?q=投诉处理结论时限&topk=3")
    log('  POST /search  {"q": "...", "topk": 3}')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log("服务已停止")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
