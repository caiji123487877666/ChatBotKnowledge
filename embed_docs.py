#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
知识库切块向量化脚本
====================
读取 03-切块/chunks.jsonl，生成向量并写入 Chroma 持久化库。

配置全部走环境变量，本地与生产保持同一入口：
    KB_EMBED_BASE_URL   默认 https://api.openai.com/v1
    KB_EMBED_API_KEY    必填（--offline 除外）
    KB_EMBED_MODEL      默认 text-embedding-3-small
    KB_EMBED_DIM        可选降维，仅部分模型支持
    KB_DB_DIR           默认 04-向量库

collection 名由模型名推导，因此切换 embedding 模型会自动落到另一个库，
不会出现新旧向量混在同一个索引里、检索质量静默下降的事故。

用法:
    py embed_docs.py                # 增量向量化（已存在的块跳过）
    py embed_docs.py --rebuild      # 删库重建
    py embed_docs.py --offline      # 无密钥时仅验证管道，禁止上生产
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

from clean_docs import log

CHUNK_DIR_NAME = "03-切块"
DB_DIR_NAME = "04-向量库"
BASE_DIR = Path(__file__).resolve().parent
BATCH_SIZE = 10         # DashScope 单次最多 10 条，取各家都安全的值
LOCAL_BATCH = 8         # 本地模型按显存/内存保守取值
MAX_RETRY = 4
OFFLINE_DIM = 512
DEFAULT_API_MODEL = "text-embedding-3-small"
DEFAULT_LOCAL_MODEL = "BAAI/bge-m3"
DEFAULT_LOCAL_DIR = ".models/bge-base-zh-v1.5"  # _fetch_model.py 落盘位置，优先于仓库 id


def env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def model_slug(model: str) -> str:
    return re.sub(r"[^0-9a-zA-Z]+", "_", model).strip("_").lower() or "model"


def default_local_model() -> str:
    """优先用 ModelScope 下好的离线目录；hf-hub 拉取会把权重 302 到国内不可达的 xet 域名。"""
    local = BASE_DIR / DEFAULT_LOCAL_DIR
    return str(local) if local.is_dir() else DEFAULT_LOCAL_MODEL


def resolve_local_model(model_name: str) -> str:
    """本地目录优先，相对路径按项目根解析，兼容从任意工作目录启动。"""
    path = Path(model_name)
    if not path.is_absolute():
        path = BASE_DIR / path
    return str(path) if path.exists() else model_name


# --------------------------------------------------------------------------- #
# 向量后端
# --------------------------------------------------------------------------- #
class OfflineBackend:
    """字符 n-gram 哈希向量。只用于验证管道连通性，无语义能力，禁止上生产。"""

    name = f"offline-ngram{OFFLINE_DIM}"
    dim = OFFLINE_DIM

    def encode(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            s = re.sub(r"\s+", "", text)
            for n in (2, 3):
                for i in range(len(s) - n + 1):
                    gram = s[i : i + n]
                    idx = int(hashlib.md5(gram.encode("utf-8")).hexdigest(), 16) % self.dim
                    vec[idx] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


class ApiBackend:
    """OpenAI 兼容的 embeddings 接口，换供应商只需改 base_url 与 model。"""

    def __init__(self, model: str, dim: int | None) -> None:
        from openai import OpenAI

        key = env("KB_EMBED_API_KEY") or env("OPENAI_API_KEY")
        if not key:
            raise SystemExit(
                "[错误] 未设置 KB_EMBED_API_KEY。\n"
                "  配置后重跑（示例，换成你的服务）：\n"
                '    $env:KB_EMBED_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"\n'
                '    $env:KB_EMBED_MODEL="text-embedding-v4"\n'
                '    $env:KB_EMBED_API_KEY="sk-..."\n'
                "  没有密钥时可先用 py embed_docs.py --offline 验证管道。"
            )
        self.client = OpenAI(api_key=key, base_url=env("KB_EMBED_BASE_URL", "https://api.openai.com/v1"))
        self.model = model
        self.dim = dim
        self.name = model if not dim else f"{model}-d{dim}"
        self._vector_dim: int | None = None

    def encode(self, texts: list[str]) -> list[list[float]]:
        use_dim = self.dim
        last: Exception | None = None
        for attempt in range(1, MAX_RETRY + 1):
            kwargs = {"model": self.model, "input": texts}
            if use_dim:
                kwargs["dimensions"] = use_dim
            try:
                resp = self.client.embeddings.create(**kwargs)
                vecs = [item.embedding for item in resp.data]
                self._vector_dim = len(vecs[0])
                return vecs
            except Exception as exc:  # noqa: BLE001
                last = exc
                # 部分网关不支持 dimensions，降级为模型原生维度而非反复重试
                if use_dim and "dimension" in str(exc).lower():
                    log(f"[警告] 服务不支持 dimensions={use_dim}，改用模型原生维度")
                    use_dim = None
                    continue
                if attempt < MAX_RETRY:
                    wait = 1.6 ** attempt
                    log(f"[重试 {attempt}/{MAX_RETRY}] {type(exc).__name__}: {exc} -> {wait:.1f}s")
                    time.sleep(wait)
        raise RuntimeError(f"embedding 调用连续 {MAX_RETRY} 次失败：{last}")


class LocalBackend:
    """本地 sentence-transformers 模型推理，数据不出内网，满足受控文件要求。"""

    def __init__(self, model_name: str) -> None:
        # 企业网络常做 SSL 拦截，根证书只存在于系统存储；hf-hub 默认用 certifi 会校验失败
        try:
            import truststore

            truststore.inject_into_ssl()
        except ImportError:
            pass
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise SystemExit(
                "[错误] 缺少 sentence-transformers。\n"
                "  在项目内安装（国内建议用镜像）：\n"
                "    py -m venv .venv\n"
                "    .\\.venv\\Scripts\\python.exe -m pip install "
                "-i https://pypi.tuna.tsinghua.edu.cn/simple sentence-transformers"
            )
        local = Path(model_name)
        if local.exists():
            log(f"加载本地模型 {local}（离线目录，不访问网络）...")
        else:
            log(f"加载本地模型 {model_name}（首次运行会下载权重，bge-base-zh 约 400MB）...")
        self.model = SentenceTransformer(str(local) if local.exists() else model_name)
        # 只保留短名：绝对路径会随部署机器变化，写进元数据后既泄露路径又失去比较意义
        self.name = Path(model_name.replace("\\", "/").rstrip("/")).name or model_name
        self.dim = int(self.model.get_sentence_embedding_dimension() or 0)
        self._vector_dim = self.dim

    def encode(self, texts: list[str]) -> list[list[float]]:
        vecs = self.model.encode(
            texts,
            batch_size=LOCAL_BATCH,
            normalize_embeddings=True,  # 余弦距离要求向量归一化
            show_progress_bar=False,
        )
        return [[float(x) for x in v] for v in vecs]


# --------------------------------------------------------------------------- #
# 数据装载
# --------------------------------------------------------------------------- #
def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"[错误] 找不到 {path}，请先运行 chunk_docs.py")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def to_meta(chunk: dict, backend_name: str) -> dict:
    """展平成 Chroma 可存的标量；这些字段是生产做版本过滤与权限过滤的依据。"""
    path = chunk["heading_path"]
    return {
        "source_file": chunk["source_file"],
        "doc_title": chunk["doc_title"],
        "heading_path": " > ".join(path),
        "chapter": path[0] if path else chunk["doc_title"],
        "section": path[-1] if len(path) > 1 else "",
        "content_type": chunk["content_type"],
        "row_count": int(chunk["row_count"]),
        "col_count": int(chunk["col_count"]),
        "char_count": int(chunk["char_count"]),
        "part": int(chunk["part"]),
        "parts": int(chunk["parts"]),
        "parent_id": chunk["parent_id"],
        "doc_id": chunk["doc_id"],
        "doc_version": chunk["doc_version"],
        "effective_date": chunk["effective_date"],
        "department": chunk["department"],
        "embed_model": backend_name,
    }


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> int:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="把切块结果向量化写入 Chroma")
    parser.add_argument("--src", default=str(base / CHUNK_DIR_NAME), help="切块目录")
    parser.add_argument("--db", default=env("KB_DB_DIR", str(base / DB_DIR_NAME)), help="向量库目录")
    parser.add_argument("--model", default=None)
    parser.add_argument("--dim", type=int, default=int(env("KB_EMBED_DIM") or 0) or None)
    parser.add_argument("--batch", type=int, default=BATCH_SIZE)
    parser.add_argument("--rebuild", action="store_true", help="删除已有 collection 重建")
    parser.add_argument("--no-prune", action="store_true", help="不清理库中已不存在的旧块")
    parser.add_argument(
        "--backend", choices=("api", "local", "offline"), default=env("KB_EMBED_BACKEND", "api"),
        help="向量后端：api=OpenAI 兼容接口，local=本地模型，offline=仅验证管道",
    )
    parser.add_argument("--offline", action="store_true", help="等同于 --backend offline")
    args = parser.parse_args()

    chunks = load_jsonl(Path(args.src) / "chunks.jsonl")
    mode = "offline" if args.offline else args.backend
    backend: object
    if mode == "offline":
        log("[警告] --offline 使用字符 n-gram 哈希向量，只能验证管道，检索结果无语义，禁止上生产。")
        backend = OfflineBackend()
    elif mode == "local":
        backend = LocalBackend(resolve_local_model(args.model or default_local_model()))
    else:
        backend = ApiBackend(args.model or DEFAULT_API_MODEL, args.dim)
    # OfflineBackend/本地后端均只有短名 name，避免把本机路径写进元数据
    model_name = backend.name  # type: ignore[union-attr]

    import chromadb

    db_dir = Path(args.db).resolve()
    db_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_dir))
    coll_name = f"kb_docs_{model_slug(backend.name)}"  # type: ignore[union-attr]

    if args.rebuild:
        try:
            client.delete_collection(coll_name)
            log(f"已删除旧 collection：{coll_name}")
        except Exception:  # noqa: BLE001
            pass

    coll = client.get_or_create_collection(
        name=coll_name,
        metadata={"hnsw:space": "cosine", "embed_model": model_name},
    )

    existing = set(coll.get(include=[])["ids"])
    todo = [c for c in chunks if c["chunk_id"] not in existing]
    log(f"collection：{coll_name}")
    log(f"总块 {len(chunks)} | 库中已有 {len(existing)} | 待向量化 {len(todo)}")

    if args.offline or todo:
        total, failed = len(todo), 0
        for i in range(0, total, args.batch):
            batch = todo[i : i + args.batch]
            try:
                vecs = backend.encode([c["text"] for c in batch])  # type: ignore[union-attr]
            except Exception as exc:  # noqa: BLE001
                log(f"[失败] 批次 {i // args.batch + 1} 中止：{exc}")
                failed += len(batch)
                break
            coll.upsert(
                ids=[c["chunk_id"] for c in batch],
                embeddings=vecs,
                documents=[c["text"] for c in batch],
                metadatas=[to_meta(c, model_name) for c in batch],
            )
            done = min(i + args.batch, total)
            log(f"  已向量化 {done}/{total}" + (f"（{done * 100 // total}%）" if total else ""))
        if failed:
            log(f"[警告] {failed} 块未写入，修复后重跑即可从断点继续。")
            return 1

    # 清理已不存在的旧块：文档改版或删除后，旧向量残留会让模型引用过期条款
    if not args.no_prune:
        live = {c["chunk_id"] for c in chunks}
        stale = sorted(existing - live)
        if stale:
            coll.delete(ids=stale)
            log(f"已清理过期块 {len(stale)} 个")
        else:
            log("无过期块")

    dim = getattr(backend, "_vector_dim", None) or getattr(backend, "dim", 0)
    log("-" * 72)
    log(f"库内向量数：{coll.count()} | 维度：{dim} | 落盘：{db_dir}")
    log(f"下一步：py query_docs.py \"投诉处理结论时限是多久\"")
    return 0


if __name__ == "__main__":
    sys.exit(main())
