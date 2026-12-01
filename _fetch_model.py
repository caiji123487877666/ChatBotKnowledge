#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
从 ModelScope 拉取 sentence-transformers 模型到本地目录
========================================================
hf-mirror 会把 pytorch_model.bin 302 到 cas-bridge.xethub.hf.co，该域名国内不可达，
导致 SentenceTransformer("BAAI/xxx") 下载必然失败。ModelScope 走国内 CDN，
把权重落到本地目录后，用路径加载即可完全绕开 hf-hub 网络层，生产环境也更可控。

用法:
    .\\.venv\\Scripts\\python.exe _fetch_model.py
    .\\.venv\\Scripts\\python.exe _fetch_model.py --repo BAAI/bge-base-zh-v1.5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = "BAAI/bge-base-zh-v1.5"
REVISION = "master"
# sentence-transformers 加载所需的完整文件清单，缺 tokenizer 或 Pooling 配置会在加载期报错
FILES = [
    "config.json",
    "config_sentence_transformers.json",
    "modules.json",
    "sentence_bert_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
    "pytorch_model.bin",
    "1_Pooling/config.json",
]


def human(n: float) -> str:
    return f"{n / 1e6:.1f}MB"


def main() -> int:
    parser = argparse.ArgumentParser(description="从 ModelScope 下载模型文件")
    parser.add_argument("--repo", default=REPO)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--out", default=".models", help="本地模型根目录")
    args = parser.parse_args()

    try:
        import truststore

        truststore.inject_into_ssl()  # 企业 SSL 拦截环境下用系统根证书
    except ImportError:
        pass
    import requests

    dest = Path(__file__).resolve().parent / args.out / args.repo.split("/")[-1]
    dest.mkdir(parents=True, exist_ok=True)
    base = f"https://www.modelscope.cn/models/{args.repo}/resolve/{args.revision}"

    for name in FILES:
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.stat().st_size > 0:
            print(f"[跳过] {name} ({human(target.stat().st_size)})")
            continue
        url = f"{base}/{name}"
        print(f"[下载] {name}")
        try:
            resp = requests.get(url, stream=True, timeout=60, allow_redirects=True)
            resp.raise_for_status()
        except Exception as exc:  # noqa: BLE001
            print(f"  [失败] {type(exc).__name__}: {exc}")
            return 1
        total = int(resp.headers.get("content-length") or 0)
        tmp = target.with_name(target.name + ".part")
        done = 0
        with tmp.open("wb") as fp:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if not chunk:
                    continue
                fp.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {human(done)} / {human(total)}", end="", flush=True)
        print()
        tmp.replace(target)

    missing = [n for n in FILES if not (dest / n).exists()]
    if missing:
        print(f"[错误] 缺少文件：{missing}")
        return 1
    print(f"完成 -> {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
