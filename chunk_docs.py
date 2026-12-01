#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
知识库 Markdown 结构化切块脚本
==============================
读取 02-清洗后 的 Markdown，按标题树切成检索单元（叶子块）与父块（章级全文），
输出 03-切块，供 embed_docs.py 向量化。

切块原则:
    1. 叶子块 = 最深的有内容节点，正文顶部注入 heading_path 前缀保证自包含
    2. 表格、聚合后的步骤列表是不可分原子块；表标题与表格绑定
    3. 直属内容过短的中间节点并入第一个子节点，避免产生无上下文碎块
    4. chunk_id 取内容 hash，文档改版后未变的段落 id 不变，可增量重算

用法:
    py chunk_docs.py
    py chunk_docs.py --in 02-清洗后 --out 03-切块
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Iterable

from clean_docs import log, strip_md_artifacts

IN_DIR_NAME = "02-清洗后"
OUT_DIR_NAME = "03-切块"

TARGET_CHARS = 600        # 目标块上限，超过则按块装箱拆分
HARD_MAX_CHARS = 1000     # 硬上限，仅表格分片可超过
MIN_LEAF_CHARS = 40       # 中间节点直属内容低于此值则并入子节点
TABLE_ROWS_PER_PART = 30  # 超大表格每片的数据行数

HEAD_RE = re.compile(r"^(#{1,6})\s+(.+)$")
CAPTION_RE = re.compile(r"^\*\*\s*(附表|表|图)\s*[0-9A-Za-z\-_.]*", re.S)
META_KEYS = {
    "文件编号": "doc_id",
    "版本号": "doc_version",
    "发布部门": "department",
    "生效日期": "effective_date",
    "适用范围": "scope",
}


def chars(text: str) -> int:
    """有效字数，与清洗脚本同一口径（剔除 Markdown 标记）。"""
    return len(strip_md_artifacts(text))


def digest(*parts: str) -> str:
    return hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------- #
# Markdown 解析
# --------------------------------------------------------------------------- #
def parse_frontmatter(text: str) -> tuple[dict, str]:
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end < 0:
        return {}, text
    meta: dict[str, str] = {}
    for line in text[3:end].splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip().strip('"')
    return meta, text[end + 4 :].lstrip("\n")


def split_blocks(body: str) -> list[str]:
    """按空行切块，并把表标题与其表格、裸引用行绑为不可分单元。"""
    raw = [b.strip("\n") for b in re.split(r"\n\s*\n", body) if b.strip()]
    out: list[str] = []
    for block in raw:
        is_table = block.lstrip().startswith("|")
        prev_caption = bool(out) and CAPTION_RE.match(out[-1].strip())
        is_quote = block.lstrip().startswith(">")
        if is_table and prev_caption:
            out[-1] = out[-1] + "\n\n" + block
        elif is_quote and out and not HEAD_RE.match(out[-1]):
            # 说明/注 一类的引用块不属于独立语义单元，吸附到上一块
            out[-1] = out[-1] + "\n" + block
        else:
            out.append(block)
    return out


def parse_doc_meta(blocks: list[str]) -> tuple[dict, list[str]]:
    """从文档开头的两列元信息表提取版本号、生效日期等，生产检索要用来过滤生效版本。"""
    meta: dict[str, str] = {}
    for i, block in enumerate(blocks[:4]):
        rows = [ln for ln in block.splitlines() if ln.strip().startswith("|")]
        if len(rows) < 2:
            continue
        for row in rows:
            cells = [c.strip().strip("*").strip() for c in row.strip("|").split("|")]
            if len(cells) >= 2 and cells[0] in META_KEYS:
                meta[META_KEYS[cells[0]]] = cells[1]
        if meta:
            blocks = blocks[:i] + blocks[i + 1 :]
            break
    return meta, blocks


# --------------------------------------------------------------------------- #
# 标题树
# --------------------------------------------------------------------------- #
class Node:
    __slots__ = ("level", "title", "blocks", "children")

    def __init__(self, level: int, title: str) -> None:
        self.level = level
        self.title = title
        self.blocks: list[str] = []
        self.children: list["Node"] = []


def build_tree(blocks: list[str]) -> Node:
    root = Node(1, "")
    stack: list[Node] = [root]
    for block in blocks:
        lines = block.splitlines()
        head = HEAD_RE.match(lines[0]) if lines else None
        if head:
            level = len(head.group(1))
            title = head.group(2).strip()
            while len(stack) > 1 and stack[-1].level >= level:
                stack.pop()
            node = Node(level, title)
            stack[-1].children.append(node)
            stack.append(node)
            rest = "\n\n".join(ln for ln in lines[1:] if ln.strip())
            if rest:
                node.blocks.append(rest)
        else:
            stack[-1].blocks.append(block)
    return root


class Leaf:
    __slots__ = ("path", "blocks")

    def __init__(self, path: list[str], blocks: list[str]) -> None:
        self.path = path
        self.blocks = blocks


def collect(node: Node, path: list[str], out: list[Leaf], pending: list[str]) -> None:
    """直属内容过短的节点把内容下传给第一个子节点，避免产生无上下文碎块。"""
    if not node.children:
        blocks = pending + node.blocks
        if blocks and chars("\n".join(blocks)) > 0:
            out.append(Leaf(path, blocks))
        return

    own = node.blocks
    if node.level > 1 and chars("\n".join(own)) >= MIN_LEAF_CHARS:
        out.append(Leaf(path, pending + own))
        inherit: list[str] = []
    else:
        inherit = pending + own

    for i, kid in enumerate(node.children):
        collect(kid, path + [kid.title], out, inherit if i == 0 else [])


# --------------------------------------------------------------------------- #
# 超长块拆分
# --------------------------------------------------------------------------- #
def block_kind(block: str) -> str:
    """块的主类型：含两行以上表格行即 table，优先于可能的表标题首行。"""
    lines = [ln for ln in block.splitlines() if ln.strip()]
    if sum(1 for ln in lines if ln.lstrip().startswith("|")) >= 2:
        return "table"
    if lines and lines[0].lstrip().startswith("- "):
        return "list"
    return "text"


def is_whole_table(block: str) -> bool:
    """整块都是表格（表标题除外）。"""
    lines = [ln for ln in block.splitlines() if ln.strip()]
    if len(lines) < 4:
        return False
    body = lines[1:] if CAPTION_RE.match(lines[0]) else lines
    return all(ln.lstrip().startswith("|") for ln in body)


def table_parts(block: str) -> tuple[str, list[str]]:
    """拆出表格的“表标题+表头+分隔行”前缀与数据行，分片时逐片重复前缀。"""
    lines = block.splitlines()
    caption = lines[0] if CAPTION_RE.match(lines[0]) else ""
    tbl = [ln for ln in lines if ln.strip().startswith("|")]
    prefix = "\n".join(([caption] if caption else []) + tbl[:2])
    return prefix, tbl[2:]


def pack_blocks(blocks: list[str]) -> list[list[str]]:
    """按块装箱到 TARGET_CHARS；表格与列表块视为原子，仅超大表格按行分片。"""
    groups: list[list[str]] = []
    cur: list[str] = []
    size = 0
    for block in blocks:
        n = chars(block)
        if n > TARGET_CHARS and is_whole_table(block):
            if cur:
                groups.append(cur)
                cur, size = [], 0
            prefix, rows = table_parts(block)
            for i in range(0, len(rows), TABLE_ROWS_PER_PART):
                part = prefix + "\n" + "\n".join(rows[i : i + TABLE_ROWS_PER_PART])
                groups.append([part])
            continue
        if size + n > TARGET_CHARS and cur:
            groups.append(cur)
            cur, size = [], 0
        cur.append(block)
        size += n
    if cur:
        groups.append(cur)
    return groups


# --------------------------------------------------------------------------- #
# 元数据
# --------------------------------------------------------------------------- #
def content_type(blocks: Iterable[str]) -> str:
    """取最长子块的代表类型。"""
    best, best_len = "text", -1
    for block in blocks:
        n = chars(block)
        if n > best_len:
            best, best_len = block_kind(block), n
    return best


def table_shape(blocks: Iterable[str]) -> tuple[int, int]:
    rows = cols = 0
    for block in blocks:
        lines = [ln for ln in block.splitlines() if ln.strip().startswith("|")]
        if len(lines) >= 3:
            rows += len(lines) - 2
            cols = max(cols, len(lines[0].strip().strip("|").split("|")))
    return rows, cols


def make_chunk(
    path: list[str], blocks: list[str], part: int, parts: int, doc_meta: dict
) -> dict:
    body = "\n\n".join(blocks)
    text = f"# {' > '.join(path)}\n\n{body}"
    kind = content_type(blocks)
    row_count, col_count = table_shape(blocks) if kind == "table" else (0, 0)
    return {
        "chunk_id": digest(path[0], *path[1:], body),
        "doc_title": path[0],
        "heading_path": path[1:],
        "level": max(1, len(path)),
        "content_type": kind,
        "row_count": row_count,
        "col_count": col_count,
        "char_count": chars(body),
        "part": part,
        "parts": parts,
        "parent_id": digest(path[0], *(path[1:2] or path[1:])),
        "source_file": doc_meta.get("source_file", ""),
        "file_type": doc_meta.get("file_type", ""),
        "processed_date": doc_meta.get("processed_date", ""),
        "doc_id": doc_meta.get("doc_id", ""),
        "doc_version": doc_meta.get("doc_version", ""),
        "effective_date": doc_meta.get("effective_date", ""),
        "department": doc_meta.get("department", ""),
        "text": text,
    }


def chunk_markdown(path: Path) -> tuple[list[dict], list[dict]]:
    fm, body = parse_frontmatter(path.read_text(encoding="utf-8"))
    blocks = split_blocks(body)
    doc_meta, blocks = parse_doc_meta(blocks)
    doc_meta.setdefault("doc_id", "")
    doc_meta["source_file"] = fm.get("source_file", path.name)
    doc_meta["file_type"] = fm.get("file_type", path.suffix.lstrip("."))
    doc_meta["processed_date"] = fm.get("processed_date", "")

    root = build_tree(blocks)
    # 清洗产物的契约是“文档标题独占 H1”，因此根下若只有一个 H1，它就是文档标题本身，
    # 上提为根；否则章会挂在它下面，heading_path 里文档名会重复一次、父块也退化到文档级。
    if len(root.children) == 1 and root.children[0].level == 1:
        only = root.children[0]
        root.title, root.blocks, root.children = only.title, only.blocks, only.children
    doc_title = root.title or path.stem
    # 文档标题之后的直属内容（副标题、保密声明）作为首个叶子块的前置
    leaves: list[Leaf] = []
    for i, kid in enumerate(root.children):
        pending = root.blocks if i == 0 else []
        if kid.level > 1:
            kid.blocks = pending + kid.blocks
            pending = []
        collect(kid, [doc_title, kid.title], leaves, pending)

    chunks: list[dict] = []
    for leaf in leaves:
        groups = pack_blocks(leaf.blocks)
        for idx, group in enumerate(groups, start=1):
            chunks.append(make_chunk(leaf.path, group, idx, len(groups), doc_meta))

    # 父块 = 章级全文，检索命中叶子块后回捞父块喂给模型
    parents: dict[str, dict] = {}
    for kid in root.children:
        pid = digest(doc_title, kid.title)
        body_text = render_subtree(kid)
        parents[pid] = {
            "parent_id": pid,
            "doc_title": doc_title,
            "chapter": kid.title,
            "char_count": chars(body_text),
            "text": f"# {doc_title} > {kid.title}\n\n{body_text}",
        }
    for chunk in chunks:
        if chunk["parent_id"] not in parents:
            chunk["parent_id"] = chunk["chunk_id"]
            parents[chunk["parent_id"]] = {
                "parent_id": chunk["parent_id"],
                "doc_title": doc_title,
                "chapter": " > ".join(chunk["heading_path"]),
                "char_count": chunk["char_count"],
                "text": chunk["text"],
            }
    return chunks, list(parents.values())


def render_subtree(node: Node) -> str:
    parts = ["\n\n".join(node.blocks)] if node.blocks else []
    for kid in node.children:
        parts.append("#" * min(kid.level, 6) + " " + kid.title)
        parts.append(render_subtree(kid))
    return "\n\n".join(p for p in parts if p)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")


def report(chunks: list[dict], parents: list[dict], by_doc: dict[str, int]) -> str:
    sizes = [c["char_count"] for c in chunks]
    lines = [
        "# 切块统计",
        "",
        f"- 文档 {len(by_doc)} 份，叶子块 {len(chunks)}，父块 {len(parents)}",
        f"- 块大小：均 {sum(sizes) // max(len(sizes), 1)} 字，"
        f"最小 {min(sizes)}，最大 {max(sizes)}，超过 {HARD_MAX_CHARS} 字的 {sum(1 for s in sizes if s > HARD_MAX_CHARS)} 块",
        f"- 类型分布：" + "、".join(
            f"{k} {sum(1 for c in chunks if c['content_type'] == k)}"
            for k in ("text", "table", "list")
        ),
        f"- 碎块（<{MIN_LEAF_CHARS} 字）："
        f"{sum(1 for s in sizes if s < MIN_LEAF_CHARS)}",
        "",
        "| 文档 | 块数 |",
        "| --- | --- |",
    ]
    lines += [f"| {name} | {n} |" for name, n in sorted(by_doc.items())]
    return "\n".join(lines) + "\n"


def main() -> int:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="把清洗后的 Markdown 切成检索块")
    parser.add_argument("--in", dest="src", default=str(base / IN_DIR_NAME), help="清洗产物目录")
    parser.add_argument("--out", dest="dst", default=str(base / OUT_DIR_NAME), help="切块输出目录")
    args = parser.parse_args()

    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve()
    if not src.is_dir():
        log(f"[错误] 清洗目录不存在：{src}，请先运行 clean_docs.py")
        return 1

    files = sorted(p for p in src.glob("*.md") if p.name != "chunk_report.md")
    log(f"输入目录：{src}")
    log(f"输出目录：{dst}")
    log(f"待切块文件：{len(files)} 个")
    log("-" * 72)

    all_chunks: list[dict] = []
    all_parents: list[dict] = []
    by_doc: dict[str, int] = {}
    for path in files:
        try:
            chunks, parents = chunk_markdown(path)
        except Exception as exc:  # noqa: BLE001
            log(f"[失败] {path.name}: {exc}")
            if __name__ == "__main__" and len(sys.argv) > 1:
                raise
            continue
        if not chunks:
            log(f"[跳过] {path.name}：未产出任何块")
            continue
        all_chunks.extend(chunks)
        all_parents.extend(parents)
        by_doc[path.name] = len(chunks)
        sizes = [c["char_count"] for c in chunks]
        log(
            f"[成功] {path.name} -> {len(chunks)} 块"
            f"（均 {sum(sizes) // len(sizes)} 字，最大 {max(sizes)}）"
        )

    ids = [c["chunk_id"] for c in all_chunks]
    dupes = len(ids) - len(set(ids))
    if dupes:
        log(f"[警告] 存在 {dupes} 个重复 chunk_id，已按 id 去重")
        seen: set[str] = set()
        all_chunks = [c for c in all_chunks if not (c["chunk_id"] in seen or seen.add(c["chunk_id"]))]

    dst.mkdir(parents=True, exist_ok=True)
    write_jsonl(dst / "chunks.jsonl", all_chunks)
    write_jsonl(dst / "parents.jsonl", all_parents)
    (dst / "chunk_report.md").write_text(
        report(all_chunks, all_parents, by_doc), encoding="utf-8", newline="\n"
    )

    log("-" * 72)
    log(f"叶子块：{len(all_chunks)} | 父块：{len(all_parents)} | 输出：{dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
