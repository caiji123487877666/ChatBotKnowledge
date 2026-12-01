#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
知识库原始文档批量清洗脚本
==========================
将 01-原始文件 中的 .docx / .pdf / .xlsx / .xls 转换为结构化的 Markdown，
输出到 02-清洗后，便于后续 RAG 切分与向量化。

用法:
    py clean_docs.py                 # 处理默认目录
    py clean_docs.py --raw DIR --out DIR
"""

from __future__ import annotations

import argparse
import datetime as _dt
import math
import os
import re
import sys
import traceback
from pathlib import Path
from typing import Iterable

# --------------------------------------------------------------------------- #
# 全局常量
# --------------------------------------------------------------------------- #
RAW_DIR_NAME = "01-原始文件"
OUT_DIR_NAME = "02-清洗后"
SCAN_TODO_NAME = "scan_files_todo.txt"

# 单个 Sheet 行数阈值：以内用 Markdown 表格，超过改为键值对列表
TABLE_ROW_LIMIT = 50
# 疑似扫描件阈值：平均每页有效字数低于该值即判定为扫描件
SCAN_CHARS_PER_PAGE = 50
# 全文有效字数过少（如空白页、纯图片 PDF）的绝对下限
SCAN_MIN_CHARS = 20

SUPPORTED_EXTS = {".docx", ".pdf", ".xlsx", ".xls"}
LEGACY_EXTS = {".doc": "旧版 .doc 二进制格式，请先另存为 .docx"}

# 统计容器
STATS = {"success": 0, "skipped": 0, "scan": 0, "failed": 0}
DONE_FILES: list[str] = []
USED_TARGETS: set[str] = set()
SKIPPED_FILES: list[tuple[str, str]] = []
SCAN_FILES: list[dict] = []


# --------------------------------------------------------------------------- #
# 通用工具
# --------------------------------------------------------------------------- #
def log(msg: str = "") -> None:
    print(msg, flush=True)


def warn(msg: str) -> None:
    print(f"[警告] {msg}", flush=True)


def yaml_scalar(value: str) -> str:
    """生成安全的 YAML 双引号标量。"""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def build_frontmatter(source_name: str, file_type: str) -> str:
    today = _dt.date.today().isoformat()
    return (
        "---\n"
        f"source_file: {yaml_scalar(source_name)}\n"
        f"file_type: {yaml_scalar(file_type)}\n"
        f"processed_date: {yaml_scalar(today)}\n"
        "---\n"
    )


def strip_md_artifacts(text: str) -> str:
    """去掉 Markdown 标记，仅保留文字，用于有效字数统计。"""
    return re.sub(r"[#*`>|\-\s]", "", text)


def normalize_blank_lines(text: str) -> str:
    """压缩连续空行，并去掉行尾空白。"""
    lines = [ln.rstrip() for ln in text.splitlines()]
    out: list[str] = []
    blank = 0
    for ln in lines:
        if ln.strip():
            blank = 0
            out.append(ln)
        else:
            blank += 1
            if blank <= 1:  # 段落之间最多保留一个空行
                out.append("")
    return "\n".join(out).strip() + "\n"


def sanitize_filename(name: str) -> str:
    """Windows 文件名非法字符替换。"""
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip() or "untitled"


def write_markdown(path: Path, frontmatter: str, body: str, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stripped = body.lstrip()
    first_line = stripped.splitlines()[0].strip() if stripped else ""
    # 正文首行已是同名 H1（如 Word 的 Title 样式）时不再重复插入
    prefix = "" if first_line == f"# {title}" else f"# {title}\n\n"
    content = f"{frontmatter}\n{prefix}{body}"
    path.write_text(normalize_blank_lines(content), encoding="utf-8", newline="\n")


def merge_list_blocks(blocks: list[str]) -> list[str]:
    """合并连续的列表项，避免被空行拆成松散清单。"""
    out: list[str] = []
    for block in blocks:
        is_item = block.lstrip().startswith("- ")
        if is_item and out and out[-1].lstrip().startswith("- "):
            out[-1] = out[-1] + "\n" + block
        else:
            out.append(block)
    return out


# Word 正文里手敲的伪列表标记：流程步骤写成 **1.**，要点列举写成 **•**
_NUM_ITEM_RE = re.compile(r"^\*{0,2}\s*(\d{1,2})\s*[.、．]\s*\*{0,2}(?=\s|$)")
_PAREN_ITEM_RE = re.compile(r"^\*{0,2}\s*[（(](\d{1,2})[）)]\s*\*{0,2}(?=\s|$)")
_BULLET_ITEM_RE = re.compile(r"^\*{0,2}\s*[•·●▪‣]\s*\*{0,2}(?=\s|$)")


def _item_mark(block: str) -> tuple[str, int] | None:
    """识别手敲列表项，返回 ("num", 序号) 或 ("bullet", 0)，非列表项返回 None。"""
    head = block.strip()
    m = _NUM_ITEM_RE.match(head) or _PAREN_ITEM_RE.match(head)
    if m:
        return "num", int(m.group(1))
    return ("bullet", 0) if _BULLET_ITEM_RE.match(head) else None


def _as_list_item(block: str) -> str:
    """把伪列表段落转成标准 Markdown 列表项。

    聚合后的段落之间无空行，靠换行拼接在 Markdown 里属于段内软换行，
    渲染时会挤成一行。编号 ``**N.**`` 原样保留，因为正文会引用“第 N 步”，
    改用有序列表语法反而会被渲染器重新编号。
    """
    head = block.strip()
    if _BULLET_ITEM_RE.match(head):
        # 项目符号本身即列表记号，由 ``- `` 接替
        return "- " + _BULLET_ITEM_RE.sub("", head, count=1).lstrip()
    return "- " + head


def merge_numbered_blocks(blocks: list[str]) -> list[str]:
    """把连续的编号/项目符号段落合成一块，避免流程步骤被空行切成碎片。

    merge_list_blocks 处理真正的 Word 列表样式；这里针对正文中被加粗包裹成
    ``**1.**``、``**•**`` 的手敲伪列表。它们各自是独立段落，不合并会让后续
    切块把“五步退货流程”拆成五个缺少上下文的碎块。
    """
    out: list[str] = []
    seq: list[str] = []
    kind = ""    # 当前序列类型：num / bullet
    expect = 0   # 数字序列中下一项期望的序号

    def flush() -> None:
        nonlocal kind, expect
        if len(seq) > 1:
            out.append("\n".join(_as_list_item(b) for b in seq))
        else:
            out.extend(seq)
        seq.clear()
        kind, expect = "", 0

    for block in blocks:
        mark = _item_mark(block)
        if mark is None:
            flush()
            out.append(block)
            continue

        cur_kind, num = mark
        if cur_kind == "bullet":
            if kind not in ("", "bullet"):
                flush()
            kind = "bullet"
            seq.append(block)
            continue

        # 数字序列要求从 1 起且逐项递增，跳号即视为序列已断
        if kind == "num" and num == expect:
            expect = num + 1
            seq.append(block)
            continue
        flush()
        if num == 1:
            kind, expect = "num", 2
            seq.append(block)
        else:
            out.append(block)  # 正文中孤立的编号段落不单独成序列
    flush()
    return out


# --------------------------------------------------------------------------- #
# Word (.docx)
# --------------------------------------------------------------------------- #
def _heading_level(par) -> int | None:
    """返回 Markdown 标题层级 1-6，非标题返回 None。

    docx 的 Title/标题 样式映射为 H1；Heading N 整体降一级映射为 H(N+1)，
    因为 H1 已由文档标题占用。若不降级，“第一章”会与文档标题同级，
    “文档 > 章 > 节”三级树塌陷，后续切块无法构建 heading_path。
    """
    style = getattr(par.style, "name", "") or ""
    s = style.strip().lower()
    if s in ("title", "标题"):
        return 1
    m = re.match(r"^(?:heading|标题)\s*([1-9])$", s)
    if m:
        return min(int(m.group(1)) + 1, 6)
    # 兜底：读取 outlineLvl（0 基，且 1 级大纲对应文档标题之下的第一章）
    try:
        ppr = par._p.pPr
        if ppr is not None and ppr.outlineLvl is not None:
            lvl = int(ppr.outlineLvl.val)
            if lvl < 9:
                return min(lvl + 2, 6)
    except Exception:
        pass
    return None


def _is_list_item(par) -> bool:
    style = (getattr(par.style, "name", "") or "").lower()
    if "list" in style or "列表" in style or "bullet" in style or "number" in style:
        return True
    try:
        ppr = par._p.pPr
        return ppr is not None and ppr.numPr is not None
    except Exception:
        return False


def _run_wrap(text: str, run) -> str:
    """给 run 文本套上粗体/斜体标记。"""
    if not text.strip():
        return text
    lead = text[: len(text) - len(text.lstrip())]
    trail = text[len(text.rstrip()):]
    core = text.strip()
    bold = bool(run.bold)
    italic = bool(run.italic)
    if bold:
        core = f"**{core}**"
    if italic:
        core = f"*{core}*"
    return f"{lead}{core}{trail}"


def _para_text(par) -> str:
    """把段落转成 Markdown 行内文本（保留粗体/斜体，软换行转空格）。"""
    parts: list[str] = []
    for run in par.runs:
        raw = run.text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
        if not raw:
            continue
        parts.append(_run_wrap(raw, run))
    text = "".join(parts).replace("\xa0", " ")
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def _cell_text(cell) -> str:
    """单元格文本：段落用 <br> 连接，转义竖线。"""
    chunks = [_para_text(p) for p in cell.paragraphs]
    chunks = [c for c in chunks if c]
    text = "<br>".join(chunks)
    return text.replace("|", "\\|").replace("\n", "<br>").strip()


def _table_to_md(table) -> str:
    """把 docx 表格转为标准 Markdown 表格，横向合并单元格去重、纵向合并单元格向下填充。"""
    grid: list[list[str]] = []
    for row in table.rows:
        cells: list[str] = []
        seen_tc: list[int] = []
        for cell in row.cells:
            tc_id = id(cell._tc)
            if tc_id in seen_tc:  # gridSpan 横向合并：同一单元格只输出一次
                continue
            seen_tc.append(tc_id)
            text = _cell_text(cell)
            # vMerge 续行（内容为空且带 vMerge 标记）→ 继承上一行同列的值
            if not text and _is_vmerge_continue(cell):
                col = len(cells)
                if grid and col < len(grid[-1]):
                    text = grid[-1][col]
            cells.append(text)
        grid.append(cells)

    if not grid:
        return ""
    width = max(len(r) for r in grid)
    if width == 0:
        return ""
    grid = [r + [""] * (width - len(r)) for r in grid]

    # 去掉整体为空的表格
    if not any(any(c for c in row) for row in grid):
        return ""

    header = grid[0]
    header = [h if h else f"列{i + 1}" for i, h in enumerate(header)]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    for row in grid[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _is_vmerge_continue(cell) -> bool:
    try:
        tc_pr = cell._tc.tcPr
        return tc_pr is not None and tc_pr.vMerge is not None
    except Exception:
        return False


def _iter_block_items(document) -> Iterable[tuple[str, object]]:
    """按文档顺序产出 ('p', Paragraph) / ('tbl', Table)。"""
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    body = document.element.body
    for child in body.iterchildren():
        tag = child.tag.split("}")[-1]
        if tag == "p":
            yield "p", Paragraph(child, document)
        elif tag == "tbl":
            yield "tbl", Table(child, document)


def convert_docx(path: Path) -> tuple[str, str]:
    """返回 (frontmatter_body, title)。"""
    from docx import Document

    document = Document(str(path))
    # 页眉页脚天然不在 body 中，无需额外过滤
    blocks: list[str] = []

    for kind, item in _iter_block_items(document):
        if kind == "tbl":
            md = _table_to_md(item)
            if md:
                blocks.append(md)
            continue

        par = item
        text = _para_text(par)
        if not text:
            continue
        level = _heading_level(par)
        if level:
            blocks.append("#" * level + " " + text.lstrip("# ").strip())
            continue
        if _is_list_item(par):
            indent = ""
            try:
                left = par.paragraph_format.left_indent
                if left is not None:
                    indent = "  " * int(left.pt // 18)
            except Exception:
                indent = ""
            blocks.append(f"{indent}- {text}")
            continue
        blocks.append(text)

    body = "\n\n".join(merge_list_blocks(merge_numbered_blocks(blocks)))
    title = (document.core_properties.title or "").strip()
    if not title or len(title) > 60:
        title = Path(path).stem
    return body, title


# --------------------------------------------------------------------------- #
# PDF (.pdf)
# --------------------------------------------------------------------------- #
CJK_RE = re.compile(r"[\u3000-\u9fff\uf900-\ufaff\uff00-\uffef]")
# 解析器在换行处插入的单个空格，两侧均为汉字时属于断词伪影
CJK_GAP_RE = re.compile(r"(?<=[\u4e00-\u9fff])[ \t](?=[\u4e00-\u9fff])")
SENT_END = "。！？；…！？.;!?"
PAGE_NOISE = [
    re.compile(r"^\s*[-—–\s]*\d{1,4}[-—–\s]*$"),
    re.compile(r"^\s*第\s*\d+\s*页(\s*[/／|,，]?\s*共\s*\d+\s*页)?\s*$"),
    re.compile(r"^\s*page\s*\d+(\s*(of|/)\s*\d+)?\s*$", re.I),
    re.compile(r"^\s*\d+\s*/\s*\d+\s*$"),
]
STRUCT_START = re.compile(
    r"^\s*(#{1,6}\s|\||[-*+]\s|\d+[)）.、]\s*|[（(][一二三四五六七八九十\d]+[)）]|"
    r"第[一二三四五六七八九十百]+[章节条款部分]|[一二三四五六七八九十]+[、.]\s)"
)


def _is_noise_line(line: str) -> bool:
    return any(p.match(line) for p in PAGE_NOISE)


def _ends_sentence(line: str) -> bool:
    s = line.rstrip()
    return bool(s) and s[-1] in SENT_END


def _join_pdfs(lhs: str, rhs: str) -> str:
    """按中英文规则拼接被硬换行切断的行。"""
    if lhs.endswith("-") and rhs[:1].islower():
        return lhs[:-1] + rhs.lstrip()
    if CJK_RE.match(lhs[-1:]) and CJK_RE.match(rhs[:1]):
        return lhs + rhs.lstrip()
    return lhs.rstrip() + " " + rhs.lstrip()


def repair_hard_wraps(markdown: str) -> str:
    """把段落内被硬换行切断的句子重新拼接，保留段落空行。"""
    out: list[str] = []
    buf = ""
    in_fence = False

    def flush() -> None:
        nonlocal buf
        if buf:
            out.append(buf)
            buf = ""

    for raw in markdown.splitlines():
        line = raw.rstrip()
        if line.strip().startswith("```"):
            flush()
            in_fence = not in_fence
            out.append(line)
            continue
        if in_fence:
            out.append(line)
            continue
        if not line.strip():
            flush()
            out.append("")
            continue
        if _is_noise_line(line):
            continue
        if STRUCT_START.match(line):
            flush()
            out.append(line)
            continue
        if buf and not _ends_sentence(buf) and not buf.rstrip().endswith("："):
            buf = _join_pdfs(buf, line.strip())
        else:
            flush()
            buf = line.strip()
    flush()
    return "\n".join(out)


def drop_repeated_running_heads(markdown: str, page_count: int) -> str:
    """删除在多个页面重复出现的短行（页眉/页脚残留）。"""
    if page_count < 3:
        return markdown
    lines = markdown.splitlines()
    counts: dict[str, int] = {}
    for ln in lines:
        key = ln.strip()
        if 0 < len(key) <= 60 and not key.startswith(("#", "|")):
            counts[key] = counts.get(key, 0) + 1
    threshold = max(3, int(page_count * 0.3))
    repeated = {k for k, v in counts.items() if v >= threshold}
    if not repeated:
        return markdown
    kept = [ln for ln in lines if ln.strip() not in repeated]
    return "\n".join(kept)


def _open_pdf(path: Path):
    """兼容新老 PyMuPDF 的打开方式。"""
    try:
        import pymupdf as fitz  # PyMuPDF >= 1.24
    except ImportError:  # pragma: no cover
        import fitz
    return fitz.open(str(path))


def _fallback_pdf_text(path: Path) -> tuple[str, int]:
    """pymupdf4llm 不可用时的兜底：按块抽取并合并段落。"""
    doc = _open_pdf(path)
    pages: list[str] = []
    for page in doc:
        blocks = page.get_text("blocks")
        blocks.sort(key=lambda b: (round(b[1], 1), b[0]))
        paras: list[str] = []
        for b in blocks:
            text = re.sub(r"\s+", " ", b[4]).strip()
            if text:
                paras.append(text)
        pages.append("\n\n".join(paras))
    count = doc.page_count
    doc.close()
    return "\n\n".join(pages), count


def squeeze_cjk_spaces(text: str) -> str:
    """去掉汉字之间由换行拼接引入的单个空格，保留多空格排版分隔。"""
    return CJK_GAP_RE.sub("", text)


def _is_scan_candidate(chars: int, pages: int) -> bool:
    """有效字数过少或每页密度过低 → 疑似扫描件（无文字层）。"""
    if pages <= 0:
        return False
    return chars < SCAN_MIN_CHARS or chars / pages < SCAN_CHARS_PER_PAGE


def convert_pdf(path: Path) -> tuple[str, str, int, int]:
    """返回 (body, title, page_count, effective_chars)。"""
    with _open_pdf(path) as probe:
        page_count = probe.page_count
        meta_title = (probe.metadata or {}).get("title") or ""
        raw_chars = sum(len(strip_md_artifacts(page.get_text("text"))) for page in probe)

    title = meta_title.strip() if len(meta_title.strip()) <= 60 else path.stem
    title = title or path.stem

    # 先做廉价判断，避免对扫描件调用重型解析器（也避开其 OCR 噪音提示）
    if _is_scan_candidate(raw_chars, page_count):
        return "", title, page_count, raw_chars

    raw_md = ""
    try:
        import contextlib
        import io

        import pymupdf4llm

        # pymupdf4llm 会向控制台输出解析器提示（如缺少 OCR 组件），这里只保留自身警告
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            raw_md = pymupdf4llm.to_markdown(str(path), show_progress=False)
    except Exception as exc:  # noqa: BLE001
        warn(f"pymupdf4llm 解析失败，改用 PyMuPDF 兜底：{path.name} ({exc})")
        raw_md, page_count = _fallback_pdf_text(path)

    # pymupdf4llm 用 ----- 分隔页
    raw_md = re.sub(r"\n-{5,}\n", "\n\n", raw_md)
    body = repair_hard_wraps(raw_md)
    body = squeeze_cjk_spaces(body)
    body = drop_repeated_running_heads(body, page_count)
    body = normalize_blank_lines(body)
    return body, title, page_count, len(strip_md_artifacts(body))


# --------------------------------------------------------------------------- #
# Excel (.xlsx / .xls)
# --------------------------------------------------------------------------- #
def _clean_value(value, number_format: str = "") -> str:
    """单元格值标准化：统一为可读字符串。"""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, _dt.datetime):
        if value.hour or value.minute or value.second:
            return value.strftime("%Y-%m-%d %H:%M:%S")
        return value.strftime("%Y-%m-%d")
    if isinstance(value, _dt.date):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, _dt.time):
        return value.strftime("%H:%M:%S")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if "%" in number_format:  # 百分比列按显示格式还原，避免裸浮点数
            num = f"{value * 100:.2f}"
            num = num[:-3] if num.endswith(".00") else num.rstrip("0").rstrip(".")
            return f"{num}%"
        if value.is_integer():
            return str(int(value))
        return f"{value:.10g}"
    text = str(value).replace("\r", " ").replace("\n", "<br>").strip()
    return re.sub(r"\s{2,}", " ", text)


def load_sheets_xlsx(
    path: Path,
) -> list[tuple[str, list[list[str]], list[tuple[int, int, int, int]], set[int]]]:
    """返回 [(sheet 名, 原始 grid, 合并区域, 无缓存值的公式列)]，区域为 0 基左闭右开。"""
    from openpyxl import load_workbook

    wb = load_workbook(str(path), data_only=True)
    # 第二遍读原始公式：文件未经 Excel 计算时，data_only 会拿到 None，需标记以免误认为空列
    formulas = load_workbook(str(path), data_only=False)
    sheets: list[
        tuple[str, list[list[str]], list[tuple[int, int, int, int]], set[int]]
    ] = []
    for ws in wb.worksheets:
        max_row, max_col = ws.max_row or 0, ws.max_column or 0
        if max_row == 0 or max_col == 0:
            sheets.append((ws.title, [], [], set()))
            continue
        raw_ws = formulas[ws.title]
        grid: list[list[str]] = []
        formula_cols: set[int] = set()
        for row in ws.iter_rows(min_row=1, max_row=max_row, max_col=max_col):
            line: list[str] = []
            for cell in row:
                value = _clean_value(cell.value, cell.number_format or "")
                if not value and cell.value is None:
                    raw_value = raw_ws.cell(row=cell.row, column=cell.column).value
                    if isinstance(raw_value, str) and raw_value.startswith("="):
                        formula_cols.add(cell.column - 1)
                line.append(value)
            grid.append(line)
        merges = [
            (rng.min_row - 1, rng.max_row, rng.min_col - 1, rng.max_col)
            for rng in ws.merged_cells.ranges
        ]
        sheets.append((ws.title, grid, merges, formula_cols))
    wb.close()
    formulas.close()
    return sheets


def load_sheets_xls(
    path: Path,
) -> list[tuple[str, list[list[str]], list[tuple[int, int, int, int]], set[int]]]:
    import xlrd

    book = xlrd.open_workbook(str(path))
    sheets: list[
        tuple[str, list[list[str]], list[tuple[int, int, int, int]], set[int]]
    ] = []
    for sheet in book.sheets():
        grid: list[list[str]] = []
        for r in range(sheet.nrows):
            row: list[str] = []
            for c in range(sheet.ncols):
                cell = sheet.cell(r, c)
                ctype, value = cell.ctype, cell.value
                if ctype == xlrd.XL_CELL_DATE:
                    try:
                        value = xlrd.xldate_as_datetime(value, book.datemode)
                    except Exception:
                        pass
                elif ctype in (xlrd.XL_CELL_EMPTY, xlrd.XL_CELL_BLANK):
                    value = None
                elif ctype == xlrd.XL_CELL_BOOLEAN:
                    value = bool(value)
                row.append(_clean_value(value))
            grid.append(row)
        merges = [(rlo, rhi, clo, chi) for (rlo, rhi, clo, chi) in sheet.merged_cells]
        sheets.append((sheet.name, grid, merges, set()))
    return sheets


def _trim_with_map(
    grid: list[list[str]],
) -> tuple[list[list[str]], list[int], list[int]]:
    """删除全空行列，同时返回保留下来的原始行号/列号。"""
    keep_r = [i for i, row in enumerate(grid) if any(c for c in row)]
    if not keep_r:
        return [], [], []
    width = max(len(row) for row in grid)
    padded = [grid[i] + [""] * (width - len(grid[i])) for i in keep_r]
    keep_c = [j for j in range(width) if any(row[j] for row in padded)]
    return [[row[j] for j in keep_c] for row in padded], keep_r, keep_c


def _remap_merges(
    merges: list[tuple[int, int, int, int]], keep_r: list[int], keep_c: list[int]
) -> list[tuple[int, int, int, int]]:
    """把合并区域坐标映射到裁剪后的 grid。"""
    rmap = {v: i for i, v in enumerate(keep_r)}
    cmap = {v: i for i, v in enumerate(keep_c)}
    out: list[tuple[int, int, int, int]] = []
    for rlo, rhi, clo, chi in merges:
        if rlo not in rmap or clo not in cmap:
            continue
        rows = [rmap[r] for r in range(rlo, rhi) if r in rmap]
        cols = [cmap[c] for c in range(clo, chi) if c in cmap]
        if rows and cols:
            out.append((min(rows), max(rows) + 1, min(cols), max(cols) + 1))
    return out


def _fill_merges(
    grid: list[list[str]], merges: list[tuple[int, int, int, int]], start_row: int = 0
) -> None:
    """把合并区域左上角的值填充到整个区域（表头之前的标题行不填充）。"""
    for rlo, rhi, clo, chi in merges:
        if rlo < start_row:
            continue
        value = grid[rlo][clo]
        if not value:
            continue
        for r in range(rlo, min(rhi, len(grid))):
            for c in range(clo, min(chi, len(grid[r]))):
                grid[r][c] = value


def _unique_headers(header: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out: list[str] = []
    for i, name in enumerate(header):
        base = name.strip() if name and name.strip() else f"列{i + 1}"
        if base in seen:
            seen[base] += 1
            base = f"{base}_{seen[base]}"
        else:
            seen[base] = 1
        out.append(base.replace("|", "\\|"))
    return out


def _grid_to_markdown(header: list[str], rows: list[list[str]]) -> str:
    names = _unique_headers(header)
    lines = [
        "| " + " | ".join(names) + " |",
        "| " + " | ".join(["---"] * len(names)) + " |",
    ]
    for row in rows:
        cells = [c.replace("|", "\\|") for c in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _grid_to_kv(header: list[str], rows: list[list[str]]) -> str:
    names = _unique_headers(header)
    lines: list[str] = []
    for row in rows:
        pairs = [
            f"{name}: {value.replace('|', chr(92) + '|')}"
            for name, value in zip(names, row)
            if value and value.strip()
        ]
        if pairs:
            lines.append("- " + " | ".join(pairs))
    return "\n".join(lines)


def _is_note_row(row: list[str], width: int) -> bool:
    """只有首列有内容的宽行，视为标题/说明行而非表头。"""
    return width >= 3 and sum(1 for c in row if c) == 1


def _looks_like_title(text: str) -> bool:
    return len(text) <= 40 and not re.search(r"[：:，,；;]", text)


NOTE_PREFIXES = ("说明", "注", "备注", "提示", "注意", "数据来源", "口径")


def _preamble_lines(row: list[str]) -> tuple[list[str], list[str]]:
    """把表头上方的元信息行拆成 (正文行, 注释行)。"""
    cells = [c for c in row if c and c.strip()]
    if not cells:
        return [], []
    if len(cells) == 1:
        return [cells[0]], []

    notes = [c for c in cells if c.startswith(NOTE_PREFIXES) or len(c) > 60]
    rest = [c for c in cells if c not in notes]
    lines: list[str] = []
    if any(("：" in c or ":" in c) for c in rest):
        lines.extend(rest)  # 已是 “键：值” 形式
    elif len(rest) == 2:
        lines.append(f"{rest[0]}：{rest[1]}")
    elif rest and len(rest) % 2 == 0:
        for i in range(0, len(rest), 2):
            lines.append(f"{rest[i]}：{rest[i + 1]}")
    elif rest:
        lines.append(" | ".join(rest))
    return lines, notes


def _prepare_sheet(
    grid: list[list[str]], merges: list[tuple[int, int, int, int]]
) -> tuple[
    list[list[str]], int, int, list[tuple[int, int, int, int]], int, list[int]
] | None:
    """裁剪空行空列并定位表头区，返回 (grid, 表头行, 数据结束行, 合并区域, 列数, 保留列号)。"""
    trimmed, keep_r, keep_c = _trim_with_map(grid)
    if not trimmed:
        return None
    merges = _remap_merges(merges, keep_r, keep_c)
    width = max(len(row) for row in trimmed)

    # 表头行：多数列有值，且不含 “键：值” 形式的元信息
    need = max(2, math.ceil(width * 0.6))
    header_idx: int | None = None
    for i, row in enumerate(trimmed):
        if sum(1 for c in row if c) < need:
            continue
        if width >= 3 and any(("：" in c or ":" in c) for c in row if c):
            continue
        header_idx = i
        break
    if header_idx is None:  # 兜底：首行至少有内容即当作表头
        for i, row in enumerate(trimmed):
            if sum(1 for c in row if c) >= max(1, min(2, width)):
                header_idx = i
                break
    if header_idx is None:
        header_idx = 0

    end = len(trimmed)
    while end - 1 > header_idx and _is_note_row(trimmed[end - 1], width):
        end -= 1
    return trimmed, header_idx, end, merges, width, keep_c


def _preamble_rows(
    grid: list[list[str]], merges: list[tuple[int, int, int, int]]
) -> list[list[str]]:
    prepared = _prepare_sheet(grid, merges)
    if not prepared:
        return []
    trimmed, header_idx = prepared[0], prepared[1]
    return trimmed[:header_idx]


def _sheet_title_hint(
    grid: list[list[str]], merges: list[tuple[int, int, int, int]]
) -> str | None:
    for row in _preamble_rows(grid, merges):
        cells = [c for c in row if c]
        if len(cells) == 1 and _looks_like_title(cells[0]):
            return cells[0]
    return None


def _build_sheet_section(
    name: str,
    grid: list[list[str]],
    merges: list[tuple[int, int, int, int]],
    doc_title: str | None = None,
    formula_cols: set[int] | None = None,
) -> list[str]:
    """把一个 Sheet 转成 Markdown 片段。"""
    prepared = _prepare_sheet(grid, merges)
    if not prepared:
        return []
    trimmed, header_idx, end, merges, width, keep_c = prepared
    _fill_merges(trimmed, merges, header_idx)
    header = trimmed[header_idx]
    body = trimmed[header_idx + 1 : end]

    blocks: list[str] = [f"## {name}"]

    front: list[str] = []
    notes_out: list[str] = []
    for row in trimmed[:header_idx]:
        cells = [c for c in row if c]
        if not cells:
            continue
        lines, notes = _preamble_lines(row)
        is_title_row = len(cells) == 1 and _looks_like_title(cells[0])
        for line in lines:
            if is_title_row:
                if line != doc_title:  # 与文档标题重复时不重复输出
                    front.append(f"**{line}**")
            else:
                front.append(line)
        notes_out.extend(f"> {note}" for note in notes)
    if front:
        blocks.append("\n".join(front))
    if notes_out:
        blocks.append("\n".join(notes_out))

    mode = "键值对列表" if len(body) > TABLE_ROW_LIMIT else "Markdown 表格"
    blocks.append(f"> 数据规模：{len(body)} 行 × {len(header)} 列（采用 {mode}）")

    content = (
        _grid_to_kv(header, body)
        if len(body) > TABLE_ROW_LIMIT
        else _grid_to_markdown(header, body)
    )
    if content:
        blocks.append(content)

    tail = [next((c for c in row if c), "") for row in trimmed[end:]]
    tail = [t for t in tail if t]
    if tail:
        blocks.append("\n".join(f"> {t}" for t in tail))

    # 公式列无缓存结果时显式标注，避免后续检索误认为数据缺失
    if formula_cols:
        colmap = {orig: i for i, orig in enumerate(keep_c)}
        empty_formula_cols = [
            header[colmap[c]] or f"列{colmap[c] + 1}"
            for c in sorted(formula_cols)
            if c in colmap
            and colmap[c] < len(header)
            and all(colmap[c] >= len(r) or not r[colmap[c]] for r in body)
        ]
        if empty_formula_cols:
            names = "、".join(empty_formula_cols)
            blocks.append(
                f"> 注：{names}为公式计算列，源文件未保存计算结果，此处留空。"
            )

    return blocks


def convert_excel(path: Path) -> tuple[str, str]:
    suffix = path.suffix.lower()
    sheets = load_sheets_xls(path) if suffix == ".xls" else load_sheets_xlsx(path)

    # 先用首个 Sheet 的标题行作为文档级 H1
    doc_title = next(
        (h for h in (_sheet_title_hint(g, m) for _, g, m, _ in sheets) if h), None
    ) or path.stem

    blocks: list[str] = []
    for name, grid, merges, formula_cols in sheets:
        blocks.extend(
            _build_sheet_section(name, grid, merges, doc_title, formula_cols)
        )
    return "\n\n".join(b for b in blocks if b), doc_title


# --------------------------------------------------------------------------- #
# 调度
# --------------------------------------------------------------------------- #
def process_file(path: Path, out_root: Path, raw_root: Path) -> None:
    rel = path.relative_to(raw_root)
    try:
        if path.name.startswith("~$"):  # Office 临时锁文件
            raise ValueError("Office 临时文件")

        suffix = path.suffix.lower()
        fm = build_frontmatter(path.name, suffix.lstrip("."))

        if suffix == ".docx":
            body, title = convert_docx(path)
            extra = ""
        elif suffix == ".pdf":
            body, title, pages, chars = convert_pdf(path)
            if _is_scan_candidate(chars, pages):
                SCAN_FILES.append(
                    {
                        "file": str(rel).replace("\\", "/"),
                        "pages": pages,
                        "chars": chars,
                        "reason": f"平均每页 {chars / max(pages, 1):.1f} 字，疑似扫描件",
                    }
                )
                STATS["scan"] += 1
                warn(f"疑似扫描件，已跳过：{rel}（{pages} 页，有效字符 {chars}）")
                return
            extra = f"\n> 来源 PDF 共 {pages} 页\n"
        else:
            body, title = convert_excel(path)
            extra = ""

        if not body.strip():
            raise ValueError("未提取到有效内容")

        target = out_root / rel.parent / f"{sanitize_filename(path.stem)}.md"
        if str(target).lower() in USED_TARGETS:  # 同名不同类型文件，加后缀避免覆盖
            target = target.with_name(f"{target.stem}_{suffix.lstrip('.')}{target.suffix}")
        USED_TARGETS.add(str(target).lower())
        write_markdown(target, fm, f"{body}{extra}", title)
        STATS["success"] += 1
        DONE_FILES.append(str(target.relative_to(out_root)).replace("\\", "/"))
        log(f"[成功] {rel}  ->  {target.relative_to(out_root)}")
    except Exception as exc:  # noqa: BLE001
        STATS["skipped"] += 1
        SKIPPED_FILES.append((str(rel).replace("\\", "/"), str(exc)))
        warn(f"处理失败，已跳过：{rel} -> {exc}")
        if os.environ.get("CLEAN_DOCS_DEBUG") == "1":
            traceback.print_exc()


def main() -> int:
    parser = argparse.ArgumentParser(description="知识库原始文档批量清洗为 Markdown")
    base = Path(__file__).resolve().parent
    parser.add_argument("--raw", default=str(base / RAW_DIR_NAME), help="原始文件目录")
    parser.add_argument("--out", default=str(base / OUT_DIR_NAME), help="输出目录")
    args = parser.parse_args()

    raw_root = Path(args.raw).resolve()
    out_root = Path(args.out).resolve()

    if not raw_root.is_dir():
        log(f"[错误] 原始目录不存在：{raw_root}")
        return 1

    out_root.mkdir(parents=True, exist_ok=True)

    files = sorted(
        p
        for p in raw_root.rglob("*")
        if p.is_file() and not p.name.startswith("~$")
    )
    log(f"原始目录：{raw_root}")
    log(f"输出目录：{out_root}")
    log(f"待处理文件：{len(files)} 个")
    log("-" * 72)

    for path in files:
        suffix = path.suffix.lower()
        if suffix in LEGACY_EXTS:
            STATS["skipped"] += 1
            SKIPPED_FILES.append(
                (str(path.relative_to(raw_root)).replace("\\", "/"), LEGACY_EXTS[suffix])
            )
            warn(f"暂不支持：{path.name}（{LEGACY_EXTS[suffix]}）")
            continue
        if suffix not in SUPPORTED_EXTS:
            warn(f"忽略非目标类型文件：{path.name}")
            continue
        process_file(path, out_root, raw_root)

    # 扫描件待办清单
    todo_path = out_root / SCAN_TODO_NAME
    if SCAN_FILES:
        lines = [
            "# 疑似扫描件清单（需人工 OCR 或重新导出）",
            "",
            f"# 生成时间：{_dt.datetime.now():%Y-%m-%d %H:%M:%S}",
            "",
        ]
        for item in SCAN_FILES:
            lines.append(
                f"- {item['file']} | 页数 {item['pages']} | 有效字符 {item['chars']} | {item['reason']}"
            )
        todo_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        log(f"\n扫描件清单已写入：{todo_path}")
    elif todo_path.exists():
        todo_path.unlink()

    log("-" * 72)
    log(f"成功：{STATS['success']} | 跳过：{STATS['skipped']} | 扫描件：{STATS['scan']}")
    if SKIPPED_FILES:
        log("跳过明细：")
        for name, reason in SKIPPED_FILES:
            log(f"  - {name}：{reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
