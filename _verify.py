# -*- coding: utf-8 -*-
"""切块质量抽查。"""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8")

rows = [json.loads(l) for l in open("03-切块/chunks.jsonl", encoding="utf-8")]
pars = [json.loads(l) for l in open("03-切块/parents.jsonl", encoding="utf-8")]

print(f"叶子块 {len(rows)}  父块 {len(pars)}")
print("\n[文档元信息提取]")
seen = {}
for r in rows:
    seen.setdefault(r["source_file"], (r["doc_id"], r["doc_version"], r["effective_date"]))
for k, v in seen.items():
    print(f"   {k} -> {v[0]} / {v[1]} / 生效 {v[2]}")

print("\n[类型分布]")
for t in ("text", "table", "list"):
    print(f"   {t}: {sum(1 for r in rows if r['content_type'] == t)}")

bad_path = [r for r in rows if len(set(r["heading_path"])) != len(r["heading_path"])]
dup_title = [r for r in rows if r["heading_path"] and r["heading_path"][0] == r["doc_title"]]
no_parent = [r for r in rows if r["parent_id"] not in {p["parent_id"] for p in pars}]
empty = [r for r in rows if r["char_count"] < 40]
tbl_broken = [
    r for r in rows
    if r["content_type"] == "table" and "| --- |" not in r["text"] and "| ---" not in r["text"]
]
print(f"\n[完整性] 路径重复 {len(bad_path)} | 文档名混入path {len(dup_title)} | "
      f"父块缺失 {len(no_parent)} | 碎块 {len(empty)} | 表格缺分隔行 {len(tbl_broken)}")

print("\n[抽样 6 块]")
for r in rows[:2] + [x for x in rows if x["content_type"] == "table"][:2] + \
        [x for x in rows if x["content_type"] == "list"][:2]:
    print(f"   {r['chunk_id']} [{'/'.join(r['heading_path']) or r['doc_title']}] "
          f"{r['content_type']} {r['char_count']}字 rows={r['row_count']}x{r['col_count']}")
    print("      " + r["text"].splitlines()[0])

print("\n[最长块头部预览]")
mx = max(rows, key=lambda r: r["char_count"])
print(f"   {mx['char_count']}字 | {'/'.join(mx['heading_path'])}")
print("   " + mx["text"][:260].replace("\n", "\n   "))
