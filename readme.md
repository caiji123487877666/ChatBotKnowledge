1.数据预处理（数据清洗、盘点）
2.

---

# 客服知识库：从原始文档到可检索向量库

把客服制度类文档（Word / PDF / Excel）清洗成结构化 Markdown，按标题树切成检索块，
用本地 embedding 模型向量化后写入 Chroma，并提供「向量 + 关键词」混合检索。
全流程本地运行，文档不出内网。

## 整体架构

```
01-原始文件（.docx / .pdf / .xlsx / .xls）
        │
        │  clean_docs.py        结构化清洗：标题层级、表格、伪列表
        ▼
02-清洗后（.md）                  ← 可读的人工验收层，也是结构载体
        │
        │  chunk_docs.py        标题树切块 + 父子双层 + 表格/步骤原子化
        ▼
03-切块（chunks.jsonl / parents.jsonl）
        │
        │  embed_docs.py        本地 bge 向量化，幂等增量写入
        ▼
04-向量库（Chroma）
        │
        │  query_docs.py        向量召回 + BM25 召回 + RRF 融合
        ▼
检索结果（叶子块命中 + 章级父块回捞）
```

## 目录结构

| 路径 | 说明 |
| --- | --- |
| `01-原始文件/` | 原始文档，当前 4 份客服制度 docx |
| `02-清洗后/` | 清洗产物，一份文档对应一个 md |
| `03-切块/` | `chunks.jsonl`（叶子块）、`parents.jsonl`（章级父块）、`chunk_report.md`（统计） |
| `04-向量库/` | Chroma 持久化目录，按模型名分 collection（构建产物，不入库） |
| `clean_docs.py` | 原始文档 → 结构化 Markdown |
| `chunk_docs.py` | Markdown → 检索块 |
| `embed_docs.py` | 检索块 → 向量库 |
| `query_docs.py` | 混合检索入口 |
| `eval_docs.py` | 批量评测：Recall@k / MRR |
| `eval_questions.jsonl` | 评测题库，26 题 |
| `search_server.py` | 检索 HTTP 服务，供其他项目调用 |
| `kb_client.py` | 客户端，复制到对方项目即可用 |
| `example_customer_service.py` | 智能客服接入示例（含相关性门槛与转人工） |
| `example_external_client.py` | 直连 Chroma 的示例（需自行装依赖） |
| `_fetch_model.py` | 从 ModelScope 拉取本地模型权重 |
| `_verify.py` | 切块质量抽查（元信息、类型分布、异常块） |
| `.models/` | 本地模型权重，离线加载，不访问网络（390MB，不入库） |
| `.venv/` | 项目内虚拟环境（1.2GB，不入库） |

## 各阶段实现

### 一、清洗：clean_docs.py

支持 `.docx` / `.pdf` / `.xlsx` / `.xls`，统一输出带层级的 Markdown。结构与坑主要集中在 docx，
下面三条是必须处理的：

**1. 标题撞级。** docx 的 `Title` 样式和 `Heading 1` 都映射到 H1，导致「文档标题」和「第一章」同级，
三级树塌陷成两级。处理：`Heading N` 降一级映射为 `H(N+1)`，`outlineLvl` 同理偏移，文档标题独占 H1。

**2. 表格丢失。** `python-docx` 的 `doc.paragraphs` 不包含表格，表格在独立的 `doc.tables` 里。
若只遍历段落会静默丢失全部表格内容（实测丢掉 32% 正文和 100% 表格）。
处理：按文档内的原始顺序合并两个流，表格转 Markdown 并保留表头与对齐行。

**3. 编号步骤被打散。** Word 里手工编号的 `1. 2. 3.` 每项是独立段落，中间夹空行，
切开后会变成互不相关的碎片。处理：`merge_numbered_blocks()` 识别连续编号并从 1 起递增聚合，
跳号即断链；聚合后补 `- ` 前缀，避免 Markdown 渲染器把 `**1.**` 挤成一行。

### 二、切块：chunk_docs.py

按标题树切，不做固定字数切分。核心规则：

- **叶子块**：最深的有内容节点，正文顶部注入 `# 文档 > 章 > 节` 前缀，保证脱离上下文后仍自包含。
- **原子块**：表格与聚合后的步骤列表不可再切；表标题（`**表 3-1 ...**`）与表格绑定为同一块。
- **父块**：每章生成一份全文快照，叶子块通过 `parent_id` 指回，检索命中后回捞给模型。
- **短节点下传**：中间节点直属内容不足 40 字时并入第一个子节点，避免产生无上下文碎块。
- **chunk_id 用内容 hash**：`sha1(标题路径 + 正文)[:16]`，文档改版后未变的段落 id 不变，支撑增量向量化。

几个实现细节值得注意：

- **根节点归一化**：清洗产物的契约是「文档标题独占 H1」，若根下只有一个 H1，它就是文档标题本身，
  需上提为根。否则章会挂在它下面，`heading_path` 里文档名重复、父块退化到文档级（曾导致父块只剩 4 个）。
- **类型判定按行数而非首行**：表标题绑定后块首行是 `**表 X**` 而不是 `|`，若按首行判断会把所有表格
  误判成 text（曾导致 `table: 0`）。改为「含两行以上表格行即为 table」。
- **超长表格按行分片**：每片重复「表标题 + 表头 + 分隔行」，保证分片后仍可独立理解。

当前结果：4 份文档切成 60 个叶子块、29 个父块；平均 184 字，最小 62，最大 385；
类型分布 text 18 / table 21 / list 21；无碎块。

### 三、向量化：embed_docs.py

三个后端，同一入口切换：

| 后端 | 用途 | 说明 |
| --- | --- | --- |
| `--backend local` | 生产（受控文件） | 本地 sentence-transformers 推理，数据不出内网 |
| `--backend api` | 生产（云端） | OpenAI 兼容接口，改 base_url 与 model 即换供应商 |
| `--offline` | 仅验证管道 | 字符 n-gram 哈希向量，无语义能力，禁止上生产 |

关键机制：

- **collection 名由模型名推导**（`kb_docs_<model_slug>`）：切换模型自动落到新库，
  杜绝新旧向量混在同一索引里导致检索质量静默下降。
- **幂等写入**：以 `existing = coll.get(include=[])` 取已有 id，只处理新增块，重跑 0 待处理。
- **prune 清理**：文档删除或改版后，库中残留的旧块会被真删，防止过期的赔付标准仍被召回。
- **失败重试**：API 后端指数退避；不支持 `dimensions` 维度参数时自动降级为模型原生维度。
- **元数据展平**：`doc_id` / `doc_version` / `effective_date` / `department` / `parent_id` 等均为标量，
  作为生产环境的版本过滤与权限过滤依据。

模型加载优先使用 `.models/` 下的离线目录，其次才回退到仓库 id。

### 四、检索：query_docs.py

默认 `--mode hybrid`：向量召回 + BM25 召回 + RRF 融合。

**为什么不能只用向量**：客服制度里大量查询是「某环节的时限/金额是多少」，答案藏在表格某一行。
整块编码后单行信号被其余行稀释。实测「投诉处理结论时限是多久」，目标块只排到第 5，top3 拿不到答案。
补救措施实测无效：bge 查询指令前缀（rank 5→4）、表格行扁平化（余弦 0.6147→0.6152，rank 反降到 8）。

**BM25 的实现选择**：中文按字符 bigram 切分，不依赖分词器，且能让「投诉处理结论」这类术语保留完整信号。
在 metadata 过滤后的候选子集上打分，保证过滤口径与向量侧一致。

**RRF 融合**：只看名次不看分值，免去两路分数量纲不一致的调参。`k=60`。

### 五、对外服务：search_server.py

别的项目要复用这套检索，**不要**让它在自己进程里 import 本项目代码——那要求对方装 torch +
sentence-transformers（约 1.3GB），且每次新起进程都要重新加载 400MB 权重，单次查询多花数秒。
改成常驻服务后，模型与索引只加载一次，实测单次请求 60–120ms。

```powershell
.\.venv\Scripts\python.exe search_server.py                  # 127.0.0.1:8765，仅本机
.\.venv\Scripts\python.exe search_server.py --port 9000
.\.venv\Scripts\python.exe search_server.py --host 0.0.0.0    # 允许局域网访问
```

端口被占用会自动顺延（8765 → 8766 ...，最多试 10 个），并把实际端口写入 `.server_port`：

```
端口 8765 已被占用，尝试下一个
服务已启动：http://127.0.0.1:8766
```

`kb_client.py` 启动时读 `.server_port`，所以换端口不需要改客户端代码。跨项目读不到该文件时，用环境变量指定：

```powershell
$env:KB_BASE_URL = "http://127.0.0.1:8766"
```

判断端口冲突不能靠 `bind()` 是否报错：Windows 下 `SO_REUSEADDR` 允许两个进程绑定同一端口且不抛异常，
服务会“启动成功”但流量归属随机，反而比直接报错更难查。这里改为先 `connect` 探测是否有人在监听。

| 接口 | 说明 |
| --- | --- |
| `GET /health` | 返回 collection 名、向量数、块数 |
| `GET /search?q=...&topk=3&mode=hybrid&type=table&doc=01_&parent=1` | 检索 |
| `POST /search` | 同上，参数放 JSON body |

调用方只需要标准库，把 [kb_client.py](kb_client.py) 复制过去，或者直接用它：

```python
import json, urllib.parse, urllib.request

def search(q, topk=3, mode="hybrid"):
    url = "http://127.0.0.1:8765/search?" + urllib.parse.urlencode(
        {"q": q, "topk": topk, "mode": mode})
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))

hits = search("投诉处理结论时限是多久")["results"]
```

`parent=1` 时每条结果多带 `parent_text`（章级全文），适合直接拼进大模型的 prompt。

`results` 每项的字段：

| 字段 | 说明 |
| --- | --- |
| `rank` | 最终名次 |
| `similarity` | 余弦相似度，唯一适合做相关性门槛的字段；`bm25` 模式下为 null |
| `score` | 融合分（RRF），只用于排序，跨查询不可比，不要当置信度 |
| `vec_rank` / `bm_rank` | 在向量路 / BM25 路各自的名次，能看出是谁把它捞上来的 |
| `path` | `文档 > 章 > 节` 完整路径 |
| `text` | 叶子块原文（带标题前缀） |
| `parent_text` | 仅 `parent=1` 时返回，章级全文 |
| `content_type` | text / table / list |
| `char_count` / `source_file` / `chunk_id` / `parent_id` | 溯源与调试用 |

三条约束，错一条结果就是噪音：

- **服务端与建库时必须用同一个模型**。换掉 embedding 模型，向量空间不同，检索结果无效。
- **不要并发写库**。`search_server.py` 只读；写入统一由 `embed_docs.py` 完成，多进程同时写 sqlite 会锁库。
- **默认只监听 127.0.0.1**。这套接口没有鉴权，改 `0.0.0.0` 前先确认网络边界。

若对方确实想直连 Chroma 而不走服务，参考 `example_external_client.py`。代价是只得到纯向量检索，
没有 BM25 融合——同一句「投诉处理结论时限是多久」，直连库只能排到第 5，走服务是第 1。

### 六、接入智能客服

完整示例见 `example_customer_service.py`，流程：

```
用户消息 → 检索 → 相关性门槛 → 拼 prompt → 调大模型 → 回复
                       ↓ 低于门槛
                    转人工
```

客服项目只需三步：把 `kb_client.py` 复制过去；把示例里的 `answer()` 拿过去；把 `call_llm()` 换成自己的模型调用。

**为什么不能只靠检索**：命中不等于答对。实测「最多能赔客户多少钱」，首条是「服务态度红线」，
相似度 0.553，看起来像命中，实际与问题无关。客服场景下让模型顺着错资料编答案，比转人工代价大得多，
所以必须在检索和生成之间加一道判断。

单靠相似度阈值只能挡住部分问题（5 条样本实测）：

| 情况 | 首条相似度 | 阈值 0.56 下行为 |
| --- | --- | --- |
| 无关问题「今天天气怎么样」 | 0.337 | 转人工 |
| 库里无答案「发票怎么开」 | 0.439 | 转人工 |
| 首条是错块「最多能赔客户多少钱」 | 0.553 | 转人工 |
| 首条即答案「投诉时限」 | 0.633 | 放行 |
| 首条即答案「七日无理由」 | 0.657 | 放行 |

0.56 是 5 条样本上的保守校准值，离正确答案只有 0.07 余量，上线前必须用真实会话重调。
因此在 `SYSTEM_PROMPT` 里还有第二道闸：要求模型先判断资料是否真的回答了问题，沾边但不给答案的也算不能答。

真正解决「用词差距大导致召回不上」要靠 query rewriting（把「最多能赔多少」改写成「赔付标准 补偿上限」）
或 cross-encoder 重排，两者都还没做。

## 运行方式

首次准备（约 400MB 权重，走 ModelScope 国内 CDN）：

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m ensurepip --upgrade      # 部分环境新建 venv 不带 pip
.\.venv\Scripts\python.exe -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple `
    sentence-transformers==3.3.1 transformers==4.45.2 torch chromadb truststore openai
.\.venv\Scripts\python.exe _fetch_model.py
```

`torch` 在 Windows 上由 PyPI 分发的即 CPU 版本，本地推理不需要 CUDA。
`openai` 仅 `--backend api` 时需要，纯本地部署可省。

日常跑全链路：

```powershell
.\.venv\Scripts\python.exe clean_docs.py      # 01 → 02
.\.venv\Scripts\python.exe chunk_docs.py      # 02 → 03
.\.venv\Scripts\python.exe embed_docs.py --backend local   # 03 → 04，增量
.\.venv\Scripts\python.exe query_docs.py "投诉处理结论时限是多久" --backend local
.\.venv\Scripts\python.exe search_server.py            # 常驻服务，供其他项目调用
```

检索参数：

```powershell
query_docs.py "查询" --backend local
    --topk 5            返回条数
    --mode hybrid       默认，向量 + BM25 融合
    --mode vector       纯向量
    --mode bm25         纯词项，适合精确术语
    --type table        按块类型过滤
    --doc 03_          按源文件过滤
    --parent            额外输出章级父块全文
```

觉得每次带 `--backend local` 麻烦，可固化一次（本项目专用变量）：

```powershell
[Environment]::SetEnvironmentVariable("KB_EMBED_BACKEND", "local", "User")
```

## 环境与依赖

| 组件 | 版本 | 说明 |
| --- | --- | --- |
| Python | 3.12 | |
| sentence-transformers | 3.3.1 | 未用 6.x：它强制 transformers>=5，而 5.x 与 bge 的 XLM-R processor 不兼容 |
| transformers | 4.45.2 | 与 bge 系列验证过的组合 |
| torch | 2.15.0 | PyPI 在 Windows 分发的即 CPU 版，本地推理不需要 CUDA |
| chromadb | 1.5.9 | HNSW，`hnsw:space=cosine` |
| truststore | 0.10.5 | 企业 SSL 拦截环境下用系统根证书替代 certifi |

## 两个网络问题（复现时必看）

**1. SSL 证书校验失败。** 企业网络做了 SSL 拦截，根证书只在 Windows 系统存储里，
而 hf-hub 默认用 certifi 内置证书链。解决：`truststore.inject_into_ssl()`。

**2. hf-mirror 下不了权重。** `pytorch_model.bin` 会被 302 到 `cas-bridge.xethub.hf.co`，
该域名国内不可达，重试 5 次全超时。解决：`_fetch_model.py` 从 ModelScope 拉取到 `.models/`，
加载时传本地路径，彻底绕开 hf-hub 网络层。这也是生产环境更可控的做法。

## 如何测试检索

### 单条手测

```powershell
query_docs.py "投诉处理结论时限是多久" --backend local
query_docs.py "退货流程" --backend local --mode bm25 --type table
```

看三件事：命中的章节路径对不对、`vec#` 与 `bm25#` 两路各自排第几、块内容能否直接回答问题。

### 批量评测

`eval_docs.py` 读 `eval_questions.jsonl`，逐题跑检索并统计 Recall@k 与 MRR。题库两种题型：

```json
{"id": "q01", "q": "投诉处理结论时限是多久", "topic": "投诉处理结论", "answer": "48 小时"}
{"id": "c01", "q": "东西买回来不想要了能退吗", "chapter": "七日无理由退货"}
```

- **answer 型**：块正文同时含 topic 与 answer 才算命中，适合有明确答案值的题。
- **chapter 型**：块标题路径含 chapter 即命中，适合口语化、无唯一答案表述的题。

两种题型缺一不可：只出 answer 型（照抄文档术语）会系统性偏爱 BM25，测不出口语查询的真实表现。

```powershell
.\.venv\Scripts\python.exe eval_docs.py --backend local              # 混合检索（默认）
.\.venv\Scripts\python.exe eval_docs.py --backend local --mode vector # 纯向量
.\.venv\Scripts\python.exe eval_docs.py --backend local --mode bm25   # 纯词项
.\.venv\Scripts\python.exe eval_docs.py --backend local --verbose     # 逐题看名次
```

脚本会先做题目自检：期望结果在切块里找不到的题会被点名，避免把出题错误算成检索失败。
判定时抹平空白差异，因为文档里既有 `≤100元` 也有 `≤48 小时`。

### 现有基线（26 题）

| 模式 | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR |
| --- | --- | --- | --- | --- | --- |
| hybrid | 0.846 | 0.962 | 0.962 | 1.000 | 0.901 |
| vector | 0.846 | 0.923 | 1.000 | 1.000 | 0.900 |
| bm25 | 0.769 | 0.885 | 0.885 | 0.923 | 0.833 |

怎么看这份数据：

- **BM25 单独用不可靠**。18 道术语型题它 100% 命中；补上 8 道口语题后 Recall@1 掉到 0.769，
  「东西买回来不想要了能退吗」「最多能赔客户多少钱」在 top10 里都找不到。
  只看术语题会得出「BM25 比向量好」的错误结论。
- **hybrid 与 vector 持平**。差 1 题（3.8%），26 题样本不足以区分。hybrid 的价值是稳定性：
  术语题有 BM25 兜底，口语题有向量兜底，不押注单一路径。
- **明确短板**。「最多能赔客户多少钱」只排到第 10，口语问法与文档用词（赔付标准、补偿）差距太大，
  是后续加重排最该针对的类型。

题库只有 26 题，任何 1 题的波动就是 3.8 个百分点。要支撑「A 比 B 好」的结论，题库需扩到 50–100 题。

## 已知限制与待办

- **评测基线还太薄**：现有 26 题只够做回归检查，不足以支撑「A 方案比 B 方案好」的结论
  （1 题就是 3.8 个百分点）。应扩到 50–100 题，并覆盖同义问法、多轮改写、跨文档跳转。
- **无权限过滤**：文档标注「受控文件，未经书面同意不得外传」，但检索层尚未按部门/角色过滤，
  任何人查到的结果一样。
- **未做重排**：混合召回后没有 cross-encoder 重排，topk 较大时精度会下降。
- **离线验证库待清理**：`04-向量库` 中 `kb_docs_offline_ngram512` 是管道验证产物（字符哈希向量，无语义），
  确认后应删除，避免误查。
- **规模上限**：Chroma 适合千级文档；再往上建议迁移到 Qdrant 或 Milvus。
- **可清理的运行时缓存**：`.tmp/`（torchinductor 编译缓存）、`__pycache__/`，可随时清理。
  （早期 bge-m3 下载失败留下的 `.hf/` 已清理，释放 2.5GB。）
