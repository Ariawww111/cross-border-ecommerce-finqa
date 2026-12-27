# 跨境电商上市公司财报问答知识库 — 技术方案文档

> **版本**：v0.2（MVP 定稿）  
> **状态**：已评审确认  
> **运行环境基准**：Windows / Python 3.12+（通过 `uv` 管理虚拟环境与依赖）

---

## 1. 总体架构与数据流

系统拆分为**离线建库流水线**与**在线问答服务**两条主链路，并通过统一的评测 runner 衔接 10 题评测闭环。语料覆盖 10 家公司最新一期年报 + 最新一期半年报（共 20 份 PDF）。

```mermaid
flowchart LR
    subgraph Offline["离线建库流水线 (Offline Pipeline)"]
        A["巨潮资讯 cninfo.com.cn<br/>年报 + 半年报 (20 份)"] --> B["1. 财报下载器<br/>downloader.py"]
        B --> C["data/pdfs/*.pdf<br/>+ manifest.json"]
        C --> D["2. PDF解析与表格还原<br/>PyMuPDF + pdfplumber"]
        D --> E["3. 元数据切块器<br/>公司/标签/报告类型/章节/页码"]
        E --> F["4. 索引构建器<br/>百炼 Embedding + jieba BM25"]
        F --> G[("本地持久化索引<br/>SQLite + NumPy + BM25")]
    end

    subgraph Online["在线问答链路 (Online QA)"]
        U["分栏 Web 前端<br/>标签快选 + 报告类型筛选"] --> API["FastAPI 服务<br/>POST /api/qa"]
        API --> R["查询路由<br/>公司/模式标签/报告类型识别"]
        R --> H["混合检索器<br/>Vector + BM25 + RRF<br/>+ 均衡配额 + 可选 Rerank"]
        G --> H
        H --> LLM["阿里云百炼 qwen3.8-flash<br/>强制带 [编号] 出处生成"]
        LLM --> API
        API --> U
    end

    subgraph Eval["评测闭环 (Evaluation)"]
        Q["10 道评测题 JSON"] --> Runner["eval_runner.py"]
        Runner --> H
        Runner --> LLM
        Runner --> Out["逐题明细 + 按标签分层一页结论"]
    end
```

---

## 2. 技术栈选型与理由

| 层级 | 选型 | 选型理由 |
| :--- | :--- | :--- |
| **语言与包管理** | Python + `uv` | 本机已具备 `uv` 与 Python 环境；`uv` 可锁定兼容 Python 版本与依赖锁文件，避免跨版本二进制轮子冲突。 |
| **财报抓取** | `httpx` | 直接请求巨潮资讯公告检索接口获取 10 家公司最新年报与半年报 PDF（共 20 份），支持断点续传、重试与本地文件回退。 |
| **PDF 解析与表格还原** | `PyMuPDF (fitz)` + `pdfplumber` | A 股年报/半年报为原生电子版 PDF；`PyMuPDF` 提取目录与正文极快，`pdfplumber` 对带框线财务表行列还原准确；纯本地零费用、规则可控易测。 |
| **元数据与文本存储** | `SQLite`（Python 内置） | 零部署、支持按公司、模式标签、报告类型（`annual` / `semi_annual`）、章节精准 SQL 过滤与随机读取 chunk 原文。 |
| **向量索引** | `NumPy`（L2 归一化矩阵 + 矩阵点积） | 20 份报告约 25,000~35,000 个 chunk；1024 维 float32 矩阵约 100~140MB 内存，全量精确余弦检索耗时 <20ms，彻底避开 Windows 下重型向量库编译与兼容坑。 |
| **关键词索引** | `jieba` + `rank_bm25`（BM25Okapi） | 中文分词辅以财报/跨境电商自定义词典（如“归母净利润”“亚马逊”“海外仓”“半年报”“毛利率”），对财务科目、数字、公司名命中极稳。 |
| **模型调用（默认阿里云百炼）** | `openai` Python SDK + DashScope 原生异步接口 | 离线批量建库采用阿里云百炼 `text-embedding-async-v2`（1536 维，配合临时 OSS 上传与本地断点缓存），在线查询配对同向量空间同步接口 `text-embedding-v2`，问答生成默认 `qwen3.8-flash`。 |
| **Web 服务与前端** | `FastAPI` + `Uvicorn` + 原生分栏单页（HTML/CSS/JS + Marked.js） | 无重型前端构建负担，样式、标签快选、报告类型筛选与 `[1]` 角标联动高亮交互完全可控，单条命令启动，API 易于自动化测试。 |
| **测试框架** | `pytest` + `FastAPI TestClient` | 覆盖配置/模式标签、解析器、表格还原、切块、BM25/向量/RRF 融合、公司/报告类型路由、API 契约与端到端 Mock 问答测试。 |

---

## 3. 目录结构规划

```text
跨境电商上市公司财报问答知识库/
├── AGENTS.md                       # 工程规范（测试 + commit 约束）
├── pyproject.toml                  # 依赖与 pytest 配置
├── .env.example                    # 阿里云百炼默认配置模板（LLM / Embedding / Rerank）
├── .gitignore                      # 忽略 .env、大体积 PDF、索引缓存等
├── README.md                       # 快速启动、建库与复现指南
├── docs/
│   ├── PRD.md                      # 产品设计文档
│   ├── TECH_DESIGN.md              # 技术方案文档（本文件）
│   ├── EVAL_SUMMARY.md             # 交付物：按题型与模式标签分层的一页纸结论
│   └── screenshots/                # 交付物：问答页面截图
├── src/
│   └── finqa/
│       ├── __init__.py
│       ├── config.py               # .env 与 10 家公司/模式标签/别名配置清单
│       ├── models.py               # Pydantic 数据模型（Company/Report/Chunk/Query/Citation 等）
│       ├── ingest/
│       │   ├── cninfo.py           # 巨潮资讯年报 + 半年报检索与下载脚本
│       │   ├── pdf_parser.py       # PyMuPDF + pdfplumber 正文/表格提取与跨页拼接
│       │   └── chunker.py          # 章节/页码/报告类型感知切块与表格整块/分片策略
│       ├── index/
│       │   ├── store.py            # SQLite 元数据存储 + NumPy 向量矩阵读写
│       │   ├── bm25_index.py       # jieba 分词（含财报词典）+ BM25 索引
│       │   ├── embedder.py         # 阿里云百炼批量 Embedding 客户端（batch<=10、限流重试、断点缓存）
│       │   └── builder.py          # 离线建库编排入口
│       ├── rag/
│       │   ├── router.py           # 公司名、模式标签、报告类型（年报/半年报）识别与模式判定
│       │   ├── retriever.py        # Vector + BM25 + RRF + 均衡配额 + 可选 Rerank
│       │   ├── prompts.py          # 严格引用溯源与报告期口径区分 Prompt
│       │   └── qa_engine.py        # 问答主链路（检索 -> 生成 -> 引用校验）
│       ├── web/
│       │   ├── app.py              # FastAPI 应用与路由定义
│       │   └── static/             # 分栏单页前端（index.html / styles.css / app.js）
│       └── eval/
│           ├── questions.json      # 10 道评测题库（含业务模式与全景标记）
│           └── runner.py           # 评测跑批与 Markdown/JSON 明细导出
├── scripts/
│   ├── download_reports.py         # CLI：下载 20 份财报（10 年报 + 10 半年报）
│   ├── build_index.py              # CLI：解析 PDF 并构建混合索引
│   └── run_eval.py                 # CLI：执行 10 题评测
├── data/                           # （默认 .gitignore 大文件）
│   ├── pdfs/                       # 20 份财报 PDF + manifest.json
│   ├── parsed/                     # 中间解析 JSONL（方便调试解析与抽样验收）
│   ├── index/                      # chunks.db + embeddings.npy + bm25.pkl
│   └── eval_outputs/               # 评测原始日志与逐题归因表
└── tests/                          # 单元测试与集成测试
```

---

## 4. 核心模块详细设计

### 4.1 财报采集模块（`ingest/cninfo.py`）
1. **双报告类型抓取**：调用巨潮资讯公开查询接口（`http://www.cninfo.com.cn/new/hisAnnouncement/query`），按股票代码 + 深交所板块（`szse`）分别查询两类公告：
   - 年度报告全文：`category_ndbg_szsh` → `report_type="annual"`
   - 半年度报告全文：`category_bndbg_szsh` → `report_type="semi_annual"`
2. **精准过滤规则**：
   - 年报优先选取标题匹配 `YYYY年年度报告`（或含“全文”）的最新一期；半年报优先选取标题匹配 `YYYY年半年度报告` 的最新一期；
   - 排除包含 `摘要`、`英文`、`更正`、`修订`、`补充`、`提示性`、`取消`、`已取消` 的非正文公告（若最新全文为“更新后/修订版”则按最新披露时间择优并记录）。
3. **本地容错与清单**：
   - 下载完成后写入 `data/pdfs/manifest.json`（含 `company`, `stock_code`, `business_model`, `report_type`, `report_year`, `report_period`, `title`, `announcement_time`, `source_url`, `file_path`, `sha256`）；
   - 文件命名统一为 `{stock_code}_{company}_{report_year}_{report_type}.pdf`（例如 `300866_安克创新_2025_annual.pdf`、`300866_安克创新_2026_semi_annual.pdf`）；
   - 支持 `--local-dir` 扫描本地手动放入的 PDF，若个别接口受限可用内置浏览器下载至 `data/pdfs/` 无缝接续。

### 4.2 PDF 解析、表格按行列还原与切块（`ingest/pdf_parser.py` & `chunker.py`）
按页执行结构化解析：
1. **章节识别（Section Tracker）**：读取 PDF 内置书签（`doc.get_toc()`）并叠加 A 股年报/半年报标准正则（如 `^第[一二三四五六七八九十]+节\s+.+`、`^[一二三四五六七八九十]+、.+`）逐页维护当前 `section` 与 `subsection`。
2. **页眉页脚剔除**：结合页面顶部/底部 y 坐标阈值（顶部 7%、底部 7%）与页眉/页码正则过滤干扰行。
3. **表格按行列还原与正文去重**：
   - 使用 `pdfplumber` 提取每页表格网格及包围盒（`bbox`），清理单元格异常软换行并转换为标准 **Markdown 表格**；
   - 正文提取时剔除落在表格 `bbox` 内的文字，避免重复提取。
4. **跨页续表拼接**：相邻页首尾连续表格且列数一致时自动合并，去重重复表头，保留跨页范围 `page_start ~ page_end`。
5. **切块策略（Chunking）**：
   - **正文块（`chunk_type="text"`）**：按段落/二级标题聚合，目标长度 **600~800 字**，相邻块 **100 字 overlap**，不跨一级章节。
   - **表格块（`chunk_type="table"`）**：≤1500 字整表保留，顶部注入上下文头（含**金额单位说明行**如“单位：元”与报告期）；超长表按行分片并在每个分片自动重复表头与单位行。

#### 核心 Chunk 数据模型
```json
{
  "chunk_id": "300866_2026_semi_annual_p008_c002",
  "company": "安克创新",
  "stock_code": "300866",
  "business_model": "自有品牌",
  "report_type": "semi_annual",
  "report_year": 2026,
  "report_period": "2026半年报",
  "report_title": "安克创新2026年半年度报告",
  "section": "第三节 管理层讨论与分析",
  "subsection": "二、主要财务数据",
  "page_start": 8,
  "page_end": 8,
  "chunk_type": "table",
  "content": "单位：元\n| 项目 | 本报告期 | 上年同期 | 本报告期比上年同期增减 |\n| --- | --- | --- | --- |\n...",
  "char_count": 685
}
```

### 4.3 混合索引、报告类型与模式标签检索（`index/` & `rag/router.py`, `retriever.py`）
1. **向量索引（百炼 `text-embedding-v4`）**：
   - 拼接 `f"{company}({business_model}) {report_period} {section}\n{content}"` 调用百炼 Embedding API（维度默认 `1024`）；
   - **严格遵守百炼兼容接口单次请求限制**：`EMBEDDING_BATCH_SIZE=10`（上限 10 条/请求），支持指数退避重试与按 `chunk_id` 断点缓存至本地，避免重复计费。
2. **BM25 索引**：
   - 加载 `jieba` 并注入财报/跨境电商自定义词典（10 家公司全称/简称、4 类模式标签、年报/半年报关键词、财务指标名与跨境平台名），构建 `BM25Okapi` 索引。
3. **三维度查询路由（`router.py`）**：
   - **维度 A — 公司 / 模式标签识别**：
     - 优先级 1：前端手动勾选的公司列表或模式标签；
     - 优先级 2：自动识别问句中的公司简称/别名/代码（如“安克”→“安克创新”，“中国制造网”→“焦点科技”）；
     - 优先级 3：识别问句中的**业务模式标签**（如“自有品牌”→ `[安克创新, 赛维时代, 致欧科技, 巨星科技]`，“平台型卖家”→ `[华凯易佰, 跨境通, 吉宏股份]`，“服务型/海外仓/物流”→ `[乐歌股份, 三态股份]`，“B2B 平台”→ `[焦点科技]`）。
   - **维度 B — 报告类型识别（防年报/半年报串台）**：
     - 优先级 1：前端手动选择报告类型（`all` / `annual` / `semi_annual`）；
     - 优先级 2：自动识别问句关键词：含 `半年报 / 中报 / 上半年 / 半年度 / H1 / 最新进展` → 过滤 `semi_annual`；含 `年报 / 年度报告 / 全年` → 过滤 `annual`；未指明或同时提及两者 → `all`（双期同检并由 Prompt 显式区分口径）。
   - **维度 C — 召回配额模式**：
     - 单公司（`single_company`）：过滤该公司，取 Top-K（默认 `top_k=8`）；
     - 多公司或按模式标签对比（`multi_company`）：按目标公司集合均衡配额（每家 `per_company_k=3~4`）；
     - 全行业全景（`panoramic`）：命中“全部/这10家/行业/排名/横向对比”或未指定公司与标签时，对全部 10 家公司均衡召回（每家 `per_company_k=2`，共约 20 块）。
4. **RRF 混合融合与可选 Rerank**：
   - 向量 Top-M 与 BM25 Top-M 按 RRF 融合（$k=60$）；若配置可选 Rerank 接口且前端开启开关，则二次精排；保留 `vec_score`、`bm25_score`、`rrf_score`、`rerank_score` 透传至前端与评测日志。

### 4.4 问答生成与引用溯源约束（`rag/prompts.py` & `qa_engine.py`）
- **编号格式**：每个召回块标头明确包含 `[i] 公司：{company}（{business_model}） | 报告：{report_period} | 章节：{section} | 页码：第{page_start}~{page_end}页 | 类型：{chunk_type}`。
- **System Prompt 硬约束**：
  1. 严格基于召回片段作答，严禁编造未出现的财务数字；
  2. 每条关键数字与结论必须附带 `[i]` 引用编号，并明确说明口径是**年报（全年）**还是**半年报（上半年）**，严禁将半年报数据误当全年数据对比；
  3. 明确核对金额单位（元 / 万元 / 亿元），做跨公司或跨模式标签对比时优先使用 Markdown 表格呈现（并附模式标签列）；
  4. 若某家公司在召回片段中缺失对应指标，明确标注“召回片段未披露”。
- **引用校验**：正则提取回答中实际引用的 `[i]` 编号，标记每个出处 `cited: true/false`。

### 4.5 后端 API 与分栏前端设计（`web/`）
#### 核心 API 契约
| Method & Path | 说明 | 核心请求 / 响应字段 |
| :--- | :--- | :--- |
| `GET /api/health` | 健康检查与索引状态 | `{status, indexed_companies, indexed_reports, total_chunks, llm_model, embedding_model, rerank_enabled}` |
| `GET /api/companies` | 获取已入库公司、模式标签与双期报告状态 | `[{company, stock_code, business_model, reports: [{report_type, report_year, report_period, chunk_count, page_count}]}]` |
| `POST /api/qa` | 核心问答接口 | Req: `{question, companies?: string[], business_models?: string[], report_type?: "auto"\|"all"\|"annual"\|"semi_annual", top_k?: int, per_company_k?: int, use_rerank?: bool}`<br/>Res: `{answer, mode, resolved_report_type, detected_companies, detected_models, citations: [{index, chunk_id, company, business_model, report_type, report_period, section, page_start, page_end, chunk_type, content, cited, scores}], latency_ms}` |
| `GET /api/chunks/{chunk_id}` | 查看单个 chunk 详情（含前后邻接 chunk 预览） | `{chunk, prev_chunk_id, next_chunk_id}` |

#### 前端交互亮点
- **按模式标签一键快选**：顶部/侧边提供 4 个业务模式标签快捷胶囊（`自有品牌` / `平台型卖家` / `服务型/复合型` / `B2B 平台`），点击即可一键勾选/取消对应公司；支持报告类型三态切换（`自动识别` / `仅年报` / `仅半年报` / `全部`）。
- **角标联动与表格渲染**：正文中 `[1]` 角标可点击，右侧自动滚动并高亮对应出处卡片；卡片顶部用醒目徽章区分 `年报` vs `半年报` 与 `模式标签`，表格原生渲染为清晰数据表。

### 4.6 10 题评测与分层归因框架（`eval/`）
- **题库格式（`src/finqa/eval/questions.json`）**：含 `id`、`category`、`is_panoramic`、`expected_report_type`、`target_models`、`target_companies`、`question`、`expected_key_points`。
- **统一归因标签**：`PASS` / `PARTIAL` / `FAIL_RETRIEVAL` / `FAIL_TABLE_PARSE` / `FAIL_PERIOD_MIXUP`（年报与半年报口径混淆）/ `FAIL_AGGREGATION` / `FAIL_HALLUCINATION`。
- **一页结论（`docs/EVAL_SUMMARY.md`）**：按**题型**与**业务模式标签**双维度汇总准确率与典型翻车案例归因。

---

## 5. 默认模型配置与阿里云百炼费用预估

### 5.1 `.env.example`（默认阿里云百炼 OpenAI 兼容端点）
```ini
# 阿里云百炼 OpenAI 兼容配置（统一填入百炼 DASHSCOPE API Key 即可）
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_API_KEY=sk-your-dashscope-api-key
LLM_MODEL=qwen3.8-flash

EMBEDDING_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBEDDING_API_KEY=sk-your-dashscope-api-key
EMBEDDING_MODEL=text-embedding-async-v2
QUERY_EMBEDDING_MODEL=text-embedding-v2
EMBEDDING_DIMENSIONS=1536
EMBEDDING_BATCH_SIZE=10

# 可选：Rerank 精排配置（留空则使用 Vector + BM25 + RRF）
RERANK_BASE_URL=
RERANK_API_KEY=
RERANK_MODEL=
```

### 5.2 MVP 全流程费用预估（20 份报告建库 + 调试 + 10 题评测）
按阿里云百炼官方标准按量计费估算（实际单价以百炼控制台实时账单页为准，新用户免费额度可进一步抵扣）：

| 环节 | 模型 | 计费参考单价 | 预估用量 | 预估费用（人民币） |
| :--- | :--- | :--- | :--- | :---: |
| **一次性向量建库（10 年报 + 10 半年报）** | `text-embedding-v4` | 输入 ¥0.50 / 百万 Token（输出免费） | 约 4,000–5,500 页，400–550 万字 ≈ **500–700 万 Token** | **¥2.5 ~ ¥3.5** |
| **日常调试 + 单公司提问（约 40 次）** | `qwen3.8-flash` | 输入 ¥0.80 / 百万 Token<br/>输出 ¥2.70 / 百万 Token | 单次约 8K 输入 + 1K 输出 Token | **¥0.35 ~ ¥0.55** |
| **跨公司 / 按标签全景提问（约 20 次）** | `qwen3.8-flash` | 同上 | 单次约 20K 输入 + 2K 输出 Token | **¥0.45 ~ ¥0.65** |
| **10 道评测题（含 2~3 轮重跑调优）** | `qwen3.8-flash` | 同上 | 约 30 次问答（单公司 + 全景混合） | **¥0.45 ~ ¥0.75** |
| **MVP 合计** | `text-embedding-v4` + `qwen3.8-flash` | — | — | **约 ¥4 ~ ¥6** |

> **成本控制设计**：向量建库结果持久化保存在 `data/index/embeddings.npy` 并支持按 `chunk_id` 增量/断点缓存，后续修改检索权重、Prompt、前端样式或重跑评测**均不会重复消耗 Embedding 费用**；若个别复杂全景题尝试切换 `qwen-max`（标准输入约 ¥2.40 / 输出约 ¥9.60 / 百万 Token），总费用仍可控在 ¥10 以内。

---

## 6. 测试策略与分阶段实施计划

严格遵循 [AGENTS.md](../AGENTS.md) 规范，**每个里程碑改动均配套自动化测试，确保全部测试通过后提交独立 `git commit`**：

| 阶段 | 目标内容 | 测试与验收重点 | 对应 Commit |
| :---: | :--- | :--- | :--- |
| **M0（已完成）** | PRD 与技术方案文档定稿（含 20 份语料、4 类模式标签、百炼模型与费用测算） | 文档完整性、10 家公司、模式标签与百炼配置校验测试 | `docs: revise PRD and tech design for 20 reports, model tags and DashScope` |
| **M1** | 项目骨架、`pyproject.toml`、`.env.example`、配置清单与 Pydantic 数据模型 | 配置加载、`.env` 解析、10 家公司/4 类模式标签/别名映射、数据模型校验单测 | `feat: initialize M1 project skeleton, config and data models` |
| **M2** | 巨潮资讯年报 + 半年报下载脚本 + 拉取 20 份最新财报 PDF | 公告过滤规则单测（年报/半年报 Mock HTTP）+ 20 份真实 PDF 完整性校验 | `feat: add cninfo annual and semi-annual report downloader` |
| **M3** | PDF 解析、表格行列还原、跨页拼接与元数据切块 | 合成/抽样 PDF 表格还原、去重、跨页拼接、报告类型/章节/页码切块单测 + 抽检 | `feat: implement PDF parser, table restoration and chunker` |
| **M4** | SQLite + NumPy 向量 + jieba BM25 + RRF + 三维路由（公司/标签/报告期）+ QA 引擎 | 融合检索、公司/模式标签/报告类型路由、百炼 batch<=10 封装、引用解析与 Mock 集成测试 | `feat: implement hybrid index, router and QA engine` |
| **M5** | FastAPI 服务 + 分栏问答单页前端（标签快选 + 报告类型筛选 + 角标联动）+ 建库联调 | FastAPI 接口契约测试（`TestClient`）+ 浏览器端到端验证与交付截图 | `feat: add FastAPI backend and split-pane QA web UI` |
| **M6** | 录入 10 道评测题（含你指定的业务题）、跑批核验与按模式标签分层的一页纸结论 | 评测 runner 单测 + 10 题完整跑批归因 + 交付 `EVAL_SUMMARY.md` 与截图 | `feat: add 10-question eval suite and final conclusion report` |

---

## 7. V2 迭代架构与自动化评测框架

针对 V1 10 题基线暴露的三大根因（术语错配、财务附注词频虹吸、跨公司主表数值排名漏召回），V2 在保持本地零额外部署与低成本的前提下完成以下升级：

1. **可切换消融预设（`src/finqa/rag/pipeline_config.py`）**：通过 `PipelineConfig` 将 `retrieval_mode`（`hybrid`/`vector`/`bm25`）、`report_regex_v2`、`query_rewrite`、`section_prior`、`metrics_tool` 全部参数化，内置 `vector_only` / `bm25_only` / `v1` / `v2_rewrite` / `v2_section` / `v2_full` 六套预设，支持严格控制变量消融。
2. **报告期正则 v2 与 BM25 侧财务同义词扩展（`router.py` & `query_rewrite.py`）**：去除空白后兼容 `2025 年` 写法并排除半年度/季度后缀；规则同义词词典严格基于 `dev` 集（Q01–Q10）与标准 A 股章节命名构建，仅作用于 BM25 召回（向量仍使用原问句），零延迟、零测试集泄漏。
3. **章节先验加权（`retriever.py`）**：对管理层经营/风险类问句（排除会计附注类词）在 RRF 融合后、截断前执行轻量先验加权（`管理层讨论与分析`/`主要财务指标` × 1.3，`财务报告` × 0.7）。
4. **结构化财务主表与 SQL 工具路由（`src/finqa/index/metrics.py`）**：自动解析 20 份报告第 2 节《主要会计数据和财务指标》（支持跨行折行表头与追溯调整列）写入 SQLite `financial_metrics`（139 条记录，覆盖 20/20 份营收与归母净利润）。当问句触发跨公司数值排名/对比意图时，程序确定性计算排序表注入 Prompt，并将对应真实主表块置顶以防上下文截断、不挤占 RAG 配额。
5. **40 题分层评测与解耦指标框架（`src/finqa/eval/metrics.py` & `judge.py`）**：
   - 题库扩充至 40 题（Dev 10 + Test 30，覆盖 A–G 7 组 × 4 模式），非拒答题均由 SQL 直接标注标准证据页码；
   - 通过 `QAEngine.retrieve_only` 支持零 LLM 费用的检索消融；通过 `evidence_recall`、`conditional_acc_given_evidence_hit`（命中证据条件 PASS 率）与两轮复跑一致率严格解耦“召回提升”与“生成稳定”；
   - 采用独立高阶模型 `qwen-max`（temperature=0）作为裁判，经人工真值校准后 PASS/非PASS 一致率达 100%（8/10 严格 verdict 一致）。
   - 详见 [docs/EVAL_V2_SUMMARY.md](EVAL_V2_SUMMARY.md) 与 [docs/EVAL_V2_DETAILS.md](EVAL_V2_DETAILS.md)。
