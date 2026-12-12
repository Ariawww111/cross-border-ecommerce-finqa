# 跨境电商上市公司财报问答知识库 — 技术方案文档

> **版本**：v0.2（MVP）  
> **状态**：已对齐修订  
> **运行环境基准**：Windows / Python 3.12+（通过 `uv` 管理虚拟环境与依赖）

---

## 1. 总体架构与数据流

系统拆分为**离线建库流水线**与**在线问答服务**两条主链路，并通过统一的评测 runner 衔接 10 题分层评测闭环。语料覆盖 10 家深交所跨境电商上市公司的**最新一期年报 + 最新一期半年报（共 20 份 PDF）**。

```mermaid
flowchart LR
    subgraph Offline["离线建库流水线 (Offline Pipeline)"]
        A["巨潮资讯 cninfo.com.cn<br/>10家 × (最新年报+最新半年报)"] --> B["1. 财报下载器<br/>cninfo.py (20份PDF)"]
        B --> C["data/pdfs/*.pdf<br/>+ manifest.json"]
        C --> D["2. PDF解析与表格还原<br/>PyMuPDF + pdfplumber"]
        D --> E["3. 元数据切块器<br/>公司/模式标签/报告类型/章节/页码"]
        E --> F["4. 索引构建器<br/>百炼 text-embedding-v4 + jieba BM25"]
        F --> G[("本地持久化索引<br/>SQLite + NumPy + BM25")]
    end

    subgraph Online["在线问答链路 (Online QA)"]
        U["分栏 Web 前端<br/>公司/模式/报告类型筛选"] --> API["FastAPI 服务<br/>POST /api/qa"]
        API --> R["三维查询路由<br/>公司 / 模式标签 / 年报或半年报"]
        R --> H["混合检索器<br/>Vector + BM25 + RRF<br/>+ 公司均衡配额 + 可选 Rerank"]
        G --> H
        H --> LLM["阿里云百炼 qwen-plus<br/>强制带 [编号] 与报告期出处"]
        LLM --> API
        API --> U
    end

    subgraph Eval["评测闭环 (Evaluation)"]
        Q["10 道评测题 JSON<br/>含模式标签与全景题标注"] --> Runner["eval_runner.py"]
        Runner --> H
        Runner --> LLM
        Runner --> Out["逐题明细 + 分层一页纸结论"]
    end
```

---

## 2. 技术栈选型与理由

| 层级 | 选型 | 选型理由 |
| :--- | :--- | :--- |
| **语言与包管理** | Python 3.12 + `uv` | 本机已安装 `uv`；使用 `uv` 锁定 Python 3.12 虚拟环境与依赖版本，确保 `PyMuPDF`、`pdfplumber`、`numpy` 等在 Windows 下全部命中预编译轮子。 |
| **财报抓取** | `httpx` | 直接请求巨潮资讯公告接口分别抓取 `category_ndbg_szsh`（年报）与 `category_bndbg_szsh`（半年报），支持重试、校验与本地文件回退。 |
| **PDF 解析与表格还原** | `PyMuPDF (fitz)` + `pdfplumber` | A 股年报与半年报均为原生电子版 PDF；`PyMuPDF` 负责目录与正文，`pdfplumber` 负责带框线表格按行列还原；纯本地零费用、规则可控易测。 |
| **元数据与文本存储** | `SQLite`（Python 内置） | 零部署、支持按 `company`、`business_model`、`report_type`、`report_year` 多维 SQL 过滤与快速读取原文。 |
| **向量索引** | `NumPy`（L2 归一化 float32 矩阵） | 20 份财报预计约 25,000~40,000 个 chunk；1024 维矩阵约占 ~100~160MB 内存，全量精确余弦检索耗时 <25ms，零编译兼容坑。 |
| **关键词索引** | `jieba` + `rank_bm25`（BM25Okapi） | 中文分词加载财报与跨境电商自定义词典（含模式标签、年报/半年报/上半年、财务科目、平台名等），保障精确数字与术语召回。 |
| **默认云端模型** | **阿里云百炼（DashScope OpenAI 兼容接口）** | 用户已有百炼 Key，国内直连稳定；默认采用 `text-embedding-v4`（1024 维）+ `qwen-plus`；仍保持 `openai` SDK 协议解耦，随时可切其他兼容平台。 |
| **Web 服务与前端** | `FastAPI` + `Uvicorn` + 原生分栏单页 | 零前端构建负担，支持模式标签组筛选、报告类型切换与 `[1]` 角标联动高亮出处卡片，API 易于自动化测试与后续演进。 |
| **测试框架** | `pytest` + `FastAPI TestClient` | 覆盖配置/模式标签、下载过滤、PDF 解析/表格还原/跨页拼接、三维路由、混合检索、API 契约与 Mock 端到端链路。 |

---

## 3. 阿里云百炼模型默认配置与预估费用

### 3.1 模型与接口限制说明
- **OpenAI 兼容 Base URL**：`https://dashscope.aliyuncs.com/compatible-mode/v1`（中国内地北京地域标准入口）
- **默认 Embedding 模型**：`text-embedding-v4`
  - 向量维度：默认 **1024 维**（支持 64~2048 可选，1024 维在精度与存储/速度间最均衡）；
  - **关键接口约束**：百炼 OpenAI 兼容模式单次批量请求最多 **10 条文本**（`EMBEDDING_BATCH_SIZE=10`），单条上限 8,192 Token；代码层强制分批并做限流重试与断点缓存，防止重复计费。
- **默认 LLM 模型**：`qwen-plus`（支持 128K 上下文，中文财报表格归纳与遵循引用格式表现稳定；如追求极致复杂推理可随时在 `.env` 切换为 `qwen-max`）。
- **可选 Rerank**：默认留空关闭（`Vector + BM25 + RRF` 已能稳定运行）；需要时可配置百炼 `gte-rerank` 精排接口。

### 3.2 MVP 全流程费用预估（按阿里云百炼标准原价测算）

> 参考百炼中国内地按量付费标准原价（不计新人 100 万 Token 免费额度与资源包折扣）：
> - `text-embedding-v4`：**0.50 元 / 百万 Token**（仅计输入）
> - `qwen-plus`（0~128K 阶梯）：输入 **0.80 元 / 百万 Token**，输出 **2.00 元 / 百万 Token**

| 阶段 | 规模估算 | Token 消耗估算 | 预估费用（元） |
| :--- | :--- | :--- | :---: |
| **1. 20 份财报全量向量建库** | 10 份年报(~250页/份) + 10 份半年报(~150页/份) ≈ 4,000 页，约 30,000~38,000 chunks（含元数据前缀与 overlap） | 输入约 **350 万 ~ 500 万 Token** | **¥1.75 ~ ¥2.50** |
| **2. 单公司/局部问答（调试+展示）** | 每次召回 8~10 chunks（约 7K 输入 + 0.8K 输出），估算调试 40 次 | 输入 ~28 万 + 输出 ~3.2 万 Token | **¥0.29** |
| **3. 全景 10 公司问答（调试+展示）** | 每次召回 18~20 chunks（约 16K 输入 + 1.5K 输出），估算调试 15 次 | 输入 ~24 万 + 输出 ~2.3 万 Token | **¥0.24** |
| **4. 10 道正式评测题跑批（含复跑 2 轮）** | 10 题 × 2 轮（单公司与全景混合，平均 12K 输入 + 1.2K 输出） | 输入 ~24 万 + 输出 ~2.4 万 Token | **¥0.24** |
| **合计（单次完整建库 + 开发调试 + 评测）** | — | — | **约 ¥2.5 ~ ¥3.5** |

> **成本控制设计**：离线建库时对每个 `chunk_id + content_hash` 做本地向量缓存（断点续建），即使中途网络中断或重调检索逻辑也**无需重复消耗 Embedding 费用**；即便中途调整切块策略全量重建 1 次索引，整个 MVP 总 API 花费仍可稳定控制在 **¥6 以内**。

---

## 4. 目录结构规划

```text
跨境电商上市公司财报问答知识库/
├── AGENTS.md                       # 工程规范（测试 + commit 约束）
├── pyproject.toml                  # 项目元数据、依赖与 pytest 配置
├── .env.example                    # 阿里云百炼默认配置模板
├── .gitignore                      # 忽略 .env、PDF 大文件、索引产物与缓存
├── README.md                       # 快速启动、建库与复现指南
├── docs/
│   ├── PRD.md                      # 产品设计文档
│   ├── TECH_DESIGN.md              # 技术方案文档（本文件）
│   ├── EVAL_SUMMARY.md             # 交付物：按题型与模式标签分层的一页纸结论
│   └── screenshots/                # 交付物：问答页面截图
├── src/
│   └── finqa/
│       ├── __init__.py
│       ├── config.py               # .env 加载 + 10 家公司/商业模式标签/别名配置
│       ├── models.py               # Pydantic 数据模型（Company/Report/Chunk/Query/Citation）
│       ├── ingest/
│       │   ├── cninfo.py           # 巨潮资讯年报 + 半年报检索与下载（20 份）
│       │   ├── pdf_parser.py       # PyMuPDF + pdfplumber 正文/表格提取与跨页拼接
│       │   └── chunker.py          # 报告类型/章节/页码感知切块与表头单位保留
│       ├── index/
│       │   ├── store.py            # SQLite 元数据存储 + NumPy 向量矩阵读写
│       │   ├── bm25_index.py       # jieba 分词（含财报与模式词典）+ BM25 索引
│       │   ├── embedder.py         # 百炼/OpenAI 兼容分批 Embedding 客户端（<=10条/批 + 缓存）
│       │   └── builder.py          # 离线建库编排入口
│       ├── rag/
│       │   ├── router.py           # 三维路由：公司 / 商业模式标签 / 报告类型(年报|半年报)
│       │   ├── retriever.py        # Vector + BM25 + RRF + 均衡配额 + 可选 Rerank
│       │   ├── prompts.py          # 严格引用溯源 + 严禁混用年报/半年报口径 Prompt
│       │   └── qa_engine.py        # 问答主链路（路由 -> 检索 -> 生成 -> 引用校验）
│       ├── web/
│       │   ├── app.py              # FastAPI 应用与路由定义
│       │   └── static/             # 分栏单页前端（index.html / styles.css / app.js）
│       └── eval/
│           ├── questions.json      # 10 道评测题库（含模式分层与报告类型维度）
│           └── runner.py           # 评测跑批与 Markdown/JSON 明细导出
├── scripts/
│   ├── download_reports.py         # CLI：下载 10 家 × 2 类共 20 份财报
│   ├── build_index.py              # CLI：解析 PDF 并构建混合索引
│   └── run_eval.py                 # CLI：执行 10 题评测
├── data/                           # （默认 .gitignore 大文件）
│   ├── pdfs/                       # 20 份财报 PDF + manifest.json
│   ├── parsed/                     # 中间解析 JSONL（方便抽样验收表格还原）
│   ├── index/                      # chunks.db + embeddings.npy + bm25.pkl + emb_cache.sqlite
│   └── eval_outputs/               # 评测原始日志与逐题归因表
└── tests/                          # 单元测试与集成测试
```

---

## 5. 核心模块详细设计

### 5.1 配置与数据模型（`config.py` & `models.py`）
- **10 家公司元数据注册表**：每家公司配置 `company`（简称）、`stock_code`、`exchange`、`board`、`primary_model`（主商业模式标签）、`model_tags`（支持复合标签，如乐歌股份 `["自有品牌", "服务型"]`、三态股份 `["平台型卖家", "服务型"]`）、`aliases`（口语简称与核心业务别名，如 `["安克", "Anker"]`、`["中国制造网", "焦点"]`）。
- **报告类型枚举（`ReportType`）**：
  - `annual` → 中文展示 `"年报"`（巨潮分类：`category_ndbg_szsh`）
  - `semi_annual` → 中文展示 `"半年报"`（巨潮分类：`category_bndbg_szsh`）
- **模式标签枚举（`BusinessModelTag`）**：`自有品牌`、`平台型卖家`、`B2B平台`、`服务型`。

### 5.2 财报采集模块（`ingest/cninfo.py`）
1. **双类别拉取**：对每家公司依次请求巨潮资讯公告检索接口（`http://www.cninfo.com.cn/new/hisAnnouncement/query`）：
   - 拉取 `category_ndbg_szsh` 最新 1 份完整年报全文；
   - 拉取 `category_bndbg_szsh` 最新 1 份完整半年报全文；
   - 合计产出 **20 份 PDF**，文件命名规范：`{stock_code}_{company}_{report_year}_{report_type}.pdf`（例如 `300866_安克创新_2025_annual.pdf`、`300866_安克创新_2026_semi_annual.pdf`）。
2. **精准过滤规则**：
   - 剔除标题包含 `摘要`、`英文`、`更正`、`补充`、`提示性`、`取消`、`已取消`、`审核`、`鉴证`、`财务报表`（单独报表非完整报告）的公告；
   - 校验下载文件头为 `%PDF-` 且页数 ≥ 20 页，避免误下简短公告。
3. **本地导入与清单**：生成 `data/pdfs/manifest.json`，支持 `--local-dir` 扫描本地已下载文件自动补齐清单。

### 5.3 PDF 解析、表格按行列还原与切块（`ingest/pdf_parser.py` & `chunker.py`）
1. **章节识别**：合并 PDF 内置书签（`doc.get_toc()`）与 A 股年报/半年报章节正则（`^第[一二三四五六七八九十]+节`、`^[一二三四五六七八九十]+、`），维护当前 `section` 与 `subsection`。
2. **页眉页脚剔除**：按页面上下 y 坐标边界（顶/底 7%）及页眉/页码特征过滤干扰行。
3. **表格按行列还原与去重**：
   - 使用 `pdfplumber` 提取带框线表格网格与 `bbox`，清洗单元格内异常断行，输出标准 Markdown 表格；
   - 提取正文时排除表格 `bbox` 内区域，彻底避免表内文字重复出现。
4. **跨页续表拼接**：检测页尾表格 + 次页首表格（中间无正文且列数一致），合并为逻辑表格，自动去除重复表头并记录 `page_start ~ page_end`。
5. **切块与元数据注入**：
   - 正文块 600~800 字（overlap 100 字，不跨一级章节）；
   - 表格块 ≤ 1500 字整表保留，超长表按行分片且每片保留表头与表格紧邻前文中的**单位说明行（如“单位：元”）**；
   - 每个 chunk 均携带完整元数据：`company`、`stock_code`、`business_model`、`model_tags`、`report_year`、`report_type`、`report_period_label`（如 `"2025年年报"` / `"2026年半年报"`）、`section`、`subsection`、`page_start`、`page_end`、`chunk_type`。

#### 核心 Chunk 数据模型示例
```json
{
  "chunk_id": "300729_2026_semi_annual_p015_c002",
  "company": "乐歌股份",
  "stock_code": "300729",
  "business_model": "自有品牌",
  "model_tags": ["自有品牌", "服务型"],
  "report_year": 2026,
  "report_type": "semi_annual",
  "report_period_label": "2026年半年报",
  "section": "第三节 管理层讨论与分析",
  "subsection": "二、主营业务分析",
  "page_start": 15,
  "page_end": 16,
  "chunk_type": "table",
  "content": "单位：元\n| 分业务 | 本报告期 | 上年同期 | 同比增减 |\n| --- | --- | --- | --- |\n...",
  "char_count": 685
}
```

### 5.4 三维查询路由与混合检索（`rag/router.py` & `retriever.py`）
1. **报告类型路由（`report_type`）**：
   - 若前端手动选定 `annual` 或 `semi_annual`，严格执行过滤；
   - 否则自动解析问题关键词：命中“半年报 / 中报 / 上半年 / 1-6月 / H1” → `semi_annual`；命中“年报 / 全年 / 年度报告 / 去年全年” → `annual`；命中“年报和半年报 / 对比年报与中报”或均未提及 → `all`（两类均参与检索，并在跨公司全景对比时优先按最新一致口径提示对齐）。
2. **公司与商业模式标签路由**：
   - 优先级 1：前端手动勾选的公司或商业模式标签；
   - 优先级 2：自动识别问题中的具体公司名/别名/代码；
   - 优先级 3：自动识别问题中的商业模式关键词（如“自有品牌 / 品牌出海”→ 5 家，“平台型卖家 / 泛品 / 铺货”→ 4 家，“服务型 / 海外仓 / 跨境物流”→ 2 家，“B2B平台 / 中国制造网”→ 1 家）；
   - 优先级 4：均未指定或命中全景触发词（“这10家 / 全部 / 所有 / 行业 / 横向对比 / 排名”）→ 全行业 10 家公司全景均衡模式。
3. **混合检索与融合**：
   - 候选池内分别取向量 Top-M 与 BM25 Top-M，按 RRF（$k=60$）融合；
   - 多公司/按模式分层/全景场景下按公司配额均衡召回（默认单公司 `top_k=8`；2~5 家 `per_company_k=4`；6~10 家 `per_company_k=2`）；
   - 可选调用 Rerank API 精排，返回完整分项得分（`vec_score` / `bm25_score` / `rrf_score` / `rerank_score`）。

### 5.5 问答生成与防口径混淆 Prompt（`rag/prompts.py`）
- 上下文块强制标头：`[i] {company}（{business_model}） | {report_period_label} | {section} | 第{page_start}~{page_end}页 | {chunk_type}`。
- System Prompt 增加专门针对 **年报 vs 半年报** 的硬约束：
  1. 严格基于片段回答，关键数字与事实必须附 `[i]` 出处编号；
  2. **严禁混淆报告期口径**：回答每个数据时必须明确标出所属报告期（如“2025年报”或“2026半年报”），绝不可将 A 公司的全年营收直接与 B 公司的半年度营收放进同一列比较而不加区分；
  3. 跨公司对比优先输出 Markdown 表格，并列出公司对应的**商业模式标签**列与**报告期**列；召回缺失项明确填“召回片段未披露”。

### 5.6 后端 API 契约（`web/app.py`）
| Method & Path | 说明 | 核心请求 / 响应字段 |
| :--- | :--- | :--- |
| `GET /api/health` | 健康检查与索引统计 | `{status, indexed_companies, indexed_reports, total_chunks, llm_model, embedding_model}` |
| `GET /api/companies` | 获取 10 家公司、模式标签及已入库年报/半年报清单 | `[{company, stock_code, business_model, model_tags, reports: [{report_year, report_type, chunk_count}]}]` |
| `POST /api/qa` | 核心问答接口 | Req: `{question, companies?: string[], model_tags?: string[], report_type?: "all"\|"annual"\|"semi_annual", top_k?: int, per_company_k?: int, use_rerank?: bool}`<br/>Res: `{answer, mode, detected_companies, detected_model_tags, resolved_report_type, citations: [...], latency_ms}` |
| `GET /api/chunks/{chunk_id}` | 查看 chunk 原文与前后邻接块 | `{chunk, prev_chunk_id, next_chunk_id}` |

---

## 6. 环境配置设计（`.env.example`）

默认指向**阿里云百炼（DashScope OpenAI 兼容模式）**，只需填入百炼 `API Key` 即可运行，且支持独立替换任意模块供应商：

```ini
# 默认模型配置：阿里云百炼（DashScope OpenAI 兼容接口）
# 填入你的百炼 API Key（形如 sk-xxxxxxxxxxxxxxxx）即可直接运行
DASHSCOPE_API_KEY=

# LLM 问答模型（未单独设置 LLM_API_KEY 时自动复用 DASHSCOPE_API_KEY）
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_API_KEY=
LLM_MODEL=qwen-plus

# Embedding 向量模型（注意：百炼 text-embedding-v4 单批上限为 10 条）
EMBEDDING_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBEDDING_API_KEY=
EMBEDDING_MODEL=text-embedding-v4
EMBEDDING_DIMENSIONS=1024
EMBEDDING_BATCH_SIZE=10

# 可选：Rerank 精排模型（留空则仅使用 Vector + BM25 + RRF）
RERANK_BASE_URL=
RERANK_API_KEY=
RERANK_MODEL=
```

---

## 7. 测试策略与分阶段实施计划

严格遵循 [AGENTS.md](../AGENTS.md) 规范，**每个里程碑改动均配套自动化测试，确保全部测试通过后提交独立 `git commit`**：

| 阶段 | 目标内容 | 测试与验收重点 | 对应 Commit |
| :---: | :--- | :--- | :--- |
| **M0** | PRD 与技术方案文档定稿（含 20 份财报、模式标签与百炼费用测算） | 文档完整性、10 家公司、4 类模式标签、20 份语料与百炼配置校验 | `docs: update PRD and tech design for 20 reports, model tags and Bailian` |
| **M1** | 项目骨架、`pyproject.toml`、`.gitignore`、`.env.example`、`config.py`、`models.py`、`README.md` | 配置解析、`DASHSCOPE_API_KEY` 回退逻辑、10 家公司与模式标签映射、Pydantic 模型单测 | `feat: initialize M1 project skeleton, config and data models` |
| **M2** | 巨潮资讯下载脚本 + 实测拉取 10 家 × 2 类共 20 份最新年报/半年报 PDF | 年报/半年报过滤规则单测（Mock HTTP）+ 20 份真实 PDF 校验 | `feat: add cninfo annual and semi-annual report downloader` |
| **M3** | PDF 解析、表格行列还原、跨页拼接与含报告类型/模式标签的元数据切块 | 表格还原、去重、跨页拼接、章节/页码/报告类型切块单测 + 真实财报抽检 | `feat: implement PDF parser, table restoration and metadata chunker` |
| **M4** | SQLite + NumPy 向量（百炼分批≤10+断点缓存）+ jieba BM25 + 三维路由 + QA 引擎 | 向量/BM25/RRF 融合、公司/模式/报告类型三维路由、防口径混淆 Prompt 与 Mock QA 测试 | `feat: implement hybrid index, 3D router and QA engine` |
| **M5** | FastAPI 服务 + 分栏问答单页前端 + 20 份财报全量建库联调 | FastAPI 接口契约测试（`TestClient`）+ 浏览器端到端验证与交付截图 | `feat: add FastAPI backend and split-pane QA web UI` |
| **M6** | 录入 10 道评测题（你指定 + 补齐至 10 题）、跑批核验与按模式分层的一页纸结论 | 评测 runner 单测 + 10 题完整跑批归因 + 交付 `EVAL_SUMMARY.md` 与截图 | `feat: add 10-question layered eval suite and conclusion report` |
