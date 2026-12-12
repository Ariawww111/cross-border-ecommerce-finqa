# 跨境电商上市公司财报问答知识库 — 技术方案文档

> **版本**：v0.1（MVP）  
> **状态**：待评审确认  
> **运行环境基准**：Windows / Python 3.12+（通过 `uv` 管理虚拟环境与依赖）

---

## 1. 总体架构与数据流

系统拆分为**离线建库流水线**与**在线问答服务**两条主链路，并通过统一的评测 runner 衔接 10 题评测闭环。

```mermaid
flowchart LR
    subgraph Offline["离线建库流水线 (Offline Pipeline)"]
        A["巨潮资讯 cninfo.com.cn<br/>或本地 PDF 目录"] --> B["1. 财报下载器<br/>downloader.py"]
        B --> C["data/pdfs/*.pdf<br/>+ manifest.json"]
        C --> D["2. PDF解析与表格还原<br/>PyMuPDF + pdfplumber"]
        D --> E["3. 元数据切块器<br/>公司/年份/章节/页码"]
        E --> F["4. 索引构建器<br/>Embedding API + jieba BM25"]
        F --> G[("本地持久化索引<br/>SQLite + NumPy + BM25")]
    end

    subgraph Online["在线问答链路 (Online QA)"]
        U["分栏 Web 前端<br/>HTML/CSS/JS"] --> API["FastAPI 服务<br/>POST /api/qa"]
        API --> R["查询路由与公司识别<br/>单公司定向 / 全景均衡"]
        R --> H["混合检索器<br/>Vector + BM25 + RRF<br/>+ 可选 Rerank"]
        G --> H
        H --> LLM["OpenAI 兼容 LLM API<br/>强制带 [编号] 出处生成"]
        LLM --> API
        API --> U
    end

    subgraph Eval["评测闭环 (Evaluation)"]
        Q["10 道评测题 JSON"] --> Runner["eval_runner.py"]
        Runner --> H
        Runner --> LLM
        Runner --> Out["逐题明细 + 一页纸结论"]
    end
```

---

## 2. 技术栈选型与理由

| 层级 | 选型 | 选型理由 |
| :--- | :--- | :--- |
| **语言与包管理** | Python + `uv` | 本机已具备 `uv` 与 Python 环境；`uv` 可锁定兼容 Python 版本（如 3.12）与依赖锁文件，避免跨版本二进制轮子冲突。 |
| **财报抓取** | `httpx` | 直接请求巨潮资讯公告检索接口获取 10 家公司最新年报 PDF，支持断点续传、重试与本地文件回退。 |
| **PDF 解析与表格还原** | `PyMuPDF (fitz)` + `pdfplumber` | A 股年报为原生电子版 PDF；`PyMuPDF` 提取目录/书签与正文极快，`pdfplumber` 对带框线财务表行列还原准确；纯本地零费用、规则可控易测。 |
| **元数据与文本存储** | `SQLite`（Python 内置） | 零部署、支持按公司/章节/类型精准 SQL 过滤与随机读取 chunk 原文。 |
| **向量索引** | `NumPy`（L2 归一化矩阵 + 矩阵点积） | 10 份年报约 15,000~25,000 个 chunk；1024/1536 维 float32 矩阵仅占 ~60~150MB 内存，全量精确余弦检索耗时 <15ms，彻底避开 Windows 下重型向量库编译与兼容坑。 |
| **关键词索引** | `jieba` + `rank_bm25`（BM25Okapi） | 中文分词辅以财报/电商自定义词典（如“归母净利润”“亚马逊”“海外仓”“毛利率”），对财务科目、数字、公司名命中极稳。 |
| **模型调用** | `openai` Python SDK（OpenAI 兼容协议） | 统一接入阿里云百炼、硅基流动、智谱、DeepSeek 等国内兼容接口；`LLM` / `Embedding` / `Rerank` 各自独立配置。 |
| **Web 服务与前端** | `FastAPI` + `Uvicorn` + 原生分栏单页（HTML/CSS/JS + Marked.js） | 无重型前端构建负担，样式与 `[1]` 角标联动高亮交互完全可控，单条命令启动，API 易于自动化测试与后续演进。 |
| **测试框架** | `pytest` + `FastAPI TestClient` | 覆盖解析器、表格还原、切块、BM25/向量/RRF 融合、公司路由、API 契约与端到端 Mock 问答测试。 |

---

## 3. 目录结构规划

```text
跨境电商上市公司财报问答知识库/
├── AGENTS.md                       # 工程规范（测试 + commit 约束）
├── pyproject.toml                  # 依赖与 pytest 配置
├── .env.example                    # LLM / Embedding / Rerank 配置模板
├── .gitignore                      # 忽略 .env、大体积 PDF、索引缓存等
├── README.md                       # 快速启动、建库与复现指南
├── docs/
│   ├── PRD.md                      # 产品设计文档
│   ├── TECH_DESIGN.md              # 技术方案文档（本文件）
│   ├── EVAL_SUMMARY.md             # 交付物：一页纸评测结论
│   └── screenshots/                # 交付物：问答页面截图
├── src/
│   └── finqa/
│       ├── __init__.py
│       ├── config.py               # .env 与 10 家公司配置清单
│       ├── models.py               # Pydantic 数据模型（Chunk/Query/Citation 等）
│       ├── ingest/
│       │   ├── cninfo.py           # 巨潮资讯年报检索与下载脚本
│       │   ├── pdf_parser.py       # PyMuPDF + pdfplumber 正文/表格提取与跨页拼接
│       │   └── chunker.py          # 章节/页码感知切块与表格整块/分片策略
│       ├── index/
│       │   ├── store.py            # SQLite 元数据存储 + NumPy 向量矩阵读写
│       │   ├── bm25_index.py       # jieba 分词（含财报词典）+ BM25 索引
│       │   ├── embedder.py         # OpenAI 兼容批量 Embedding 客户端（含限流重试与断点缓存）
│       │   └── builder.py          # 离线建库编排入口
│       ├── rag/
│       │   ├── router.py           # 公司名识别与单公司/跨公司全景模式判定
│       │   ├── retriever.py        # Vector + BM25 + RRF + 公司均衡配额 + 可选 Rerank
│       │   ├── prompts.py          # 严格引用溯源 Prompt 与上下文拼接
│       │   └── qa_engine.py        # 问答主链路（检索 -> 生成 -> 引用校验）
│       ├── web/
│       │   ├── app.py              # FastAPI 应用与路由定义
│       │   └── static/             # 分栏单页前端（index.html / styles.css / app.js）
│       └── eval/
│           ├── questions.json      # 10 道评测题库
│           └── runner.py           # 评测跑批与 Markdown/JSON 明细导出
├── scripts/
│   ├── download_reports.py         # CLI：下载 10 份年报
│   ├── build_index.py              # CLI：解析 PDF 并构建混合索引
│   └── run_eval.py                 # CLI：执行 10 题评测
├── data/                           # （默认 .gitignore 大文件，保留 manifest 模板）
│   ├── pdfs/                       # 10 份年报 PDF
│   ├── parsed/                     # 中间解析 JSONL（方便调试解析与抽样验收）
│   ├── index/                      # chunks.db + embeddings.npy + bm25.pkl
│   └── eval_outputs/               # 评测原始日志与逐题归因表
└── tests/                          # 单元测试与集成测试
```

---

## 4. 核心模块详细设计

### 4.1 财报采集模块（`ingest/cninfo.py`）
1. **目标公告定位**：调用巨潮资讯公开查询接口（`http://www.cninfo.com.cn/new/hisAnnouncement/query`），按股票代码 + 深交所板块（`szse`）+ 分类 `category_ndbg_szsh`（年度报告）查询历史公告。
2. **精准过滤规则**：
   - 优先选取标题匹配 `YYYY年年度报告`（或含“全文”）的最新一期报告；
   - 排除包含 `摘要`、`英文`、`更正`、`修订`、`补充`、`提示性`、`取消`、`已取消` 的非正文公告（若仅有“更新后/修订版”全文则按最新披露时间择优并记录在案）。
3. **本地容错与复现**：
   - 下载完成后写入 `data/pdfs/manifest.json`（含 `company`, `stock_code`, `report_year`, `title`, `announcement_time`, `source_url`, `file_path`, `sha256`）；
   - 支持 `--local-dir` 扫描本地手动放入的 PDF（按文件名匹配公司与年份），遇到网络或反爬异常时可直接用内置浏览器下载至 `data/pdfs/` 无缝接续。

### 4.2 PDF 解析、表格按行列还原与切块（`ingest/pdf_parser.py` & `chunker.py`）
这是保证财报问答准确度的核心，具体流程按页执行：

1. **章节识别（Section Tracker）**：
   - 首先读取 PDF 内置大纲/书签（`doc.get_toc()`）映射“页码 → 章节标题”；
   - 同时叠加 A 股年报标准正则识别（如 `^第[一二三四五六七八九十]+节\s+.+`、`^[一二三四五六七八九十]+、.+`）逐页维护当前 `section`（一级章节）与 `subsection`（二级标题），确保即使 PDF 无书签也能准确追踪章节。
2. **页眉页脚剔除**：
   - 基于页面顶部/底部 y 坐标阈值（如顶部 7%、底部 7%）结合常见模式（公司全称+年度报告全文、纯页码数字）过滤干扰行。
3. **表格按行列还原与正文去重**：
   - 使用 `pdfplumber` 检测每页表格的包围盒（`bbox`）与单元格网格；
   - 清理单元格内异常换行符（将单元格内软换行拼接为空格或紧凑文本，保留数字与负号完整）；
   - 将表头与数据行规范转换为 **标准 Markdown 表格**；
   - 提取该页正文文字时，剔除落在表格 `bbox` 区域内的字符/文本块，避免“同一张表既以乱序文本又以表格出现两次”。
4. **跨页续表拼接**：
   - 若上一页末尾为表格，且下一页首个元素也是表格（忽略页眉页脚后无正文间隔），且两表列数一致（或首页续表无表头/重复相同表头），则自动合并为一个逻辑表格，保留跨页范围 `page_start ~ page_end`；若续表重复了表头行则自动去重。
5. **切块策略（Chunking）**：
   - **正文块（`chunk_type="text"`）**：优先按段落/二级标题聚合，目标长度 **600~800 字**，相邻块保留 **100 字 overlap**，不跨一级章节合并。
   - **表格块（`chunk_type="table"`）**：
     - 中小型表格（≤ 1500 字）**整表保留为一个完整 chunk**，并在表格顶部注入上下文头：`【{公司} {年份}年报 | {章节} | 第{页码}页 | 表格标题】`（取表格紧邻前 1~2 行说明文字，例如单位“单位：元”！**保留金额单位对财报问答极其关键**）；
     - 超大长表（如超过 1500 字的合并财务报表附注）按行分片，**每个分片自动重复表头与单位说明行**，避免后半张表丢失列名与单位。

#### 核心 Chunk 数据模型
```json
{
  "chunk_id": "300866_2025_p012_c003",
  "company": "安克创新",
  "stock_code": "300866",
  "report_year": 2025,
  "report_title": "安克创新2025年年度报告",
  "section": "第三节 管理层讨论与分析",
  "subsection": "二、报告期内公司从事的主要业务",
  "page_start": 12,
  "page_end": 13,
  "chunk_type": "table",
  "content": "单位：元\n| 项目 | 2025年 | 2024年 | 本年比上年增减 |\n| --- | --- | --- | --- |\n...",
  "char_count": 742
}
```

### 4.3 混合索引与公司感知检索（`index/` & `rag/router.py`, `retriever.py`）
1. **向量索引**：
   - 将 `f"{company} {report_year}年报 {section}\n{content}"` 送入 Embedding API，批量请求（如每批 16~32 条）并持久化缓存到 `embeddings.npy`（float32 + L2 归一化），支持断点续建。
2. **BM25 索引**：
   - 加载 `jieba` 并注入财报与跨境电商自定义词典（10 家公司全称/简称、常见财务指标名、平台名称如亚马逊/Amazon/TikTok/Temu/SHEIN/独立站/海外仓等），对文本与元数据拼接分词后建立 `BM25Okapi` 索引。
3. **查询路由与公司识别（`router.py`）**：
   - **优先级 1（用户手动指定）**：若用户在前端勾选了特定公司列表，则严格在该集合内检索。
   - **优先级 2（自动公司识别）**：匹配问题中出现的公司简称、别名或股票代码（支持别名表，如“安克”→“安克创新”，“致欧”→“致欧科技”，“中国制造网”→“焦点科技”）。
   - **模式判定**：
     - 命中 1 家公司 → **单公司模式（`single_company`）**：过滤该公司，返回 Top-K（默认 `top_k=8`）。
     - 命中 2~N 家公司 → **多公司对比模式（`multi_company`）**：按每家公司分配均衡配额（如每家取 `per_company_k=4`，上限控制总上下文长度）。
     - 未命中任何具体公司，或命中全景触发词（“这10家”“全部”“所有公司”“行业”“对比”“排名”“最高/最低”“横向”）→ **全行业全景模式（`panoramic`）**：对全部 10 家公司各自执行混合检索，每家取 `per_company_k=2`（共 20 块，或经 Rerank/预算裁剪至 15~20 块），保证全景题 10 家公司全覆盖不漏单。
4. **RRF 混合融合与可选 Rerank**：
   - 在候选池内分别取向量 Top-M 与 BM25 Top-M（如 M=30），按 Reciprocal Rank Fusion 融合：
     $$\text{score}_{\text{RRF}}(d) = \frac{w_{\text{vec}}}{k + \text{rank}_{\text{vec}}(d)} + \frac{w_{\text{bm25}}}{k + \text{rank}_{\text{bm25}}(d)}, \quad k=60$$
   - 若 `.env` 配置了 `RERANK_API_KEY` 且前端开启精排开关，则调用兼容 Rerank API（如硅基流动/百炼 Rerank 接口）对候选块做二次精排；否则直接使用 RRF 分数。
   - 所有召回结果均保留 `vec_score`、`bm25_score`、`rrf_score`、`rerank_score`（可选），透传至前端与评测日志。

### 4.4 问答生成与引用溯源约束（`rag/prompts.py` & `qa_engine.py`）
- **输入编号**：将最终召回的 $N$ 个 chunk 依次编号为 `[1]` ~ `[N]`，每个上下文块明确标头：`[i] 公司：{company} | 年份：{year}年报 | 章节：{section} | 页码：第{page_start}~{page_end}页 | 类型：{chunk_type}`。
- **System Prompt 硬约束**：
  1. 严格基于提供的年报片段作答，严禁凭记忆编造未在片段中出现的财务数据；
  2. 每条关键数字、事实结论后必须紧跟对应出处编号，如 `[1]` 或 `[2][5]`；
  3. 明确核对金额单位（元 / 万元 / 亿元），做跨公司横向对比时优先以 Markdown 表格呈现并统一单位；
  4. 若某家公司在召回片段中缺失对应指标，必须在表格/正文中明确标注“召回片段未披露”，不得猜测补齐。
- **后处理引用解析**：正则提取回答中实际出现的 `[i]` 编号，标记每个返回出处 `cited: true/false`，供前端默认优先高亮已引用出处，同时允许展开查看“已召回但未引用”的片段。

### 4.5 后端 API 与分栏前端设计（`web/`）
#### 核心 API 契约
| Method & Path | 说明 | 核心请求 / 响应字段 |
| :--- | :--- | :--- |
| `GET /api/health` | 健康检查与索引状态 | `{status, indexed_companies, total_chunks, llm_configured, rerank_enabled}` |
| `GET /api/companies` | 获取已入库公司列表与年报元信息 | `[{company, stock_code, report_year, chunk_count, page_count}]` |
| `POST /api/qa` | 核心问答接口 | Req: `{question, companies?: string[], top_k?: int, per_company_k?: int, use_rerank?: bool, retrieval_mode?: "auto"\|"global"}`<br/>Res: `{answer, mode, detected_companies, citations: [{index, chunk_id, company, report_year, section, page_start, page_end, chunk_type, content, cited, scores}], latency_ms}` |
| `GET /api/chunks/{chunk_id}` | 查看单个 chunk 详情（含前后邻接 chunk 预览） | `{chunk, prev_chunk_id, next_chunk_id}` |

#### 前端交互亮点
- **零构建分栏单页**：左侧对话区 + 顶部/侧边公司筛选标签与快捷示例题（内置典型单公司题与跨公司全景题）；右侧固定出处面板。
- **角标联动**：渲染回答 Markdown 时，将 `[1]`、`[2]` 转为可点击高亮胶囊按钮；点击后右侧面板自动平滑滚动到对应出处卡片并触发高亮脉冲效果。
- **表格原生渲染**：出处卡片内的 Markdown 表格由前端直接渲染为清晰可横向滚动的数据表，方便人工逐数字核对与高质量页面截图。

### 4.6 10 题评测与归因框架（`eval/`）
- **题库格式（`src/finqa/eval/questions.json`）**：
  - 每题包含：`id`、`category`（单公司表格直查 / 业务附注细节 / 风险与战略归纳 / 局部对比 / 全行业全景）、`is_panoramic`、`question`、`target_companies`、`expected_key_points`（核验要点）。
- **自动化跑批（`scripts/run_eval.py`）**：
  - 顺序调用 `QAEngine`，将每题的检索模式、完整召回块清单（`chunk_id / 公司 / 章节 / 页码 / 得分 / 摘要`）、生成答案与耗时写入 `data/eval_outputs/eval_raw.json` 与可读的 `data/eval_outputs/eval_report.md`。
- **统一归因标签**（用于沉淀 `docs/EVAL_SUMMARY.md` 一页结论）：
  - `PASS`（完全正确且出处准确）
  - `PARTIAL`（方向正确但遗漏部分公司或细节）
  - `FAIL_RETRIEVAL`（召回漏块：正确片段未进入 Top-K）
  - `FAIL_TABLE_PARSE`（表格解析错位/单位丢失/跨页断裂）
  - `FAIL_AGGREGATION`（跨公司多表计算、排名或汇总出错）
  - `FAIL_HALLUCINATION`（模型幻觉、口径混淆或错引出处）

---

## 5. 环境配置设计（`.env.example`）

```ini
# LLM 问答模型配置（支持百炼 / 硅基流动 / 智谱 / DeepSeek 等 OpenAI 兼容接口）
LLM_BASE_URL=https://api.siliconflow.cn/v1
LLM_API_KEY=your_llm_api_key
LLM_MODEL=Qwen/Qwen2.5-72B-Instruct

# Embedding 向量模型配置（可与 LLM 同平台，也可独立配置）
EMBEDDING_BASE_URL=https://api.siliconflow.cn/v1
EMBEDDING_API_KEY=your_embedding_api_key
EMBEDDING_MODEL=BAAI/bge-m3
EMBEDDING_BATCH_SIZE=16

# 可选：Rerank 精排模型配置（留空则仅使用 Vector + BM25 + RRF）
RERANK_BASE_URL=
RERANK_API_KEY=
RERANK_MODEL=
```

---

## 6. 测试策略与分阶段实施计划

严格遵循 [AGENTS.md](../AGENTS.md) 规范，**每个里程碑改动均配套自动化测试，确保全部测试通过后提交独立 `git commit`**：

| 阶段 | 目标内容 | 测试与验收重点 | 对应 Commit |
| :---: | :--- | :--- | :--- |
| **M0（当前）** | PRD 与技术方案文档定稿 | 文档完整性与 10 家公司覆盖校验测试 | `docs: add PRD and technical design docs` |
| **M1** | 项目骨架、`pyproject.toml`、配置与数据模型 | 配置加载、`.env` 解析、10 家公司清单与别名单测 | `feat: initialize project skeleton and config` |
| **M2** | 巨潮资讯下载脚本 + 实测拉取 10 份最新年报 PDF | 公告过滤规则单测（Mock HTTP）+ 10 份真实 PDF 完整性校验 | `feat: add cninfo report downloader` |
| **M3** | PDF 解析、表格行列还原、跨页拼接与元数据切块 | 合成/抽样 PDF 表格还原、去重、跨页拼接、章节/页码切块单测 + 真实年报抽检 | `feat: implement PDF parser, table restoration and chunker` |
| **M4** | SQLite + NumPy 向量 + jieba BM25 + RRF + 公司感知路由 + QA 引擎 | 检索融合单测、公司路由单测（单公司/多公司/全景）、Prompt 引用解析与 Mock LLM 集成测试 | `feat: implement hybrid index, company-aware retriever and QA engine` |
| **M5** | FastAPI 服务 + 分栏问答单页前端 + 全量建库联调 | FastAPI 接口契约测试（`TestClient`）+ 浏览器端到端验证与交付截图 | `feat: add FastAPI backend and split-pane QA web UI` |
| **M6** | 录入 10 道评测题（含你指定的业务题）、跑批核验与一页纸结论 | 评测 runner 单测 + 10 题完整跑批归因 + 交付 `EVAL_SUMMARY.md` 与截图 | `feat: add 10-question eval suite and final conclusion report` |
