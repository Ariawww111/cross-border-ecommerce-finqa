# 跨境电商上市公司财报问答知识库（MVP）

面向 10 家深交所跨境电商上市公司（安克创新、赛维时代、华凯易佰、致欧科技、三态股份、跨境通、乐歌股份、吉宏股份、焦点科技、巨星科技）最新一期**年报 + 半年报（共 20 份全文 PDF，3,813 页，12,378 切片）**的混合检索（Vector + BM25 + RRF）带出处财报问答知识库。

## 核心特性
- **20 份官方财报语料**：通过巨潮资讯（`cninfo.com.cn`）自动抓取每家最新 2025 年报 + 2026 半年报全文（支持本地目录导入与 SHA256/PyMuPDF 完整性校验）。
- **4 类业务模式标签分层**：内置 `自有品牌`、`平台型卖家`、`服务型/复合型`、`B2B 平台` 标签，支持前端一键快选、自然语言按标签提问及评测结论分层。
- **表格按行列还原与元数据切块**：基于 `PyMuPDF + pdfplumber` 提取正文并按行列还原 Markdown 表格（支持双行合并表头、左侧纵向合并单元格、跨页续表拼接与金额单位注入），保留 `公司 / 模式标签 / 报告类型 / 年份 / 章节 / 起止页码 / 块类型`。
- **混合索引与三维路由**：本地 SQLite + NumPy 向量索引（1536 维，离线 `text-embedding-async-v2` 异步建库 + 本地断点缓存，在线配对同空间 `text-embedding-v2`）+ `jieba` 金融词典 BM25 + RRF 融合；自动识别公司、模式标签与报告期（防年报/半年报口径串台），跨公司全景题按公司均衡配额召回。
- **精致分栏问答 Web 页面**：FastAPI + 零构建分栏单页，支持默认关闭的 `enable_thinking`（深度思考）页面开关、HTML 表格渲染与点击正文 `[1]` 角标联动高亮右侧出处卡片。

## 交付物与设计文档导航
- **一页纸评测结论**：[docs/EVAL_SUMMARY.md](docs/EVAL_SUMMARY.md)
- **10 题逐题核验与归因明细**：[docs/EVAL_DETAILS.md](docs/EVAL_DETAILS.md)
- **问答页面交付截图**：[单公司 2025 年报问答](docs/screenshots/qa_single_company.png) ｜ [跨公司自有品牌 2026 半年报对比](docs/screenshots/qa_cross_company.png)
- **产品设计文档（PRD）**：[docs/PRD.md](docs/PRD.md)
- **技术方案文档**：[docs/TECH_DESIGN.md](docs/TECH_DESIGN.md)

## 快速开始

### 1. 安装依赖（`uv`）
```powershell
uv sync
```

### 2. 配置阿里云百炼 API Key
```powershell
Copy-Item .env.example .env
# 编辑 .env，填入你的阿里云百炼 API Key（默认 qwen3.8-flash + text-embedding-async-v2 / text-embedding-v2）
```

### 3. 全流程 CLI 命令
```powershell
# 1) 从巨潮资讯下载 10 家最新年报 + 半年报（共 20 份）
uv run python scripts/download_reports.py

# 2) 多进程解析 PDF、按行列还原表格并切块至 data/parsed/
uv run python scripts/parse_reports.py --workers 4

# 3) 构建本地 SQLite + NumPy 向量 + jieba BM25 混合索引（支持断点缓存）
uv run python scripts/build_index.py

# 4) 启动带出处的分栏问答 Web 页面（http://127.0.0.1:8000）
uv run python scripts/run_server.py

# 5) （可选）命令行单次提问或运行 10 题评测基准
uv run python scripts/ask_qa.py "致欧科技 2025 年分地区收入结构是怎样的，欧洲占多少？"
uv run python scripts/run_eval.py
```

### 4. 运行自动化测试
```powershell
uv run pytest
```
