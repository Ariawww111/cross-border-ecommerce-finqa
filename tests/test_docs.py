"""Validation tests for project planning documents (PRD & Technical Design)."""

from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parent.parent
PRD_PATH = REPO_ROOT / "docs" / "PRD.md"
TECH_DESIGN_PATH = REPO_ROOT / "docs" / "TECH_DESIGN.md"

TARGET_COMPANIES = [
    ("安克创新", "300866"),
    ("赛维时代", "301381"),
    ("华凯易佰", "300592"),
    ("致欧科技", "301376"),
    ("三态股份", "301558"),
    ("跨境通", "002640"),
    ("乐歌股份", "300729"),
    ("吉宏股份", "002803"),
    ("焦点科技", "002315"),
    ("巨星科技", "002444"),
]

BUSINESS_MODEL_TAGS = ["自有品牌", "平台型卖家", "B2B平台", "服务型"]


class TestDesignDocuments(unittest.TestCase):
    def test_prd_exists_and_covers_all_target_companies_and_tags(self) -> None:
        self.assertTrue(PRD_PATH.is_file(), "docs/PRD.md should exist")
        content = PRD_PATH.read_text(encoding="utf-8")
        self.assertGreater(len(content), 800)

        for name, code in TARGET_COMPANIES:
            self.assertIn(name, content, f"PRD missing company: {name}")
            self.assertIn(code, content, f"PRD missing stock code: {code}")

        for tag in BUSINESS_MODEL_TAGS:
            self.assertIn(tag, content, f"PRD missing business model tag: {tag}")

        for keyword in ["20 份", "年报", "半年报", "cninfo.com.cn", "BM25", "跨公司", "一页结论"]:
            self.assertIn(keyword, content, f"PRD missing core keyword: {keyword}")

    def test_tech_design_exists_and_covers_bailian_and_core_modules(self) -> None:
        self.assertTrue(TECH_DESIGN_PATH.is_file(), "docs/TECH_DESIGN.md should exist")
        content = TECH_DESIGN_PATH.read_text(encoding="utf-8")
        self.assertGreater(len(content), 1500)

        required_keywords = [
            "PyMuPDF",
            "pdfplumber",
            "SQLite",
            "NumPy",
            "jieba",
            "RRF",
            "FastAPI",
            "阿里云百炼",
            "dashscope.aliyuncs.com/compatible-mode/v1",
            "text-embedding-v4",
            "qwen-plus",
            "EMBEDDING_BATCH_SIZE=10",
            "report_type",
            "semi_annual",
            "category_bndbg_szsh",
            "model_tags",
            "预估费用",
            "POST /api/qa",
        ]
        for keyword in required_keywords:
            self.assertIn(keyword, content, f"TECH_DESIGN missing keyword: {keyword}")


if __name__ == "__main__":
    unittest.main()
