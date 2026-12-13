"""Validation tests for project planning documents (PRD & Technical Design)."""

from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parent.parent
PRD_PATH = REPO_ROOT / "docs" / "PRD.md"
TECH_DESIGN_PATH = REPO_ROOT / "docs" / "TECH_DESIGN.md"

TARGET_COMPANIES = [
    ("安克创新", "300866", "自有品牌"),
    ("赛维时代", "301381", "自有品牌"),
    ("华凯易佰", "300592", "平台型卖家"),
    ("致欧科技", "301376", "自有品牌"),
    ("三态股份", "301558", "服务型/复合型"),
    ("跨境通", "002640", "平台型卖家"),
    ("乐歌股份", "300729", "服务型/复合型"),
    ("吉宏股份", "002803", "平台型卖家"),
    ("焦点科技", "002315", "B2B 平台"),
    ("巨星科技", "002444", "自有品牌"),
]


class TestDesignDocuments(unittest.TestCase):
    def test_prd_exists_and_covers_all_target_companies_and_tags(self) -> None:
        self.assertTrue(PRD_PATH.is_file(), "docs/PRD.md should exist")
        content = PRD_PATH.read_text(encoding="utf-8")
        self.assertGreater(len(content), 500)

        for name, code, tag in TARGET_COMPANIES:
            self.assertIn(name, content, f"PRD missing company: {name}")
            self.assertIn(code, content, f"PRD missing stock code: {code}")
            self.assertIn(tag, content, f"PRD missing business model tag: {tag}")

        for keyword in ["MVP", "cninfo.com.cn", "BM25", "跨公司", "一页结论", "20 份", "半年报", "模式标签"]:
            self.assertIn(keyword, content, f"PRD missing core keyword: {keyword}")

    def test_tech_design_exists_and_covers_core_modules_and_dashscope(self) -> None:
        self.assertTrue(TECH_DESIGN_PATH.is_file(), "docs/TECH_DESIGN.md should exist")
        content = TECH_DESIGN_PATH.read_text(encoding="utf-8")
        self.assertGreater(len(content), 1000)

        required_keywords = [
            "PyMuPDF",
            "pdfplumber",
            "SQLite",
            "NumPy",
            "jieba",
            "RRF",
            "FastAPI",
            "dashscope.aliyuncs.com/compatible-mode/v1",
            "text-embedding-async-v2",
            "text-embedding-v2",
            "qwen3.8-flash",
            "EMBEDDING_BATCH_SIZE=10",
            "semi_annual",
            "category_bndbg_szsh",
            "business_model",
            "POST /api/qa",
            "预估费用",
        ]
        for keyword in required_keywords:
            self.assertIn(keyword, content, f"TECH_DESIGN missing keyword: {keyword}")


if __name__ == "__main__":
    unittest.main()
