"""用可计数的假模型检查到底重算了哪些正文，不需要启动 Ollama。"""
import sqlite3
import tempfile
import unittest
from pathlib import Path

import memory
import semantic
import vector_index as idx


class VectorIndexTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "vectors.sqlite3"
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        memory.init(self.db)
        for text in ["存储", "跑步", "旅行"]:
            memory.save(self.db, "项目", text, "笔记")
        memory.save(self.db, "其他", "隔离", "日记")
        self.seen = []

    def encode(self, texts):
        self.seen.extend(texts)
        return [[1., 0.] if t in ("存储", "怎么保存") else [0., 1.] for t in texts]

    def run_search(self, version="模型A", **kwargs):
        self.seen.clear()
        return idx.search(self.db, "项目", "怎么保存", path=self.path,
                          encoder=self.encode, version=version, **kwargs)

    def test_cold_warm_and_edited(self):
        baseline = semantic.search(self.db, "项目", "怎么保存", encoder=self.encode)
        hits, count = self.run_search()
        self.assertEqual(hits, baseline)
        self.assertEqual(count, 3)
        self.assertNotIn("隔离", self.seen)
        self.assertEqual(self.run_search(), (baseline, 0))
        self.assertEqual(self.seen, ["怎么保存"])
        self.db.execute("UPDATE records SET content='游泳' WHERE content='存储'")
        self.assertEqual(self.run_search()[1], 1)
        self.assertEqual(self.seen, ["怎么保存", "游泳"])

    def test_only_model_or_content_invalidate(self):
        self.run_search()
        self.db.execute("UPDATE records SET source='新来源'")
        self.assertEqual(self.run_search()[1], 0)
        self.assertEqual(self.run_search("模型B")[1], 3)
        self.assertEqual(self.run_search("模型B", rebuild=True)[1], 3)

    def test_add_and_delete(self):
        self.run_search()
        memory.save(self.db, "项目", "新笔记", "摘录")
        self.assertEqual(self.run_search()[1], 1)
        self.db.execute("DELETE FROM records WHERE content='存储'")
        hits, count = self.run_search()
        self.assertEqual(count, 0)
        self.assertNotIn("存储", [row[2] for _, row in hits])

    def test_corrupt_blob_is_rebuilt(self):
        self.run_search()
        db = sqlite3.connect(self.path)
        with db:
            db.execute("UPDATE embeddings SET vector=x'00' WHERE record_id=1")
        db.close()
        self.assertEqual(self.run_search()[1], 1)

    def test_empty_project_skips_encoder_and_cache(self):
        result = idx.search(self.db, "空", "问题", path=self.path, encoder=self.fail)
        self.assertEqual(result, ([], 0))
        self.assertFalse(self.path.exists())
