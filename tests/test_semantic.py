"""固定向量验证排序，不依赖本地模型或个人数据库。"""
import sqlite3
import unittest

import memory
import semantic


class SemanticTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        memory.init(self.db)

    def test_cosine_uses_direction(self):
        self.assertAlmostEqual(semantic.cosine([1, 1], [4, 4]), 1)
        self.assertEqual(semantic.cosine([1, 0], [0, 2]), 0)
        self.assertEqual(semantic.cosine([1, 0], [-3, 0]), -1)

    def test_bad_vectors(self):
        for bad in ([0, 0], [1], [float("nan"), 1]):
            with self.assertRaises(ValueError):
                semantic.cosine([1, 0], bad)

    def test_filter_before_encoding_and_rank_beyond_ten(self):
        memory.save(self.db, "学习", "持久化", "第一篇")
        for i in range(18):
            memory.save(self.db, "学习", f"练习{i}", "其他")
        memory.save(self.db, "生活", "其他项目", "个人")
        seen = []

        def encode(texts):
            seen.extend(texts)
            return [[1, 0] if t in ("怎么存", "持久化") else [0, 1] for t in texts]

        self.assertEqual(len(memory.find(self.db, "学习")), 10)
        hits = semantic.search(self.db, "学习", "怎么存", k=2, encoder=encode)
        self.assertEqual([row[2] for score, row in hits], ["持久化", "练习17"])
        self.assertEqual(hits[0][1][3], "第一篇")
        self.assertNotIn("其他项目", seen)
        self.assertEqual(seen.count("怎么存"), 1)

    def test_empty_project_does_not_call_model(self):
        self.assertEqual(semantic.search(self.db, "空项目", "查找", encoder=self.fail), [])

    def test_invalid_search(self):
        for project, text, k in ((" ", "a", 1), ("a", " ", 1), ("a", "a", 0)):
            with self.assertRaises(ValueError):
                semantic.search(self.db, project, text, k=k, encoder=self.fail)
