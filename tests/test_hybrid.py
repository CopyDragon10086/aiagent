"""固定候选和向量分数，分别验证词项匹配、分数融合、硬条件。"""
import math
import sqlite3
import unittest

import hybrid
import memory


class HybridTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        memory.init(self.db)
        for text in ["CUDA 12.1 配置", "CUDA 12.10 安装教程", "保存笔记"]:
            memory.save(self.db, "测试", text, "资料")
        memory.save(self.db, "其他", "CUDA 12.1 安装教程", "无关")

    @staticmethod
    def dense(db, project, query, *, k, path):
        scores = {1: 0.75, 2: 0.8, 3: 0.1}
        pairs = [(scores[row[0]], row) for row in memory.find(db, project)]
        return sorted(pairs, reverse=True)[:k], 0

    def lookup(self, query, **opts):
        return hybrid.search(self.db, "测试", query, retrieve=self.dense, **opts)

    def test_tokens(self):
        self.assertEqual(list(hybrid.tokens("CUDA 12.1.0 错误码 ERR_503")),
                         ["cuda", "12.1.0", "错误", "误码", "err_503"])

    def test_bm25_matches_manual_calculation(self):
        scores = hybrid.bm25([(1, "", "a a"), (2, "", "b c")], "a")
        self.assertAlmostEqual(scores[1], math.log(2) * 2 * 2.5 / 3.5)
        self.assertEqual(scores[2], 0)

    def test_keyword_only_does_not_use_model(self):
        hits = hybrid.search(self.db, "测试", "12.1", mode="bm25", retrieve=self.fail)
        self.assertEqual([h.row[0] for h in hits], [1])
        self.assertIsNone(hits[0].dense)

    def test_fusion_can_change_winner(self):
        self.assertEqual(self.lookup("12.1", mode="vector")[0].row[0], 2)
        winner = self.lookup("12.1", k=1)[0]
        self.assertEqual(winner.row[0], 1)
        self.assertAlmostEqual(winner.score, 0.875)

    def test_required_term_filters_before_final_limit(self):
        for mode in ("hybrid", "vector", "bm25"):
            hits = self.lookup("CUDA 安装教程", mode=mode, k=1, require="12.1")
            self.assertEqual([h.row[0] for h in hits], [1])
            self.assertFalse(self.lookup("CUDA", mode=mode, require="12.9"))

    def test_no_overlap_preserves_semantic_order(self):
        self.assertFalse(self.lookup("硬盘", mode="bm25"))
        self.assertEqual(self.lookup("硬盘"), self.lookup("硬盘", mode="vector"))

    def test_empty_and_invalid(self):
        self.assertEqual(hybrid.search(self.db, "空", "x", retrieve=self.dense), [])
        for opts in ({"k": 0}, {"mode": "unknown"}, {"require": "!"}):
            with self.assertRaises(ValueError):
                self.lookup("CUDA", **opts)
