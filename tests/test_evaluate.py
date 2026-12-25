"""通过手算验证评分程序，测试过程中不调用模型。"""
import math
import unittest

import evaluate


class EvaluationTests(unittest.TestCase):
    def test_missing_second_source(self):
        score = evaluate.metrics(["X", "A"], ["A", "B"])
        self.assertEqual(score["recall"], 0.5)
        self.assertEqual(score["rr"], 0.5)
        self.assertEqual(score["top1"], 0)
        self.assertAlmostEqual(score["ndcg"], (1 / math.log2(3)) / (1 + 1 / math.log2(3)))

    def test_rank_six_is_outside_cutoff(self):
        s = evaluate.metrics(list("ABCDEF"), ["F"])
        self.assertEqual(sum(s.values()), 0)

    def test_ideal_and_missing(self):
        self.assertEqual(sum(evaluate.metrics(["A","B"], ["B","A"]).values()), 4)
        self.assertEqual(sum(evaluate.metrics([], ["B"]).values()), 0)
        self.assertIsNone(evaluate.metrics(["A"], []))

    def test_repeated_hits_invalid(self):
        with self.assertRaises(ValueError):
            evaluate.metrics(["A","A"], ["A","B"])

    def test_latency_includes_unanswerable(self):
        rows = [
            dict(trial=1, scores=evaluate.metrics(["A"], ["A"]), predicted=["A"], ms=5),
            dict(trial=1, scores=None, predicted=["B"], ms=40),
        ]
        summary = evaluate.summarize(rows)
        self.assertEqual(summary["p95_ms"], 40)
        self.assertEqual(summary["unanswered_with_hits"], 1)
        self.assertEqual(summary["recall"], 1)
        self.assertEqual(evaluate.p95(range(1, 101)), 95)

    def test_dataset_has_valid_labels(self):
        notes, cases = evaluate.load_dataset()
        self.assertTrue(notes)
        self.assertTrue(any(not q["gold"] for q in cases))
        self.assertTrue(any(len(q["gold"]) > 1 for q in cases))
