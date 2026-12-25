"""验证排名逻辑，测试时无需网络、Ollama 或重排模型。"""
import unittest

from hybrid import Hit
from ranking import fuse, rank, rrf_score


def example():
    return [Hit((1, "", "A"), 5, 0.8, 0), Hit((2, "", "B"), 3, 0.9, 0),
            Hit((3, "", "C"), 0, 0.1, 0)]


class RankingTests(unittest.TestCase):
    def test_hand_calculation(self):
        self.assertAlmostEqual(rrf_score(1, 5), 1 / 61 + 1 / 65)
        self.assertGreater(rrf_score(2, 2), rrf_score(1, 5))
        with self.assertRaises(ValueError):
            rrf_score(0, 2)

    def test_missing_keyword_gives_no_vote(self):
        last = fuse(example())[-1]
        self.assertIsNone(last.bm_rank)
        self.assertAlmostEqual(last.rrf, 1 / 63)

    def test_rescaling_leaves_ranks_unchanged(self):
        hits = example()
        before = [x.rrf for x in fuse(hits)]
        for hit in hits:
            hit.lexical *= 100
        self.assertEqual(before, [x.rrf for x in fuse(hits)])

    def test_pool_before_rerank_then_top_k(self):
        def score(query, texts):
            self.assertEqual(query, "问题")
            self.assertEqual(texts, ["B", "A"])
            return [-4, -2]
        result = rank(example(), "问题", pool=2, k=1, scorer=score)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].hit.row[0], 1)
        self.assertEqual(result[0].logit, -2)

    def test_bad_inputs_and_empty_candidates(self):
        self.assertEqual(rank([], "问题", scorer=self.fail), [])
        with self.assertRaises(ValueError):
            rank(example(), "问题", pool=1, k=2)
        for bad in ([0], [1, 2, float("nan")]):
            with self.assertRaises(ValueError):
                rank(example(), "问题", scorer=lambda q, texts: bad)
