"""第五阶段：从同一批候选比较等权融合、RRF 和可选的交叉编码重排。"""
import argparse
from contextlib import closing
from dataclasses import dataclass, replace
from http.client import HTTPException
import math
from pathlib import Path
import sqlite3
import sys
import tempfile

import hybrid
import memory
from reranker import CrossEncoder


def rrf_score(*ranks, c=60):
    """名次从 1 开始；None 表示没有被该路召回。"""
    if c < 0 or any(r is not None and r < 1 for r in ranks):
        raise ValueError("平滑常数不能为负，名次从 1 开始。")
    return sum(1 / (c + r) for r in ranks if r is not None)


@dataclass
class Candidate:
    hit: hybrid.Hit
    bm_rank: int | None
    vec_rank: int
    rrf: float
    logit: float | None = None


def fuse(hits, c=60):
    # BM25 没有命中的正文不能仅因出现在候选集合内就分到一票。
    def ranks(items, get_score):
        ordered = sorted(items, key=lambda h: (-get_score(h), -h.row[0]))
        return {hit.row[0]: i for i, hit in enumerate(ordered, start=1)}

    bm = ranks((h for h in hits if h.lexical > 0), lambda h: h.lexical)
    vec = ranks(hits, lambda h: h.dense)
    results = []
    for hit in hits:
        rid = hit.row[0]
        a, b = bm.get(rid), vec[rid]
        results.append(Candidate(hit, a, b, rrf_score(a, b, c=c)))
    return sorted(results, key=lambda item: (-item.rrf, item.vec_rank))


def rerank(query, candidates, scorer):
    if not candidates:
        return []
    values = scorer(query, [item.hit.row[2] for item in candidates])
    if len(values) != len(candidates) or not all(math.isfinite(v) for v in values):
        raise ValueError("重排分数数量或数值异常。")
    scored = [replace(item, logit=value) for item, value in zip(candidates, values)]
    return sorted(scored, key=lambda item: item.logit, reverse=True)


def rank(hits, query, *, k=3, pool=10, scorer=None):
    if k < 1 or pool < k:
        raise ValueError("请确保 1 <= 返回数 -k <= 候选数 --pool。")
    candidates = fuse(hits)[:pool]
    if scorer is not None:
        candidates = rerank(query, candidates, scorer)
    return candidates[:k]


def demo(scorer):
    print(f"手算 A(1,5)={rrf_score(1, 5):.8f}  B(2,2)={rrf_score(2, 2):.8f}")
    with tempfile.TemporaryDirectory() as folder, closing(sqlite3.connect(":memory:")) as db:
        memory.init(db)
        for text in hybrid.demo_texts():
            print(f"#{memory.save(db, '示例', text, '模拟笔记')} {text}")
        cuda = "CUDA 12.1 安装教程"
        for q, required in [(cuda, None), (cuda, "12.1"), ("关掉程序怎么保留资料？", None),
                            ("我昨天买的咖啡多少钱？", None)]:
            print(f"\n{q}  必含：{required or '无'}")
            hits = hybrid.search(db, "示例", q, k=sys.maxsize, require=required,
                                 path=Path(folder) / "temp.sqlite3")
            print("等权融合", [h.row[0] for h in hits[:3]])
            fused = fuse(hits)
            print("RRF    ", [x.hit.row[0] for x in fused[:3]])
            if scorer:
                final = rerank(q, fused[:10], scorer)
                print("重排   ", [x.hit.row[0] for x in final[:3]])
        print("咖啡价格没有记录，排名靠前仍然可能与问题无关。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    example = commands.add_parser("demo")
    lookup = commands.add_parser("search")
    for cmd in (example, lookup):
        cmd.add_argument("--rerank", action="store_true", help="加载本地交叉编码器重排")
    lookup.add_argument("project")
    lookup.add_argument("query")
    lookup.add_argument("--require")
    lookup.add_argument("--pool", type=int, default=10)
    lookup.add_argument("-k", type=int, default=3)
    args = parser.parse_args()
    try:
        scorer = CrossEncoder() if args.rerank else None
        if args.action == "demo":
            demo(scorer)
        elif not memory.DB.is_file():
            print("请先用 python memory.py add 保存笔记。")
        else:
            with closing(sqlite3.connect(memory.DB.as_uri() + "?mode=ro", uri=True)) as db:
                hits = hybrid.search(db, args.project, args.query, k=sys.maxsize, require=args.require)
            result = rank(hits, args.query, k=args.k, pool=args.pool, scorer=scorer)
            if not result:
                print("没有符合条件的笔记。")
            for x in result:
                extra = f" | 重排 {x.logit:.4f}" if x.logit is not None else ""
                print(f"BM25 名次 {x.bm_rank or '无'} | 向量名次 {x.vec_rank} | RRF {x.rrf:.6f}{extra}")
                memory.show([x.hit.row])
    except (OSError, HTTPException, sqlite3.Error, ValueError, RuntimeError) as exc:
        parser.exit(1, f"排序失败：{exc}\n")


if __name__ == "__main__":
    main()
