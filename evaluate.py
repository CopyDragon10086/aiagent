"""第六阶段：只在临时示例库运行本地检索对照实验。
    加载模拟知识库
       ↓
读取测试问题与标注
       ↓
初始化临时数据库
       ↓
模型预热与向量索引构建
       ↓
遍历评测问题
       │
       ├── BM25
       ├── 向量检索
       ├── 加权混合检索
       ├── RRF
       └── RRF + Rerank
              │
              ▼
       保存每个问题的 Top-5
              ↓
       与 Ground Truth 对比
              ↓
       计算检索指标与延迟
              ↓
       汇总报告与失败案例

"""
import argparse
from contextlib import closing
import json
import math
from pathlib import Path
import random
import sqlite3
from statistics import mean
import sys
import tempfile
from time import perf_counter

import hybrid
import memory
import ranking
import reranker
import vector_index

FOLDER = Path(__file__).resolve().parent / "evaluation"
METHODS = ("bm25", "vector", "hybrid", "rrf", "rerank")


# 读取评测集、验证标注
def load_dataset():
    notes = json.loads((FOLDER / "notes.json").read_text(encoding="utf-8"))
    cases = json.loads((FOLDER / "cases.json").read_text(encoding="utf-8"))
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("题号重复")
    for case in cases:
        gold = case["gold"]
        if not set(gold) <= notes.keys() or len(set(gold)) != len(gold):
            raise ValueError(f"{case['id']} 标注中存在未知或重复的笔记编号")
    return notes, cases


# Recall、RR、nDCG 计算
def metrics(predicted, gold, k=5):
    """有答案题逐题打分。无答案题单列，避免对空集合计算召回率。"""
    if not gold:
        return None
    if k < 1 or len(predicted) != len(set(predicted)):
        raise ValueError("k 必须为正，返回的笔记编号不能重复")
    ranks = [i for i, doc in enumerate(predicted[:k], 1) if doc in gold]
    dcg = sum(1 / math.log2(i + 1) for i in ranks)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(k, len(gold)) + 1))
    return dict(recall=len(ranks) / len(gold), rr=1 / ranks[0] if ranks else 0,
                ndcg=dcg / ideal, top1=int(1 in ranks))

# 性能指标计算
def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


# 统一不同检索算法的调用接口
def retrieve(db, path, query, method, scorer, pool, require=None):
    """这里仅接收查询文本和可选的显式过滤词，不接触标准答案。"""
    use_ranks = method in ("rrf", "rerank")
    hits = hybrid.search(db, "练习", query, path=path, require=require,
                         k=sys.maxsize if use_ranks else 5,
                         mode="hybrid" if use_ranks else method)
    if use_ranks:
        candidates = ranking.rank(hits, query, pool=pool, k=5,
                                  scorer=scorer if method == "rerank" else None)
        hits = [item.hit for item in candidates]
    return [hit.row[0] for hit in hits]


# 批量执行评测任务
def run(notes, cases, repeats, pool):
    version = vector_index.model_version()
    scorer = reranker.CrossEncoder()
    rng = random.Random(42)
    results = []
    with tempfile.TemporaryDirectory() as tmp, closing(sqlite3.connect(":memory:")) as db:
        memory.init(db)
        path = Path(tmp) / "vectors.sqlite3"
        ids = {memory.save(db, "练习", text, "模拟笔记"): key for key, text in notes.items()}
        for method in METHODS:
            retrieve(db, path, "预热查询", method, scorer, pool)
        for trial in range(repeats):
            tasks = [(q, m) for q in cases for m in METHODS]
            rng.shuffle(tasks)
            for case, method in tasks:
                start = perf_counter()
                rows = retrieve(db, path, case["query"], method, scorer, pool)
                ms = (perf_counter() - start) * 1000
                predicted = [ids[i] for i in rows]
                results.append(dict(trial=trial + 1, id=case["id"], method=method,
                                    predicted=predicted, ms=round(ms, 4),
                                    scores=metrics(predicted, case["gold"])))
            print(f"完成第 {trial+1}/{repeats} 轮", flush=True)
        # 单独查一次过滤对照，不能把人工标注的必要词算成模型本身的收益。
        filtered = {}
        for case in cases:
            if case.get("require"):
                rows = retrieve(db, path, case["query"], "rerank", scorer, pool, case["require"])
                filtered[case["id"]] = [ids[i] for i in rows]
    return dict(model=version, reranker=reranker.REPO, revision=reranker.REV,
                pool=pool, repeats=repeats, runs=results, filtered=filtered)


 # 汇总多轮实验数据
def summarize(runs):
    valid = [r["scores"] for r in runs if r["scores"] is not None]
    averages = {key: mean(s[key] for s in valid) for key in ("recall", "rr", "ndcg", "top1")}
    averages["p95_ms"] = p95([r["ms"] for r in runs])
    averages["unanswered_with_hits"] = sum(bool(r["predicted"]) for r in runs
                                          if r["scores"] is None and r["trial"] == 1)
    return averages


# 输出实验报告
def report(data, cases):
    runs = data["runs"]
    print("方法       Recall@5  MRR@5   nDCG@5  Top1    P95(ms)  无答案但返回候选(首轮)")
    for method in METHODS:
        s = summarize([r for r in runs if r["method"] == method])
        print(f"{method:9} {s['recall']:.4f}    {s['rr']:.4f}  {s['ndcg']:.4f}  "
              f"{s['top1']:.4f}  {s['p95_ms']:7.2f}  {s['unanswered_with_hits']}")
    first = {(r["id"], r["method"]): r for r in runs if r["trial"] == 1}
    for q in cases:
        if q["gold"]:
            a, b = (first[q["id"], m]["scores"]["rr"] for m in ("rrf", "rerank"))
            if a != b:
                print(f"{q['id']} RR@5 {a:.3f} -> {b:.3f}  {q['query']}")
    subset = [q for q in cases if q["id"] in data["filtered"]]
    before = sum(first[q["id"], "rerank"]["scores"]["top1"] for q in subset)
    after = sum(metrics(data["filtered"][q["id"]], q["gold"])["top1"] for q in subset)
    print(f"首轮指定必含词对照，重排首条命中 {before}/{len(subset)} -> {after}/{len(subset)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--pool", type=int, default=10)
    parser.add_argument("--output", type=Path, default=memory.DB.parent / "evaluation.json")
    args = parser.parse_args()
    if args.pool < 5 or args.repeats < 1 or args.output.suffix.lower() != ".json":
        parser.error("pool 至少为 5，重复次数至少为 1，结果文件应为 .json")
    notes, cases = load_dataset()
    result = run(notes, cases, args.repeats, args.pool)
    report(result, cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("逐题结果", args.output)


if __name__ == "__main__":
    main()
