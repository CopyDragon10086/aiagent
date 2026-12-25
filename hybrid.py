"""第四阶段：BM25 词项检索和本地向量检索。"""
import argparse
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from http.client import HTTPException
import math
from pathlib import Path
import re
import sqlite3
import sys
import tempfile

import memory
import vector_index


def tokens(text):
    """英文标识符和点分版本号保持完整，中文按相邻两个字切分。"""
    parts = re.findall(r"[a-z0-9_]+(?:\.[a-z0-9_]+)*|[\u4e00-\u9fff]+", text.lower())
    for part in parts:
        if part.isascii() or len(part) == 1:
            yield part
        else:
            for i in range(len(part) - 1):
                yield part[i:i + 2]

# TF、IDF、文档长度归一化,实现bm25
def bm25(rows, query, k1=1.5, b=0.75):
    """每篇笔记只算正文。词频用 Counter，文档频率按每篇出现一次统计。"""
    docs = {row[0]: Counter(tokens(row[2])) for row in rows}
    n = len(docs)
    if not n:
        return {}
    avg_len = sum(doc.total() for doc in docs.values()) / n or 1
    df = Counter(term for doc in docs.values() for term in doc)
    terms = dict.fromkeys(tokens(query))
    scores = {}
    for rid, doc in docs.items():
        penalty = k1 * (1 - b + b * doc.total() / avg_len)
        score = 0.0
        for term in terms:
            tf = doc[term]
            if tf:
                idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
                score += idf * tf * (k1 + 1) / (tf + penalty)
        scores[rid] = score
    return scores

# 使用 dataclass 组织检索结果
@dataclass
class Hit:
    row: tuple
    lexical: float
    dense: float | None
    score: float

# 多路检索与分数融合
def search(db, project, query, *, mode="hybrid", k=3, require=None, path=vector_index.CACHE,
           retrieve=vector_index.search):
    if mode not in ("bm25", "vector", "hybrid") or not project.strip() or not query.strip() or k < 1:
        raise ValueError("请检查模式、项目、问题及返回数量。")
    if mode == "bm25":
        rows = memory.find(db, project, limit=-1)
        dense = {}
    else:
        # 两路使用同一批记录，先取全部再融合，避免目标笔记提前落选。
        ranked, _ = retrieve(db, project, query, k=sys.maxsize, path=path)
        rows = [row for _, row in ranked]
        dense = {row[0]: score for score, row in ranked}
    # 明确指定的词是硬条件。未指定时，不猜测小数、价格或版本号的含义。
    if require: # 指定检索
        required = set(tokens(require))
        if not required:
            raise ValueError("必含词需要有中文、英文或数字。")
        rows = [row for row in rows if required.issubset(tokens(row[2]))]
    lexical = bm25(rows, query) if mode != "vector" else {}
    peak = max(lexical.values(), default=0)
    results = []
    for row in rows:
        word = lexical.get(row[0], 0.0)
        similarity = dense.get(row[0])
        if mode == "bm25":
            if not word:
                continue
            score = word
        elif mode == "vector":
            score = similarity
        else:
            # 仅作对照实验的简单融合基线，权重尚未调优。
            score = 0.5 * (word / peak) + 0.5 * similarity if peak else similarity
        results.append(Hit(row, word, similarity, score))
    return sorted(results, key=lambda hit: hit.score, reverse=True)[:k]


# 展示各检索器的实际分数
def show(hits, mode):
    if not hits:
        print("没有匹配的候选笔记。")
        return
    for hit in hits:
        details = []
        if mode != "vector":
            details.append(f"BM25 {hit.lexical:.4f}")
        if mode != "bm25":
            details.append(f"余弦 {hit.dense:.4f}")
        if mode == "hybrid":
            details.append(f"融合 {hit.score:.4f}")
        print(" | ".join(details))
        memory.show([hit.row])


def demo_texts():
    return [
        "CUDA 12.1：实验室旧显卡环境配置记录。",
        "CUDA 12.4 安装教程：下载驱动并设置环境变量。",
        "CUDA 12.6 安装教程：验证显卡驱动。",
        "用 SQLite 实现笔记持久化，重启后仍能读取历史记录。",
        "二叉树的深度优先遍历可以用栈实现。",
        "CUDA 12.10：模拟版本号，用于测试前缀误匹配。",
    ]


def demo():
    texts = demo_texts()
    with tempfile.TemporaryDirectory() as folder, closing(sqlite3.connect(":memory:")) as db:
        memory.init(db)
        path = Path(folder) / "demo.sqlite3"
        for text in texts:
            number = memory.save(db, "示例", text, "模拟笔记")
            print(f"#{number} {text}")
        for q in ["CUDA 12.1 安装教程", "关掉程序怎么保留资料？", "我昨天买的咖啡多少钱？"]:
            print(f"\n问题：{q}   分词：{list(tokens(q))}")
            for mode in ("bm25", "vector", "hybrid"):
                hits = search(db, "示例", q, mode=mode, path=path)
                order = " > ".join(f"#{h.row[0]} ({h.score:.4f})" for h in hits)
                print(f"{mode:7}  {order or '无匹配'}")
                if mode == "hybrid" and hits:
                    print("混合首条：", hits[0].row[2])
            if "12.1" in q:
                exact = search(db, "示例", q, require="12.1", path=path)
                print("加 --require 12.1 后：", [hit.row[2] for hit in exact])
        print("\n最后一题库中没有答案。相似度排名不能证明有证据。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("demo", help="只用模拟数据对照三种排名")
    lookup = commands.add_parser("search", help="在指定项目里查找笔记")
    lookup.add_argument("project")
    lookup.add_argument("query")
    lookup.add_argument("--require", help="正文必须包含指定的全部词项，例如 12.1")
    lookup.add_argument("--mode", choices=["bm25", "vector", "hybrid"], default="hybrid")
    lookup.add_argument("-k", type=int, default=3)
    args = parser.parse_args()
    try:
        if args.action == "demo":
            demo()
        elif not memory.DB.is_file():
            print("请先用 python memory.py add 保存笔记。")
        else:
            with closing(sqlite3.connect(memory.DB.as_uri() + "?mode=ro", uri=True)) as db:
                hits = search(db, args.project, args.query, mode=args.mode, k=args.k,
                              require=args.require)
                print("以下为候选笔记，请核对原文。")
                show(hits, args.mode)
    except (OSError, HTTPException, sqlite3.Error, ValueError, RuntimeError) as exc:
        parser.exit(1, f"检索失败：{exc}。纯关键词模式可使用 --mode bm25。\n")


if __name__ == "__main__":
    main()
