"""第二阶段：在本机用中文向量查找项目笔记。"""
import argparse
from contextlib import closing
from http.client import HTTPConnection, HTTPException
import json
import math
import sqlite3

import memory


MODEL = "shaw/dmeta-embedding-zh:latest"


def embed(texts):
    """只连接本机 Ollama，不走代理，不自动截断笔记。"""
    body = json.dumps({"model": MODEL, "input": texts, "truncate": False}).encode()
    try:
        with closing(HTTPConnection("127.0.0.1", 11434, timeout=60)) as conn:
            conn.request("POST", "/api/embed", body, {"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status == 404:
                raise RuntimeError(f"请检查本地模型。安装命令为 ollama pull {MODEL}")
            if response.status != 200:
                raise RuntimeError(f"Ollama 返回 HTTP {response.status}，请检查模型和笔记长度。")
            vectors = json.load(response).get("embeddings")
    except (OSError, HTTPException) as exc:
        raise RuntimeError("无法连接本机 Ollama 或请求超时，请启动 Ollama 并用 ollama list 检查模型。") from exc
    if not isinstance(vectors, list) or len(vectors) != len(texts):
        raise ValueError("模型返回的向量数量与输入不一致。")
    return vectors


def cosine(left, right):
    """余弦相似度 = 点积 / 两个向量长度的乘积。"""
    if len(left) != len(right):
        raise ValueError("向量维度不一致。")
    length = math.hypot(*left) * math.hypot(*right)
    if not length or not math.isfinite(length):
        raise ValueError("向量长度无效。")
    return sum(x * y for x, y in zip(left, right)) / length


def search(db, project, query, *, k=3, encoder=embed):
    if not query.strip() or not project.strip() or k < 1:
        raise ValueError("请提供项目、问题和大于零的返回数量。")
    rows = memory.find(db, project, limit=-1)
    if not rows:
        return []
    # 先限定项目，再计算相似度。问题只编码一次，正文分批处理。
    query_vector = encoder([query.strip()])[0]
    results = []
    for start in range(0, len(rows), 16):
        batch = rows[start:start + 16]
        vectors = encoder([row[2] for row in batch])
        for row, vector in zip(batch, vectors, strict=True):
            results.append((cosine(query_vector, vector), row))
    # Python 稳定排序，同分时沿用原来的保存时间倒序。
    return sorted(results, key=lambda pair: pair[0], reverse=True)[:k]


def display(results):
    if not results:
        print("这个项目没有记录，请检查项目名。")
        return
    print("以下为相似度排序，分数不代表答案正确率。")
    for score, row in results:
        print(f"{score:.4f}", end="  ")
        memory.show([row])


def demo():
    query = "怎样把之前写的内容存到硬盘，关掉程序也不丢？"
    with closing(sqlite3.connect(":memory:")) as db:
        memory.init(db)
        for text in [
            "用 SQLite 实现笔记持久化，重启后依然可以读取历史记录。",
            "深度优先搜索通过栈来遍历二叉树。",
            "明天晚上去操场跑步。",
        ]:
            memory.save(db, "示例", text, "模拟笔记")
        print("问题：", query)
        print("连续文本匹配：", len(memory.find(db, "示例", query)), "条")
        print("缩短为关键词「持久化」后：", len(memory.find(db, "示例", "持久化")), "条")
        print("语义检索模型：", MODEL)
        display(search(db, "示例", query))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("demo", help="在内存里对比两种查询方法")
    lookup = commands.add_parser("search", help="只读搜索本地项目")
    lookup.add_argument("project")
    lookup.add_argument("query")
    lookup.add_argument("-k", type=int, default=3, help="返回几条，默认 3")
    args = parser.parse_args()
    try:
        if args.action == "demo":
            demo()
        elif not memory.DB.is_file():
            print("还没有个人记录，请先用 python memory.py add 保存。")
        else:
            with closing(sqlite3.connect(memory.DB.as_uri() + "?mode=ro", uri=True)) as db:
                display(search(db, args.project, args.query, k=args.k))
    except (ValueError, RuntimeError) as exc:
        parser.exit(1, f"检索失败：{exc}\n")


if __name__ == "__main__":
    main()
