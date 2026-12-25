"""第三阶段：在 SQLite 中复用笔记向量，原始笔记只读。
    记录 ID 是否匹配？
        ↓
    正文指纹是否一致？
        ↓
    模型版本是否一致？
        ↓
    向量维度和数据是否有效？
        ↓
    全部满足 → 复用向量
    否则     → 重新计算

"""
import argparse
from contextlib import closing
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
import json
import math
from pathlib import Path
import sqlite3
import struct
import tempfile

import memory
import semantic

CACHE = memory.DB.with_name("vectors.sqlite3")


def model_version():
    """同一个 latest 标签可能指向不同的模型文件。
        取模型版本
    """
    with closing(HTTPConnection("127.0.0.1", 11434, timeout=10)) as conn:
        conn.request("GET", "/api/tags")
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError("无法读取 Ollama 模型列表。")
        for item in json.load(response)["models"]:
            if item["name"] == semantic.MODEL and item.get("digest"):
                return semantic.MODEL + "@" + item["digest"]
    raise RuntimeError(f"请先启动 Ollama 并检查模型 {semantic.MODEL}")


# 创建向量表
def init_cache(cache):
    cache.execute("""
        CREATE TABLE IF NOT EXISTS embeddings (
            record_id INTEGER PRIMARY KEY,
            content_hash TEXT NOT NULL,
            model_version TEXT NOT NULL,
            vector BLOB NOT NULL
        )
    """)


# 判断已有向量是否有效
def read_vector(cache, record_id, fingerprint, version, codec):
    result = cache.execute("""
        SELECT vector FROM embeddings
        WHERE record_id=? AND content_hash=? AND model_version=?
    """, (record_id, fingerprint, version)).fetchone()
    if not result or not isinstance(result[0], bytes) or len(result[0]) != codec.size:
        return None
    vector = codec.unpack(result[0])
    length = math.hypot(*vector)
    if not length or not math.isfinite(length):
        return None
    return vector


# 实现增量索引
def search(db, project, query, *, k=3, path=CACHE, encoder=semantic.embed,
           version=None, rebuild=False):
    """返回 (前 k 条结果, 本次重新编码的正文数)。"""
    if not query.strip() or not project.strip() or k < 1:
        raise ValueError("项目和问题不能为空，k 必须大于零。")
    rows = memory.find(db, project, limit=-1) # # 1. 获取当前项目的原始笔记
    if not rows:
        return [], 0

    # 1. 每次计算问题向量，由它的维度决定每条缓存的字节数。
    version = version or model_version()
    question = encoder([query.strip()])[0]
    length = math.hypot(*question)
    if not length or not math.isfinite(length):
        raise ValueError("问题向量长度无效。")
    codec = struct.Struct(f"<{len(question)}f")
    scores, missing = {}, []

    with closing(sqlite3.connect(path)) as cache:
        init_cache(cache)
        # 2. 只对送入模型的正文做指纹。来源和日期变化不影响向量。
        for record_id, _, text, _, _ in rows:
            fingerprint = sha256(text.encode("utf-8")).hexdigest()
            vector = None if rebuild else read_vector(cache, record_id, fingerprint, version, codec)
            if vector is None:
                missing.append((record_id, text, fingerprint))
            else:
                scores[record_id] = semantic.cosine(question, vector)

        # 3. 只编码缺失项。模型调用在写事务之外，每 16 条提交一次。
        for start in range(0, len(missing), 16):
            batch = missing[start:start + 16]
            encoded = encoder([text for _, text, _ in batch])
            with cache:
                for (record_id, _, fingerprint), vector in zip(batch, encoded, strict=True):
                    if len(vector) != len(question):
                        raise ValueError("模型返回的笔记向量与问题向量维度不同。")
                    blob = codec.pack(*vector)
                    scores[record_id] = semantic.cosine(question, codec.unpack(blob))
                    cache.execute("""
                        INSERT OR REPLACE INTO embeddings
                            (record_id, content_hash, model_version, vector) VALUES (?, ?, ?, ?)
                    """, (record_id, fingerprint, version, blob))

    # 4. 沿用原始笔记顺序，避免命中与未命中的分组改变同分结果。
    scored = [(scores[row[0]], row) for row in rows]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored[:k], len(missing)


def demo():
    with tempfile.TemporaryDirectory() as folder, closing(sqlite3.connect(":memory:")) as db:
        path = Path(folder) / "demo.sqlite3"
        memory.init(db)
        for text in ["SQLite 让笔记在重启后仍能读取。", "用栈遍历二叉树。", "晚上跑步。"]:
            memory.save(db, "示例", text, "模拟笔记")
        for round_no, label in enumerate(["首次", "再次", "修改一条后"], 1):
            if round_no == 3:
                db.execute("UPDATE records SET content='晚上游泳。' WHERE id=3")
            hits, count = search(db, "示例", "关掉程序怎么保留资料？", path=path)
            print(f"{label}：正文重算 {count}，复用 {len(hits)-count}，问题编码 1")
            print(f"  第一名 [{hits[0][0]:.4f}] {hits[0][1][2]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("demo", help="只用临时数据验证复用")
    lookup = commands.add_parser("search", help="查笔记并按需更新本地向量缓存")
    lookup.add_argument("project")
    lookup.add_argument("query")
    lookup.add_argument("-k", type=int, default=3)
    lookup.add_argument("--rebuild", action="store_true", help="强制重算所选项目的全部笔记")
    args = parser.parse_args()
    try:
        if args.action == "demo":
            demo()
        elif not memory.DB.is_file():
            print("请先用 python memory.py add 保存笔记。")
        else:
            with closing(sqlite3.connect(memory.DB.as_uri() + "?mode=ro", uri=True)) as db:
                hits, count = search(db, args.project, args.query, k=args.k, rebuild=args.rebuild)
                print(f"本次重新编码 {count} 条笔记。")
                semantic.display(hits)
    except (OSError, HTTPException, sqlite3.Error, ValueError, RuntimeError) as exc:
        parser.exit(1, f"检索失败，请检查本地 Ollama 和数据文件：{exc}\n")


if __name__ == "__main__":
    main()
