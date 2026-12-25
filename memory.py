"""按项目保存记录，按录入时间或事件日期查找。"""
import argparse
import sqlite3
from datetime import date
from pathlib import Path

DB = Path(__file__).resolve().with_name("data") / "brain.sqlite3"


def has_event_date(db):
    return any(col[1] == "event_date" for col in db.execute("PRAGMA table_info(records)"))


def parse_date(value):
    try:
        parsed = date.fromisoformat(value)
        if parsed.isoformat() == value:
            return parsed
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("请使用有效的日期 YYYY-MM-DD")


def init(db):
    db.execute("""
        CREATE TABLE IF NOT EXISTS records (
            id INTEGER PRIMARY KEY,
            project TEXT NOT NULL,
            content TEXT NOT NULL,
            source TEXT NOT NULL,
            event_date TEXT,
            saved_at TEXT NOT NULL DEFAULT (datetime('now', '+8 hours') || '+08:00')
        )
    """)
    # 只在写入时升级旧库，已有记录的事件日期保留为空。
    if not has_event_date(db):
        db.execute("ALTER TABLE records ADD COLUMN event_date TEXT")
    # 旧版 CURRENT_TIMESTAMP 只产生 19 位 UTC 文本。带偏移量的值不再转换。
    with db:
        db.execute("""
            UPDATE records SET saved_at = datetime(saved_at, '+8 hours') || '+08:00'
            WHERE length(saved_at) = 19 AND datetime(saved_at) IS NOT NULL
        """)


def save(db, project, content, source, event_date=None):
    """调用者明确要求保存原文时才调用。"""
    values = (project.strip(), content.strip(), source.strip())
    if not all(values):
        raise ValueError("项目、内容、出处不能为空")
    with db:
        cursor = db.execute(
            """INSERT INTO records (project, content, source, event_date, saved_at)
               VALUES (?, ?, ?, ?, datetime('now', '+8 hours') || '+08:00')""",
            (*values, event_date.isoformat() if event_date else None),
        )
    return cursor.lastrowid


def find(db, project, keyword="", timeline=False, *, limit=10):
    """项目名精确匹配。SQLite 的 LIMIT -1 让语义排序能看到全部候选。"""
    # SQLite 先将带偏移量的时间归一为 UTC，再转到北京时间，兼容只读旧库。
    column = "event_date" if has_event_date(db) else "NULL"
    order = "event_day DESC, " if timeline else ""
    return db.execute(f"""
        SELECT id, datetime(saved_at, '+8 hours') AS beijing_time,
               content, source, {column} AS event_day FROM records
        WHERE project = ? AND (instr(content, ?) > 0 OR instr(source, ?) > 0)
        ORDER BY {order}beijing_time DESC, id DESC LIMIT ?
    """, (project.strip(), keyword.strip(), keyword.strip(), limit)).fetchall()


def show(rows):
    if not rows:
        print("没找到匹配记录。可以检查项目名，或去掉关键词。")
    for number, saved_at, content, source, event_day in rows:
        print(f"#{number}  {content}\n    出处：{source}  事件：{event_day or '日期未知'}  保存：{saved_at} 北京时间")


def demo():
    db = sqlite3.connect(":memory:")
    try:
        init(db)
        save(db, "数字大脑", "已选 SQLite，下一步验证跨项目查询。", "开发日志", date(2026, 5, 9))
        save(db, "数字大脑", "已完成需求分析，下一步选存储方式。", "补录旧笔记", date(2026, 5, 6))
        save(db, "数据库课设", "选用 MySQL，已完成查询测试。", "课程笔记")
        print("最近保存的记录（补录的旧笔记排在前面）")
        show(find(db, "数字大脑"))
        print("\n按事件日期查看项目进度（最新事件排在前面）")
        show(find(db, "数字大脑", timeline=True))
        print("演示结束。示例只在内存中运行，没有写入个人库。")
    finally:
        db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action")
    add = commands.add_parser("add", help="手动保存一条记录")
    add.add_argument("project")
    add.add_argument("content")
    add.add_argument("--source", default="手动笔记")
    add.add_argument("--on", type=parse_date, help="事件发生日期 YYYY-MM-DD，留空表示未知")
    search = commands.add_parser("find", help="查最近十条，可指定关键词")
    search.add_argument("project")
    search.add_argument("keyword", nargs="?", default="")
    search.add_argument("--timeline", action="store_true", help="按事件日期倒序，未知排最后")
    args = parser.parse_args()
    if not args.action:
        demo()
        return
    if args.action == "find" and not DB.is_file():
        print("还没有个人记录。先用 add 保存第一条。")
        return
    if args.action == "add":
        DB.parent.mkdir(exist_ok=True)
        db = sqlite3.connect(DB)
    else:
        db = sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)
    try:
        if args.action == "add":
            init(db)
            number = save(db, args.project, args.content, args.source, args.on)
            print(f"记录 #{number} 已保存到 {DB}")
        else:
            show(find(db, args.project, args.keyword, args.timeline))
    except ValueError as error:
        parser.error(str(error))
    finally:
        db.close()


if __name__ == "__main__":
    main()
