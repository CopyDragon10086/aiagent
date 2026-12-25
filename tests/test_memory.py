"""用独立临时目录运行命令，不碰个人数据库。"""
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest


class MemoryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.db = self.root / "data" / "brain.sqlite3"
        shutil.copyfile(Path(__file__).resolve().parents[1] / "memory.py", self.root / "memory.py")

    def cli(self, *args, code=0):
        result = subprocess.run(
            [sys.executable, "memory.py", *args], cwd=self.root,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            capture_output=True, encoding="utf-8",
        )
        self.assertEqual(result.returncode, code, result.stderr)
        return result.stdout

    def test_demo_and_empty_lookup_leave_no_database(self):
        self.cli()
        self.cli("find", "课设")
        self.assertFalse(self.db.exists())

    def test_persistent_source_search_scoped_to_project(self):
        self.cli("add", "课设", "采用 SQLite", "--source", "开发日志")
        self.cli("add", "个人网站", "采用 MySQL", "--source", "开发日志")
        result = self.cli("find", "课设", "日志")
        self.assertIn("SQLite", result)
        self.assertNotIn("MySQL", result)

    def test_backfill_keeps_two_distinct_orders(self):
        self.cli("add", "课设", "重启测试通过", "--on", "2026-05-09")
        self.cli("add", "课设", "登录异常", "--on", "2026-05-06")
        recent = self.cli("find", "课设")
        self.assertLess(recent.index("登录异常"), recent.index("重启测试通过"))
        events = self.cli("find", "课设", "--timeline")
        self.assertLess(events.index("重启测试通过"), events.index("登录异常"))

    def test_invalid_date_is_rejected(self):
        self.cli("add", "课设", "无效", "--on", "2026-02-29", code=2)
        self.assertFalse(self.db.exists())

    def test_new_records_use_beijing_time(self):
        self.cli("add", "课设", "测试时间")
        db = sqlite3.connect(self.db)
        self.addCleanup(db.close)
        stamp, age = db.execute(
            "SELECT saved_at, (julianday('now') - julianday(saved_at))*86400 FROM records"
        ).fetchone()
        self.assertTrue(stamp.endswith("+08:00"))
        self.assertLess(abs(age), 60)
        self.assertIn(stamp[:19] + " 北京时间", self.cli("find", "课设"))

    def test_old_database_survives_upgrade(self):
        self.db.parent.mkdir()
        db = sqlite3.connect(self.db)
        with db:
            db.execute("""CREATE TABLE records (
                id INTEGER PRIMARY KEY, project TEXT, content TEXT, source TEXT,
                saved_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
            db.execute("INSERT INTO records VALUES (1,'课设','原笔记','日志','2026-05-10 17:00:00')")
        db.close()
        before = self.db.read_bytes()
        self.assertIn("2026-05-11 01:00:00 北京时间", self.cli("find", "课设"))
        self.assertEqual(before, self.db.read_bytes())
        self.cli("add", "课设", "有日期", "--on", "2026-05-06")
        events = self.cli("find", "课设", "--timeline")
        self.assertLess(events.index("有日期"), events.index("原笔记"))
        self.assertIn("2026-05-11 01:00:00 北京时间", events)
        self.assertIn("日期未知", events)
        self.cli("add", "课设", "再次打开")
        db = sqlite3.connect(self.db)
        self.addCleanup(db.close)
        stamps = [r[0] for r in db.execute("SELECT saved_at FROM records ORDER BY id")]
        self.assertEqual(stamps[0], "2026-05-11 01:00:00+08:00")
        self.assertTrue(all(s.endswith("+08:00") for s in stamps))
