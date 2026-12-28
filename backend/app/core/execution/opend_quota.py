"""OpenD 强制刷新查询的跨进程额度。每个账户、每个接口单独计时。"""
from contextlib import closing
from pathlib import Path
import sqlite3
import time

WINDOW = 31.0
LIMIT = 9


def throttled(message):
    text = str(message).lower()
    return any(word in text for word in (
        "频率太高", "频率过高", "頻率太高", "頻率過高", "too frequent", "rate limit", "too many requests",
    ))


class ReadBudget:
    """本机共享短期查询记录。每次调用 SDK 前先提交额度，网络访问在事务外。"""

    def __init__(self, directory: Path, account: int):
        self.file = directory / "opend_reads.sqlite"
        self.account = account

    def reserve(self, method: str, *, cooldown=False):
        self.file.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.file, timeout=2)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS calls (account INTEGER, method TEXT, expiry REAL)")
            now = time.time()
            db.execute("DELETE FROM calls WHERE expiry <= ?", (now,))
            key = self.account, method
            if cooldown:
                db.execute("DELETE FROM calls WHERE account=? AND method=?", key)
                count = LIMIT
            else:
                n, first = db.execute(
                    "SELECT count(*), min(expiry) FROM calls WHERE account=? AND method=?", key
                ).fetchone()
                if n >= LIMIT:
                    return first - now
                count = 1
            db.executemany("INSERT INTO calls VALUES (?,?,?)", [(*key, now + WINDOW)] * count)
            return 0.0
