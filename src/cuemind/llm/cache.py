"""On-disk LLM response cache (SQLite).

The same request (model, temperature, system prompt, user message, schema, repeat index)
always returns the stored response, so runs are resumable and replays are exact. Several
worker processes may share one database file.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any


def request_key(**parts: Any) -> str:
    blob = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _retry(fn, tries: int = 30):
    """Switching to WAL mode needs an exclusive lock and fails at once ("database is locked")
    if another worker opens the file at the same moment; the busy timeout does not cover it."""
    for i in range(tries):
        try:
            return fn()
        except sqlite3.OperationalError as e:
            if "locked" not in str(e) and "busy" not in str(e) or i == tries - 1:
                raise
            time.sleep(0.2 + 0.1 * i)


class ResponseCache:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        def init() -> None:
            with self._conn() as c:
                if c.execute("PRAGMA journal_mode").fetchone()[0].lower() != "wal":
                    c.execute("PRAGMA journal_mode=WAL")
                c.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, value TEXT, "
                          "created REAL)")

        _retry(init)

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=60)

    def get(self, key: str) -> dict | None:
        def q():
            with self._conn() as c:
                return c.execute("SELECT value FROM responses WHERE key=?", (key,)).fetchone()
        row = _retry(q)
        return json.loads(row[0]) if row else None

    def put(self, key: str, value: dict) -> None:
        def w():
            with self._conn() as c:
                c.execute("INSERT OR REPLACE INTO responses VALUES (?, ?, ?)",
                          (key, json.dumps(value, default=str), time.time()))
        _retry(w)

    def __len__(self) -> int:
        with self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM responses").fetchone()[0]
