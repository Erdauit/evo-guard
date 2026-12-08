"""SQLite response cache shared by threads and sandbox subprocesses.

Thousands of candidate guards are evaluated on the same dev prompts, so identical model
calls (e.g. Llama Guard on a given prompt, or the same judge prompt) are answered from disk.
The cache stores the original latency/token counts so cost and latency stay honest.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path


class DiskCache:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), timeout=60, check_same_thread=False)
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT NOT NULL, created REAL)"
            )
            self._conn.commit()

    def get(self, key: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM cache WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def set(self, key: str, value: dict) -> None:
        payload = json.dumps(value, ensure_ascii=False)
        for attempt in range(5):
            try:
                with self._lock:
                    self._conn.execute(
                        "INSERT OR REPLACE INTO cache (key, value, created) VALUES (?, ?, ?)",
                        (key, payload, time.time()),
                    )
                    self._conn.commit()
                return
            except sqlite3.OperationalError:  # database is locked by another process
                time.sleep(0.2 * (attempt + 1))

    def __len__(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]

    def close(self) -> None:
        with self._lock:
            self._conn.close()


_INSTANCES: dict[str, DiskCache] = {}
_INSTANCES_LOCK = threading.Lock()


def get_cache(path: str | Path | None) -> DiskCache | None:
    """One DiskCache per path per process."""
    if not path:
        return None
    key = str(Path(path).resolve())
    with _INSTANCES_LOCK:
        if key not in _INSTANCES:
            _INSTANCES[key] = DiskCache(key)
        return _INSTANCES[key]
