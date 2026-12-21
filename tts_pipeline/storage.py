from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


class RunLock:
    """An OS lock is released on crash; a leftover file is harmless."""

    def __init__(self, path):
        self.path = Path(path)

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a+b")
        try:
            self.handle.seek(0)
            if not self.handle.read(1):
                self.handle.write(b"0")
                self.handle.flush()
            self.handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.handle.close()
            raise RuntimeError(f"Output directory is already in use: {self.path.parent}") from exc
        return self

    def __exit__(self, *args):
        if os.name == "nt":
            import msvcrt
            self.handle.seek(0)
            msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        self.handle.close()


class Ledger:
    """Only the coordinator owns this connection, never a GPU worker."""

    def __init__(self, path, fingerprint, jobs, retry_failed=True):
        self.db = sqlite3.connect(str(path))
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, status TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
                path TEXT, frames INTEGER, sample_rate INTEGER, bytes INTEGER, error TEXT);
        """)
        previous = self.db.execute("SELECT value FROM meta WHERE key='fingerprint'").fetchone()
        if previous and previous[0] != fingerprint:
            self.db.close()
            raise ValueError("Input/model/voice/generation settings changed. Use a different output.dir; existing results were not overwritten.")
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO meta VALUES ('fingerprint', ?)", (fingerprint,))
            self.db.executemany("INSERT OR IGNORE INTO jobs(id,status) VALUES (?, 'pending')", ((job["job_id"],) for job in jobs))
            self.db.execute("UPDATE jobs SET status='pending', attempts=0 WHERE status='running'")
            if retry_failed:
                self.db.execute("UPDATE jobs SET status='pending', attempts=0 WHERE status='failed'")

    def recover_outputs(self):
        import soundfile as sf
        invalid = []
        for row in self.db.execute("SELECT * FROM jobs WHERE status='success'"):
            try:
                path = Path(row["path"])
                info = sf.info(str(path))
                valid = (path.stat().st_size == row["bytes"] and info.frames == row["frames"]
                         and info.samplerate == row["sample_rate"] and info.channels == 1 and info.frames > 0)
            except (OSError, RuntimeError):
                valid = False
            if not valid:
                invalid.append((row["id"],))
        with self.db:
            self.db.executemany("UPDATE jobs SET status='pending', attempts=0, error='Missing or invalid output' WHERE id=?", invalid)
        return len(invalid)

    def pending_ids(self):
        return {row[0] for row in self.db.execute("SELECT id FROM jobs WHERE status='pending'")}

    def start(self, jobs):
        with self.db:
            self.db.executemany("UPDATE jobs SET status='running', attempts=attempts+1, error=NULL WHERE id=?", ((j["job_id"],) for j in jobs))

    def succeed(self, result):
        with self.db:
            self.db.execute("UPDATE jobs SET status='success', path=?, frames=?, sample_rate=?, bytes=?, error=NULL WHERE id=?",
                            (result["path"], result["frames"], result["sample_rate"], result["bytes"], result["job_id"]))

    def fail(self, job_id, error, max_retries):
        attempts = self.db.execute("SELECT attempts FROM jobs WHERE id=?", (job_id,)).fetchone()[0]
        retry = attempts <= max_retries
        with self.db:
            self.db.execute("UPDATE jobs SET status=?, error=? WHERE id=?", ("pending" if retry else "failed", error, job_id))
        return retry

    def finished_rows(self):
        return {row["id"]: dict(row) for row in self.db.execute(
            "SELECT id, status, path, frames, sample_rate FROM jobs WHERE status IN ('success', 'failed')")}

    def rows(self):
        return {row["id"]: dict(row) for row in self.db.execute("SELECT * FROM jobs")}

    def close(self):
        self.db.close()
