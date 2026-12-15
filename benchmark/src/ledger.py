import contextlib
import sqlite3
import time
from core import read, checksum, identity

class Ledger:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS jobs (
                  id TEXT PRIMARY KEY, label TEXT, state TEXT, updated REAL, detail TEXT);
                CREATE TABLE IF NOT EXISTS events (
                  event INTEGER PRIMARY KEY, id TEXT, state TEXT, time REAL, detail TEXT);
            """)

    @contextlib.contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        try:
            db.execute("PRAGMA synchronous=FULL")
            db.row_factory = sqlite3.Row
            yield db
        finally:
            db.close()

    def update(self, job, label, state, detail="", cap=None):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if state == "running" and cap is not None:
                attempts = db.execute("SELECT COUNT(*) FROM events WHERE state='running'").fetchone()[0]
                if attempts >= cap:
                    raise RuntimeError(f"Fit limit {cap} reached")
            values = job, state, time.time(), detail
            db.execute("INSERT INTO jobs VALUES (?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
                       "state=excluded.state,updated=excluded.updated,detail=excluded.detail", (job,label,*values[1:]))
            db.execute("INSERT INTO events(id,state,time,detail) VALUES (?,?,?,?)", values)
            db.commit()

    def rows(self, table="jobs"):
        if table not in ("jobs", "events"):
            raise ValueError(table)
        with self.connect() as db:
            return [dict(row) for row in db.execute(f"SELECT * FROM {table}")]

    def state(self, job):
        with self.connect() as db:
            row=db.execute("SELECT state FROM jobs WHERE id=?", (job,)).fetchone()
        return row[0] if row else None

FILES = {"config.json", "metrics.json", "predictions.parquet", "dispatch.log"}

def committed(folder, job):
    try:
        record = read(folder/"commit.json")
        return (record["id"] == job
                and identity(read(folder/"config.json")) == job
                and set(record["hashes"]) == FILES
                and all(checksum(folder/name) == digest for name,digest in record["hashes"].items()))
    except (OSError, ValueError, KeyError, TypeError):
        return False

def recovery_state(ledger, folder, job, label):
    state = ledger.state(job)
    if committed(folder,job):
        if state != "completed":
            ledger.update(job,label,"completed","Recovered valid artifact commit")
        return "completed"
    if state == "completed":
        ledger.update(job,label,"invalidated","Missing or invalid artifact commit")
        return "invalidated"
    if state == "running":
        ledger.update(job,label,"interrupted","Prior worker lost its OS lock")
        return "interrupted"
    return state

