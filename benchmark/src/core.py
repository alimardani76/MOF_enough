import contextlib
import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parent

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

def identity(value):
    return hashlib.sha256(canonical(value)).hexdigest()

def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def atomic(path, write):
    path = path.resolve()
    if BASE.resolve() not in path.parents:
        raise ValueError(f"Output outside engineering workspace: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".partial")
    os.close(fd)
    temp = Path(name)
    try:
        write(temp)
        with temp.open("r+b") as stream:
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)

def save(path, value):
    atomic(path, lambda p: p.write_bytes(canonical(value) + b"\n"))

def table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    def write(p):
        with p.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    atomic(path, write)

@contextlib.contextmanager
def lock(path):
    if BASE.resolve() not in path.resolve().parents:
        raise ValueError("Lock outside candidate workspace")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if path.stat().st_size==0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name=="nt":
            import msvcrt
            acquire=lambda:msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            release=lambda:msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            acquire=lambda:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
            release=lambda:fcntl.flock(stream,fcntl.LOCK_UN)
        try:
            acquire()
        except OSError as exc:
            raise RuntimeError(f"Active lock: {path.name}") from exc
        try:
            yield
        finally:
            stream.seek(0)
            release()
