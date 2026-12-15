"""Read the preserved Phase 2B inputs. All new outputs use core.BASE."""
from contextlib import contextmanager
import threading
import psutil
from core import ROOT, checksum, read
from errors import IntegrityError

from core import BASE
import os

CONTEXT=os.environ.get("PAPER5_CONTEXT","production")
if CONTEXT not in ("production","certification"):
    raise ValueError("Invalid Paper 5 execution context")
SOURCE=BASE/"data/revision_data.csv"
COLUMNS=BASE/"data/column_manifest.json"
DATA_ROOT=BASE/("data" if CONTEXT=="production" else "certification/data")
CACHE=DATA_ROOT/"frozen.parquet"
META=DATA_ROOT/"cache_identity.json"
ENVIRONMENT=BASE/"runtime"/CONTEXT/"environment.json"
PROFILE=ENVIRONMENT.with_name("profile.json")
SPLITS=BASE/("splits" if CONTEXT=="production" else "certification/splits")
PRECISION = "f64-storage-f64-median-f32-input-f64-truth-v1"

def project(manifest, family, target):
    spec=manifest["descriptor_families"][family]
    return list(dict.fromkeys(["filename","Crystalnet",target,*spec["num"],*spec["cat"]]))

_active=None

def input_digests(meta):
    return {CACHE:meta["cache_sha256"],COLUMNS:meta["manifest_sha256"],SOURCE:meta["source_sha256"]}

def check_inputs():
    if _active is not None:
        _active[1].check()

def verify_inputs(job):
    if _active is not None:
        meta,guard=_active
        guard.check()
        if job["input"]!=meta:
            raise IntegrityError("Job input metadata differs from the active input lease")
        return meta
    meta=read(META)
    if job["input"]!=meta:
        raise IntegrityError("Job input metadata differs from the frozen source")
    for path,digest in input_digests(meta).items():
        if checksum(path)!=digest:
            raise IntegrityError(f"Input hash mismatch: {path.name}")
    return meta

@contextmanager
def frozen_inputs(job, *, protected=(),extra_digests=None):
    global _active
    from input_guard import InputGuard
    if _active is not None:
        raise IntegrityError("Input leases cannot be nested")
    meta=read(META)
    if meta!=job["input"]:
        raise IntegrityError("Job input configuration differs from the frozen manifest")
    expected={**input_digests(meta),META:checksum(META),**(extra_digests or {})}
    guard=InputGuard(expected,protected)
    with guard.hold():
        if read(META)!=meta:
            raise IntegrityError("Input metadata changed before lease acquisition")
        _active=(meta,guard)
        try:
            yield guard
        finally:
            _active=None

class Sample:
    def __init__(self):
        self.done=threading.Event()
        self.process=psutil.Process()
        self.peak=0
        self.available=psutil.virtual_memory().available

    def measure(self):
        rss=0
        for process in [self.process,*self.process.children(recursive=True)]:
            try:
                rss+=process.memory_info().rss
            except psutil.Error:
                pass
        self.peak=max(self.peak,rss)
        self.available=min(self.available,psutil.virtual_memory().available)

    def __enter__(self):
        self.measure()
        def poll():
            while not self.done.wait(.1):
                self.measure()
        self.thread=threading.Thread(target=poll)
        self.thread.start()
        return self

    def __exit__(self,*_):
        self.done.set()
        self.thread.join()
        self.measure()


def lease_receipt():
    if _active is None:
        raise IntegrityError("Cannot delegate an unverified dataset")
    meta,guard=_active
    guard.check(all_paths=True)
    return dict(meta=meta, signatures={str(p):sig for p,sig in guard.signatures.items()})

@contextmanager
def delegated_inputs(job,receipt):
    """A child takes its own read-only leases on the parent's startup-verified files."""
    global _active
    from contextlib import ExitStack
    from pathlib import Path
    from input_guard import InputGuard,deny_mutation
    if _active is not None or job["input"]!=receipt["meta"]:
        raise IntegrityError("Unexpected delegated input lease")
    signatures={Path(p):tuple(sig) for p,sig in receipt["signatures"].items()}
    guard=InputGuard({**input_digests(job["input"]),META:"parent-verified"},signatures)
    if guard.signatures!=signatures:
        raise IntegrityError("Delegated input fingerprints differ from the parent receipt")
    with ExitStack() as stack:
        for p in sorted(guard.paths):
            stack.enter_context(deny_mutation(p))
        guard.check(all_paths=True)
        _active=(receipt["meta"],guard)
        try:
            yield
        finally:
            _active=None
            guard.check(all_paths=True)
