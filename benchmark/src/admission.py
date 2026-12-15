"""Shared execution admission for final refits and all uncached inner folds."""
import os
from contextlib import ExitStack,contextmanager
from core import BASE, checksum, lock, read
from data import PROFILE,check_inputs
from errors import IntegrityError, InfrastructureError

THREAD_ENV = dict(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
BACKENDS = {"rf":"sklearnex-cpu","lgbm":"lightgbm-cpu","ridge":"scikit-learn"}

def set_thread_environment():
    os.environ.update(THREAD_ENV)

def enforce(job, profile, digest):
    model=job.get("model")
    if (model not in BACKENDS or job.get("backend")!=BACKENDS[model]
        or job.get("profile_sha256")!=digest or job.get("environment")!=profile["environment"]):
        raise IntegrityError("Job does not pin the expected execution profile, backend and environment")
    threads=profile["threads"][model]
    if model=="rf":
        threads=profile["rf_family_threads"].get(job["family"],threads)
    if (type(job.get("threads")) is not int or job["threads"]!=threads
        or type(job.get("execution_workers")) is not int or job["execution_workers"]!=1 or profile["workers"]!=1):
        raise IntegrityError("Incompatible estimator thread count or worker allocation")
    hw=profile.get("hardware")
    if hw is not None and job["threads"]>hw["thread_budget"]:
        raise IntegrityError("Job exceeds the available CPU thread budget")
    rf=profile.get("sklearnex")
    if rf!={"target_offload":"auto","allow_fallback_to_host":False,"allow_sklearn_after_onedal":False,
            "required_dispatch":"oneDAL CPU fit and predict"}:
        raise IntegrityError("Unexpected RF backend contract")
    if profile.get("lightgbm")!={"deterministic":True,"force_col_wise":True,"device_type":"cpu"}:
        raise IntegrityError("Unexpected LightGBM contract")
    if not 0 < profile["reserve_runtime_bytes"] <= profile["minimum_start_available_bytes"]:
        raise IntegrityError("Invalid execution memory thresholds")

def selected(job):
    profile=read(PROFILE)
    digest=checksum(PROFILE)
    enforce(job,profile,digest)
    return profile

def check_memory(floor, phase, available=None):
    if available is None:
        import psutil
        available=psutil.virtual_memory().available
    if available<floor:
        raise InfrastructureError(f"{phase}: {available} bytes available, need {floor}")

_delegated=False

@contextmanager
def parallel_slot():
    global _delegated
    if _delegated:
        raise RuntimeError("Nested worker admission")
    _delegated=True
    try:
        yield
    finally:
        _delegated=False

@contextmanager
def execution_slot():
    if _delegated:
        yield
    else:
        with ExitStack() as stack:
            stack.enter_context(lock(BASE/"execution.lock"))
            for n in range(2):
                stack.enter_context(lock(BASE/f"execution_slot_{n}.lock"))
            yield

def admitted_evaluate(job, evaluate, *, mode="final", on_fit=None):
    profile=selected(job)
    if any(os.environ.get(k)!=v for k,v in THREAD_ENV.items()):
        raise InfrastructureError("Set the pinned thread environment before importing numerical libraries")
    # Independent child processes already hold a numbered lease within the parent batch lock.
    try:
        with execution_slot():
            check_inputs()
            check_memory(profile["minimum_start_available_bytes"],"Before load and preprocessing")
            def fit_gate():
                check_inputs()
                check_memory(profile["reserve_runtime_bytes"],"Immediately before fit")
                if on_fit is not None:
                    on_fit()
            result=evaluate(job,mode=mode,on_fit=fit_gate)
            check_inputs()
            return result
    except OSError as exc:
        raise InfrastructureError("A local I/O error prevented execution") from exc

