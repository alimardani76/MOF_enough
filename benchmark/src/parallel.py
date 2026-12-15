"""Run at most two eligible fixed refits in independent main-thread processes."""
from contextlib import ExitStack,redirect_stdout,redirect_stderr
import multiprocessing as mp
import os
import time
from core import BASE,lock,identity
from errors import InfrastructureError

def slot_path(i):
    return BASE/f"execution_slot_{i}.lock"

def assert_no_orphans():
    # A previous supervisor may have exited before a worker saw its liveness signal.
    with lock(BASE/"execution.lock"),ExitStack() as stack:
        for i in range(2):
            stack.enter_context(lock(slot_path(i)))

def worker(job,area,number,receipt,parent_identity):
    from pathlib import Path
    from admission import parallel_slot,set_thread_environment
    from data import delegated_inputs
    from engine import run
    from threading import Thread
    import psutil
    set_thread_environment()
    pid,birth=parent_identity
    def watchdog():
        while True:
            try:
                p=psutil.Process(pid)
                if p.create_time()!=birth or not p.is_running():
                    os._exit(86)
            except psutil.Error:
                os._exit(86)
            time.sleep(.25)
    Thread(target=watchdog,daemon=True).start()
    path=area/"execution_logs"/f"{job['label']}.log"
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a",encoding="utf-8",buffering=1) as log,redirect_stdout(log),redirect_stderr(log):
        try:
            with lock(slot_path(number)),delegated_inputs(job,receipt),parallel_slot():
                if run(job,area/"production",retry_failed=True)!="completed":
                    raise InfrastructureError("Child fit did not complete")
        except Exception:
            import traceback
            traceback.print_exc(file=log)
            raise SystemExit(1)

def execute_pair(jobs,area,profile,receipt):
    """The main process owns the execution lock for the entire parallel batch."""
    import psutil
    from hardware import detected,compatible_host
    if len(jobs)!=2 or sum(job["threads"] for job in jobs)>profile["hardware"]["thread_budget"]:
        raise InfrastructureError("Parallel batch exceeds the CPU budget")
    if not compatible_host(profile["hardware"],detected()):
        raise InfrastructureError("Receiving CPU affinity decreased after binding")
    parent=(os.getpid(),psutil.Process().create_time())
    ctx=mp.get_context("spawn")
    children=[]
    with lock(BASE/"execution.lock"):
        started=time.monotonic()
        low=None
        completed=False
        try:
            for i,job in enumerate(jobs):
                p=ctx.Process(target=worker,args=(job,area,i,receipt,parent))
                p.start()
                children.append(p)
            while any(p.is_alive() for p in children):
                if psutil.virtual_memory().available<profile["reserve_runtime_bytes"]:
                    low=time.monotonic() if low is None else low
                    if time.monotonic()-low>3:
                        raise InfrastructureError("Parallel batch exhausted the measured RAM reserve")
                else:
                    low=None
                time.sleep(.25)
            completed=True
        finally:
            if not completed:
                for p in children:
                    if p.is_alive():
                        p.terminate()
            for p in children:
                p.join()
    return [p.exitcode for p in children],time.monotonic()-started

