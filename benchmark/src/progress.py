"""Persistent physical-fit accounting and a low-I/O terminal dashboard."""
from collections import Counter, defaultdict, deque
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from datetime import datetime, timedelta
import json
import os
import sys
import threading
import time
import psutil
from core import read,save
from workplan import ratio

def duration(seconds):
    if seconds is None:
        return "estimating"
    m,s=divmod(max(0,int(seconds)),60)
    h,m=divmod(m,60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def enable_ansi(stream):
    if not stream.isatty():
        return False
    if os.name!="nt":
        return True
    import ctypes
    from ctypes import wintypes
    k=ctypes.WinDLL("kernel32",use_last_error=True)
    k.GetStdHandle.restype=wintypes.HANDLE
    handle=k.GetStdHandle(-11)
    mode=wintypes.DWORD()
    return bool(k.GetConsoleMode(handle,ctypes.byref(mode)) and k.SetConsoleMode(handle,mode.value|4))

class Progress:
    def __init__(self,area,plan,digest,verified,interval=5,terminal=None):
        self.area=area
        self.plan=plan
        self.path=area/"progress.json"
        self.history=area/"progress_events.jsonl"
        self.digest=digest
        self.interval=interval
        self.terminal=terminal if terminal is not None else sys.stdout
        self.display=Dashboard(self.terminal)
        self.status="running"
        self.started=time.monotonic()
        self.recent=deque()
        self.done={}
        self.active={}
        self.mutex=threading.RLock()
        self.stop=threading.Event()
        self.thread=None
        self.attempts=Counter()
        self.failed=Counter()
        self.resumed=Counter()
        self.overhead_elapsed=0.
        self.peak=0
        self.observed=defaultdict(list)
        self.finished_this_run=0
        self.pair_rates=[]
        self.host=psutil.Process()
        area.mkdir(parents=True,exist_ok=True)
        if self.path.is_file():
            last=read(self.path)
            if last["bound_sha256"]!=digest:
                raise ValueError("Progress belongs to another campaign binding")
            self.overhead_elapsed=last["elapsed_seconds"]
            self.peak=last["peak_memory_bytes"]
            self.pair_rates=list(last.get("pair_rates",[]))
        if self.history.exists():
            with self.history.open("rb") as stream:
                for line in stream:
                    if not line.endswith(b"\n"):
                        # A crash can leave an incomplete final telemetry record.
                        break
                    event=json.loads(line)
                    if event["binding"]!=digest:
                        raise ValueError("Progress event belongs to another campaign binding")
                    key=event["key"]
                    if event["event"]=="start":
                        self.attempts[key]+=1
                        if event.get("resumed"):
                            self.resumed[key]+=1
                    elif event["event"]=="failure":
                        self.failed[key]+=1
        self.reused_checkpoints=len(verified)
        for key,d in verified.items():
            self._accept(key,*d)

    def append(self,event,key,**fields):
        record=dict(binding=self.digest,event=event,key=key,utc=time.time(),**fields)
        # One durable line per state transition, with a final-line repair on restart.
        with self.history.open("ab") as stream:
            stream.write(json.dumps(record,separators=(",",":"),allow_nan=False).encode()+b"\n")
            stream.flush()
            os.fsync(stream.fileno())

    def repair_history_tail(self):
        if not self.history.exists():
            return
        with self.history.open("r+b") as stream:
            good=0
            for line in stream:
                if not line.endswith(b"\n"):
                    stream.truncate(good)
                    break
                good+=len(line)

    def start_fit(self,key,trial=None,fold=None):
        with self.mutex:
            if key in self.done or key in self.active:
                raise RuntimeError(f"Duplicate progress slot {key}")
            resumed=bool(self.attempts[key])
            self.append("start",key,resumed=resumed)
            self.attempts[key]+=1
            if resumed:
                self.resumed[key]+=1
            self.active[key]=dict(trial=trial,inner_fold=fold,started=time.monotonic())

    def fail_fit(self,key,reason):
        with self.mutex:
            if key in self.active:
                self.active.pop(key)
                self.append("failure",key,reason=str(reason)[:500])
                self.failed[key]+=1

    def _accept(self,key,work,metrics):
        if key not in self.plan.slots:
            raise ValueError(f"Unknown physical fit completion {key}")
        self.done[key]=True
        self.peak=max(self.peak,int(metrics.get("peak_rss",0)))
        fit,overhead=self.plan.cost(work)
        actual_fit=float(metrics["fit_s"])
        actual_over=max(.01,float(metrics["wall_s"])-actual_fit+float(metrics.get("serialize_s",0)))
        kind=self.plan.slots[key]["kind"]
        obs=(ratio(actual_fit,fit),ratio(actual_over,overhead))
        for k in ((work["model"],),(work["model"],work["family"]),(work["model"],work["family"],kind)):
            self.observed[k].append(obs)

    def complete_fit(self,key,work,metrics):
        with self.mutex:
            if key in self.done:
                return
            self._accept(key,work,metrics)
            self.active.pop(key,None)
            self.finished_this_run+=1
            self.recent.append(time.monotonic())
            self.append("verified",key)

    def estimate_serial(self,keys):
        with self.mutex:
            cache={}
            result=0.
            for key in keys:
                x=self.plan.slots[key]
                w=x["work"]
                base_fit,base_over=self.plan.cost(w)
                f,o=self.multipliers((w["model"],w["family"],x["kind"]),cache)
                result+=base_fit*f+base_over*o
            return result

    def pair_observation(self,elapsed,individual):
        with self.mutex:
            if elapsed>0 and individual>0:
                self.pair_rates.append(min(2.,individual/elapsed))
                self.pair_rates=self.pair_rates[-20:]

    def multipliers(self,key,cache):
        if key in cache:
            return cache[key]
        m,f,k=key
        prior=self.plan.initial.get(m,(1.,1.))
        for group in ((m,),(m,f),(m,f,k)):
            samples=self.observed[group][-100:]
            if samples:
                prior=tuple((sum(x[i] for x in samples)+4*prior[i])/(len(samples)+4) for i in range(2))
        cache[key]=prior
        return prior

    def snapshot(self):
        from collections import Counter
        with self.mutex:
            all_counts=Counter(x["job"]["experiment"] for x in self.plan.slots.values())
            done_counts=Counter(self.plan.slots[key]["job"]["experiment"] for key in self.done)
            activity=[]
            for key,extra in self.active.items():
                j=self.plan.slots[key]["job"]
                activity.append(dict(target=j["target"],family=j["family"],model=j["model"],outer=j["outer_name"],
                                     experiment=j["experiment"],trial=extra["trial"],inner_fold=extra["inner_fold"]))
            remaining=0.
            cache={}
            paired_factor=max(1.,sum(self.pair_rates)/len(self.pair_rates)) if self.pair_rates else 1.
            for key,x in self.plan.slots.items():
                if key in self.done:
                    continue
                work=x["work"]
                base_fit,base_over=self.plan.cost(work)
                fit,over=self.multipliers((work["model"],work["family"],x["kind"]),cache)
                predicted=base_fit*fit+base_over*over
                if key in self.active:
                    predicted=max(0.,predicted-(time.monotonic()-self.active[key]["started"]))
                if x["job"]["experiment"]=="A" and work["family"]=="geo_plus_rac" and work["model"] in ("rf","lgbm"):
                    predicted/=paired_factor
                remaining+=predicted
            elapsed=self.overhead_elapsed+time.monotonic()-self.started
            now=time.monotonic()
            while self.recent and self.recent[0]<now-300:
                self.recent.popleft()
            recent_rate=len(self.recent)*3600/max(1,min(300,now-self.started))
            rss=0
            for p in (self.host,*self.host.children(recursive=True)):
                try:
                    rss+=p.memory_info().rss
                except psutil.Error:
                    pass
            self.peak=max(self.peak,rss)
            return dict(bound_sha256=self.digest,status=self.status,pid=os.getpid(),updated_at=datetime.now().astimezone().isoformat(timespec="seconds"),completed=len(self.done),total=len(self.plan.slots),
                        experiments={x:{"done":done_counts[x],"total":all_counts[x]} for x in "ABC"},
                        current=activity,elapsed_seconds=elapsed,remaining_seconds=remaining,
                        estimated_finish=(datetime.now().astimezone()+timedelta(seconds=remaining)).isoformat(timespec="seconds"),
                        recent_fits_per_hour=recent_rate,overall_fits_per_hour=len(self.done)*3600/max(elapsed,1),
                        available_ram_bytes=psutil.virtual_memory().available,peak_memory_bytes=self.peak,cpu_percent=psutil.cpu_percent(),
                        failed=sum(self.failed.values()),resumed=sum(self.resumed.values()),
                        reused_checkpoints=self.reused_checkpoints,
                        reused_logical=sum(self.plan.alias_counts.get(key,0) for key in self.done),
                        pair_rates=self.pair_rates)

    def publish(self):
        s=self.snapshot()
        for attempt in range(3):
            try:
                save(self.path,s)
                break
            except PermissionError:
                if attempt==2:
                    raise
                time.sleep(.05)
        self.display.draw(s)

    def loop(self):
        while not self.stop.wait(self.interval):
            try:
                self.publish()
            except Exception:
                import traceback
                with (self.area/"monitor_error.log").open("a",encoding="utf-8") as log:
                    traceback.print_exc(file=log)

    def __enter__(self):
        self.repair_history_tail()
        self.publish()
        self.thread=threading.Thread(target=self.loop,daemon=True)
        self.thread.start()
        return self

    def __exit__(self,exc_type,*_):
        self.status="stopped" if exc_type is not None else "complete"
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
        self.publish()
        self.display.finish()



class Dashboard:
    def __init__(self,terminal):
        self.terminal=terminal
        self.ansi=enable_ansi(terminal)
        self.lines=0

    def draw(self,s):
        if not self.terminal.isatty():
            return
        n,total=s["completed"],s["total"]
        percent=n/max(1,total)
        filled=int(24*percent)
        lines=[f'Paper 5 [{"#"*filled}{"-"*(24-filled)}] {n:,}/{total:,} physical fits ({percent:.1%})',
               "  ".join(f"{e} {v['done']:,}/{v['total']:,}" for e,v in s["experiments"].items()),
               f"Elapsed {duration(s['elapsed_seconds'])} | ETA {duration(s['remaining_seconds'])} | Finish {s['estimated_finish']}",
               f"Recent {s['recent_fits_per_hour']:.1f}/h | Overall {s['overall_fits_per_hour']:.1f}/h | CPU {s['cpu_percent']:.0f}%",
               f"Available RAM {s['available_ram_bytes']/2**30:.1f} GiB | Peak process tree {s['peak_memory_bytes']/2**30:.1f} GiB",
               f"Failed {s['failed']} | Resumed {s['resumed']} | Reused checkpoints {s['reused_checkpoints']} | Shared pcu slots {s['reused_logical']}"]
        if not s["current"] or s.get("status")!="running":
            lines.append("Status: "+s.get("status","running"))
        for a in s["current"]:
            suffix=f" | trial {a['trial']} | inner {a['inner_fold']}" if a["trial"] is not None else ""
            lines.append(f"{a['experiment']} | {a['target']} | {a['family']} | {a['model']} | {a['outer']}{suffix}")
        if not self.ansi:
            self.terminal.write("\n".join(lines)+"\n")
        else:
            import shutil
            from textwrap import wrap
            width=max(25,min(118,shutil.get_terminal_size((100,25)).columns-1))
            lines=[piece for line in lines for piece in (wrap(line,width=width) or [""])]
            self.terminal.write((f"\x1b[{self.lines}A" if self.lines else "")+"\x1b[J"+"\n".join(lines)+"\n")
            self.lines=len(lines)
        self.terminal.flush()


    def finish(self):
        if self.terminal.isatty():
            self.terminal.write("\n")
            self.terminal.flush()
