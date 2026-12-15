"""Live remaining-work weights built from the frozen fit matrix and split sizes."""
from collections import defaultdict
from functools import lru_cache
import csv
import math
import statistics
from core import BASE,read,identity

def refit_key(study_id,budget):
    return f"refit:{study_id}:{budget}"

def fold_key(study_id,trial,fold):
    return f"inner:{study_id}:{trial}:{fold}"

def dimensions(config,split):
    return dict(model=config["model"],family=config["family"],train=len(split["train"]),test=len(split["test"]),
                params=config["params"])

class WorkPlan:
    def __init__(self,bound,preflight):
        from partitions import split_path
        with (BASE/"design/RESOURCE_PROXIES.csv").open(newline="",encoding="utf-8-sig") as f:
            proxies=list(csv.DictReader(f))
        with (BASE/"history/engineering_timings.csv").open(newline="",encoding="utf-8-sig") as f:
            timings=list(csv.DictReader(f))
        self.base={}
        for p in proxies:
            subset=[t for t in timings if t["model"]==p["model"] and t["family"]==p["benchmark_family"] and t["threads"]==p["threads"]]
            fit=statistics.median(float(t["fit_s"]) for t in subset)*float(p["fit_multiplier"])
            overhead=statistics.median(float(t["batch_wall_s"])-float(t["fit_s"]) for t in subset)
            self.base[p["model"],p["family"]]=(fit,overhead)
        self.initial={}
        from preflight import plan
        if preflight:
            for model,job in plan(bound).items():
                a=preflight["jobs"][model]
                typical=self.cost(dict(model=model,family=job["family"],train=a["train_rows"],test=a["test_rows"],params=job["params"]))
                self.initial[model]=(ratio(a["fit_s"],typical[0]),ratio(max(.1,a["wall_s"]-a["fit_s"]),typical[1]))
        self.slots={}
        self.alias_counts=defaultdict(int)
        for entry in bound["final_aliases"]:
            self.alias_counts[entry["representative_id"]]+=1
        @lru_cache(maxsize=None)
        def size(name):
            p=read(split_path(name))
            return len(p["train"]),len(p["test"])
        def add(key,job,split,kind,params=None):
            train,test=size(split)
            d=dict(model=job["model"],family=job["family"],train=train,test=test,params=job["params"] if params is None else params)
            self.slots[key]=dict(job=job,kind=kind,work=d)
        for job in bound["finals"]:
            add(identity(job),job,job["outer_name"],"outer")
        selected=defaultdict(list)
        for r in bound["refits"]:
            selected[r["study"]].append(r["budget"])
        for entry in bound["studies"]:
            c,sid=entry["config"],entry["id"]
            job=c["job_template"]
            mean={**job["params"],**{k:statistics.mean(v["settings"]["choices"]) for k,v in c["search_space"].items()}}
            for n in range(entry["trials"]):
                for i,sp in enumerate(c["inner_partitions"]):
                    add(fold_key(sid,n,i),job,sp["name"],"inner",mean)
            for k in selected[sid]:
                add(refit_key(sid,k),job,job["outer_name"],"outer",mean)

    def cost(self,d):
        fit,other=self.base[d["model"],d["family"]]
        p=d["params"]
        cap=1.
        if d["model"]=="rf":
            cap=p["n_estimators"]/80*(p["max_depth"] or 30)/14*(p["max_features"] if isinstance(p["max_features"],(float,int)) else .5)/.5
        elif d["model"]=="lgbm":
            cap=p["n_estimators"]/300*math.sqrt(p["num_leaves"]/31)
        n=d["train"]
        return max(.01,fit*n/100000*math.log(max(n,2))/math.log(100000)*cap),max(.01,other*(n+d["test"])/120000)

def ratio(actual,expected):
    return min(12.,max(.08,actual/max(.001,expected)))

