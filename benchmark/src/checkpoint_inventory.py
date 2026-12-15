"""Reconcile prior work once on startup, never from the five-second renderer."""
import json
from core import canonical,identity,read
from ledger import committed
from workplan import fold_key,refit_key
from errors import IntegrityError

def final_sample(area,job,slots,key):
    path=area/"production/fits"/identity(job)
    if not committed(path,identity(job)):
        if (path/"commit.json").exists():
            raise IntegrityError("Final fit has an invalid artifact commit: "+job["label"])
        return None
    work={**slots[key]["work"],"params":job["params"]}
    return work,read(path/"metrics.json")

def inventory(area,bound,plan):
    from campaign_checks import derived_refit,read_db
    from coverage import load_coverage
    from fold_evidence import checkpoint_path,fold_config,load_checkpoint
    done={}
    for job in bound["finals"]:
        key=identity(job)
        verified=final_sample(area,job,plan.slots,key)
        if verified is not None:
            done[key]=verified
    coverage_cache={}
    prefixes={}
    for r in bound["refits"]:
        prefixes.setdefault(r["study"],[]).append(r["budget"])
    for entry in bound["studies"]:
        c,sid=entry["config"],entry["id"]
        folder=area/"studies"/sid
        if not (folder/"trials.sqlite").is_file():
            continue
        with read_db(folder/"trials.sqlite") as db:
            if list(db.execute("SELECT id,config FROM metadata"))!=[(sid, canonical(c))]:
                raise IntegrityError("Cannot reconcile a different study journal")
            rows=list(db.execute("SELECT number,params,state,result FROM trials ORDER BY number"))
        trials=[]
        if [r[0] for r in rows]!=list(range(len(rows))) or len(rows)>entry["trials"] or any(row[2]!="COMPLETE" for row in rows[:-1]):
            raise IntegrityError("Cannot reconcile a noncontiguous study journal")
        coverage_key=(c["job_template"]["outer"],identity(c["inner_partitions"]))
        if coverage_key not in coverage_cache:
            _,coverage_cache[coverage_key]=load_coverage(c)
        coverage=coverage_cache[coverage_key]
        for n,raw,state,result in rows:
            params=json.loads(raw)
            if state not in ("COMPLETE","running") or (state=="COMPLETE" and result is None):
                raise IntegrityError("Study journal contains an unaccepted terminal proposal")
            outcome=json.loads(result) if result is not None else None
            trials.append(dict(number=n,params=params,state=state,value=outcome["value"] if outcome else None))
            for i,membership in enumerate(coverage):
                path=checkpoint_path(folder,n,i)
                if not path.exists():
                    if state=="COMPLETE":
                        raise IntegrityError("Completed trial lost an inner checkpoint")
                    continue
                conf=fold_config(c,params,i)
                e=load_checkpoint(path,conf,membership,sid,n)
                if state=="COMPLETE" and identity(e)!=outcome["fold_sha256"][i]:
                    raise IntegrityError("Inner checkpoint does not match the trial journal")
                key=fold_key(sid,n,i)
                done[key]=({**plan.slots[key]["work"],"params":conf["params"]},e["resources"])
        for budget in prefixes[sid]:
            if len(trials)<budget or any(t["state"]!="COMPLETE" for t in trials[:budget]):
                continue
            key=refit_key(sid,budget)
            job=derived_refit(c,trials,budget)
            verified=final_sample(area,job,plan.slots,key)
            if verified is not None:
                done[key]=verified
    return done


