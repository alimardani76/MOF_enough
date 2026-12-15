"""Independently verify expected studies, folds and final artifact commitments."""
from contextlib import closing
import json
import math
import sqlite3
from core import canonical, checksum, identity, read
from coverage import load_coverage,require,validate_outer
from errors import IntegrityError
from fold_evidence import checkpoint_path, fold_config, load_checkpoint

def read_db(path):
    require(path.is_file(),f"Missing ledger {path.name}")
    return closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True))

def verify_trial(conf,coverage,folder,number,params,state,result):
    require(set(params)==set(conf["search_space"]),"Incomplete trial parameter set")
    require(math.isfinite(result["runtime_s"]) and result["runtime_s"]>=0,"Trial runtime is invalid")
    saved_steps=result.get("intermediate",{})
    require(isinstance(saved_steps,dict),"Invalid intermediate score mapping")
    require(state=="COMPLETE","Study trial remains interrupted, blocked or invalid")
    n=len(coverage)
    require(len(result.get("fold_sha256",[]))==n,"Missing fold commit references")
    require({int(k) for k in saved_steps}==set(range(n)),"Trial intermediate steps are incomplete")
    accumulated=[]
    checked=set()
    for i,membership in enumerate(coverage):
        f=checkpoint_path(folder,number,i)
        e=load_checkpoint(f,fold_config(conf,params,i),membership,identity(conf),number)
        require(identity(e)==result["fold_sha256"][i],"Trial journal references the wrong fold checkpoint")
        stats=e["oof_sufficient"]
        fold_r2=1-stats["sse"]/stats["m2"] if stats["m2"] else float(stats["sse"]==0)
        require(math.isclose(fold_r2,e["scores"]["r2"],rel_tol=1e-12,abs_tol=1e-12),"Fold score disagrees with sufficient statistics")
        accumulated.append(stats)
        total=sum(v["n"] for v in accumulated)
        center=math.fsum(v["mean"]*v["n"] for v in accumulated)/total
        tss=math.fsum(v["m2"]+v["n"]*(v["mean"]-center)**2 for v in accumulated)
        sse=math.fsum(v["sse"] for v in accumulated)
        score=1-sse/tss if tss else float(sse==0)
        step=saved_steps.get(str(i),saved_steps.get(i))
        require(math.isclose(step,score,rel_tol=1e-10,abs_tol=1e-12),"Trial pooled intermediate score mismatch")
        checked.add(f)
    require(math.isclose(result["value"],score,rel_tol=1e-10,abs_tol=1e-12),
            "CV objective differs from the pooled out-of-fold score")
    return checked

def validate_study(entry,folder,frame):
    from admission import selected
    from engine import build_identity
    from studies import study_build
    conf=entry["config"]
    require(conf["job_template"]["implementation"]==build_identity()
            and conf.get("study_implementation")==study_build(),"Study code identity mismatch")
    selected(conf["job_template"])
    study_id=identity(conf)
    require(study_id==entry["id"]==folder.name,"Study identity mismatch")
    _,coverage=load_coverage(conf,frame)
    budget=entry["trials"]
    accepted=set(entry.get("allowed_trial_states",["COMPLETE"]))
    require(type(budget) is int and budget>0 and accepted=={"COMPLETE"},
            "Frozen trial budget or state policy is invalid")
    with read_db(folder/"trials.sqlite") as db:
        require(list(db.execute("SELECT id,config FROM metadata"))==[(study_id,canonical(conf))],"Study ledger identity differs")
        rows=list(db.execute("SELECT number,params,state,result FROM trials ORDER BY number"))
    require([r[0] for r in rows]==list(range(budget)),"Expected trial count or numbers do not match")
    checked=set()
    trials=[]
    for number,params,state,result in rows:
        require(state in accepted and result is not None,f"Trial {number} is missing, unaccepted or blocked")
        values,outcome=json.loads(params),json.loads(result)
        checked.update(verify_trial(conf,coverage,folder,number,values,state,outcome))
        trials.append(dict(number=number,params=values,state=state,value=outcome.get("value")))
    actual=set((folder/"folds").glob("*/*.json"))
    require(checked==actual,"Unexpected or missing committed inner fold checkpoint")
    return trials

def derived_refit(conf,trials,budget):
    require(type(budget) is int and 1<=budget<=len(trials),"Invalid expected refit prefix")
    prefix=[t for t in trials[:budget] if t["state"]=="COMPLETE"]
    require(bool(prefix),"Refit prefix has no successful trial")
    winner=min(prefix,key=lambda t:(-t["value"],t["number"]))
    job=conf["job_template"]
    return {**job,"label":f'{job["label"]}-prefix-{budget}',"params":{**job["params"],**winner["params"]},
            "inner":identity(conf["inner_partitions"]),"inner_name":None,"optimizer_seed":conf["optimization_seed"],
            "study":identity(conf),"winner_trial":winner["number"],"budget":budget}

def validate_final(job,folder,frame):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
    from admission import selected
    from data import CACHE
    from engine import build_identity
    from partitions import split_path
    selected(job)
    require(job["implementation"]==build_identity(),"Final implementation identity does not match")
    digest=identity(job)
    commit=read(folder/"commit.json")
    require(commit["id"]==digest==folder.name and read(folder/"config.json")==job,"Final config identity mismatch")
    required={"config.json","metrics.json","predictions.parquet","dispatch.log"}
    require(set(commit["hashes"])==required,"Final artifact commit is incomplete")
    for f,h in commit["hashes"].items():
        require(checksum(folder/f)==h,f"Final-artifact hash mismatch: {f}")
    split=read(split_path(job["outer_name"]))
    require(identity(split)==job["outer"],"Final outer partition changed")
    validate_outer(frame,split)
    prediction=pd.read_parquet(folder/"predictions.parquet")
    held=frame.iloc[split["test"]]
    require(prediction.structure_id.tolist()==held.filename.tolist()
            and prediction.topology.tolist()==held.Crystalnet.tolist(),"Final prediction IDs or topology differ")
    target=job["target"]
    # Read only one target vector and select the checked outer membership.
    y=pd.read_parquet(CACHE,columns=[target])[target].iloc[split["test"]].to_numpy(dtype="float64")
    p=prediction.prediction.to_numpy(dtype="float64")
    require(np.array_equal(prediction.y_true.to_numpy(),y) and np.isfinite(y).all() and np.isfinite(p).all(),
            "Invalid final prediction values or ground truth")
    m=read(folder/"metrics.json")
    require(m["preprocessing"]["scope"]==identity(frame.filename.iloc[split["train"]].tolist())
            and m["environment"]==job["environment"] and m["test_rows"]==len(y) and m["train_rows"]==len(split["train"]),
            "Final preprocessing lineage, environment or counts differ")
    ep=m["effective_params"]
    require(all(k in ep and ep[k]==v for k,v in job["params"].items()),"Final effective parameter mismatch")
    if job["model"]!="ridge":
        require(ep.get("n_jobs")==job["threads"] and ep.get("random_state")==job["estimator_seed"],
                "Final threads or estimator seed differ")
    if job["model"]=="rf":
        trace=(folder/"dispatch.log").read_text(encoding="utf-8").lower()
        require(m["estimator_class"].startswith("sklearnex.") and (m["native_class"] or "").startswith("onedal.")
                and "fallback" not in trace and all(token in trace for token in
                ("running accelerated version on cpu","decision_forest.regression.train","decision_forest.regression.infer")),
                "Final RF dispatch evidence does not meet the CPU contract")
    elif job["model"]=="lgbm":
        require(m["estimator_class"].startswith("lightgbm.") and ep.get("deterministic") is True
                and ep.get("force_col_wise") is True and ep.get("device_type")=="cpu","Final LightGBM contract mismatch")
    else:
        require(m["estimator_class"].startswith("sklearn.linear_model.") and ep.get("solver")=="lsqr",
                "Final Ridge contract mismatch")
    metrics=dict(r2=r2_score(y,p),mae=mean_absolute_error(y,p),rmse=math.sqrt(mean_squared_error(y,p)))
    for k in (100,500,1000):
        ids=np.asarray(held.filename,dtype=str)
        n=min(k,len(ids))
        metrics[f"recall_{k}"]=len(set(np.lexsort((ids,-y))[:n])&set(np.lexsort((ids,-p))[:n]))/n
    require(all(math.isclose(m[k],v,rel_tol=1e-10,abs_tol=1e-12) for k,v in metrics.items()),
            "Final metrics do not reproduce")

