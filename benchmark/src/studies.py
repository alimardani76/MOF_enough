"""Sequential Optuna TPE with a durable trial journal and per-fold commits."""
from contextlib import closing
import json
import math
import sqlite3
import time
import traceback
from core import BASE, canonical, checksum, identity, lock
from errors import BackendError,InfrastructureError,IntegrityError,InvalidScientificConfiguration

def suggest(trial,space):
    values={}
    for name in sorted(space):
        dim=space[name]
        method={"float":trial.suggest_float,"int":trial.suggest_int,"categorical":trial.suggest_categorical}[dim["type"]]
        values[name]=method(name,**dim["settings"])
    return values

def classification(exc):
    if isinstance(exc,InvalidScientificConfiguration):
        return "invalid_scientific_configuration"
    if isinstance(exc,IntegrityError):
        return "integrity"
    if isinstance(exc,BackendError):
        return "backend"
    return "infrastructure"

def run_study(config,budget,objective,*,area=None,verify_result=None):
    import optuna
    from optuna.trial import TrialState
    if type(budget) is not int or budget<1 or config.get("trial_order")!="sequential" or config.get("direction")!="maximize":
        raise IntegrityError("Use a positive sequential budget for maximization")
    sampler_config=config["sampler"]
    if sampler_config["name"]!="TPESampler" or config["pruner"]!="NopPruner":
        raise IntegrityError("Use the explicit ordered TPE/NopPruner protocol")
    if config.get("study_objective")!="pooled-inner-oof-r2-v1":
        raise IntegrityError("Pooled inner OOF objective must be pinned explicitly")
    if config["optuna_version"]!=optuna.__version__:
        raise IntegrityError("Optuna runtime changed")
    if "seed" in sampler_config["settings"] or sampler_config["settings"].get("constant_liar",False):
        raise IntegrityError("Sampler seed is supplied separately and constant liar is unsupported")
    study_id=identity(config)
    folder=(area if area is not None else BASE/"studies")/study_id
    with lock(folder/"study.lock"):
        with closing(sqlite3.connect(folder/"trials.sqlite",timeout=30)) as db:
            db.execute("PRAGMA synchronous=FULL")
            db.executescript("""
              CREATE TABLE IF NOT EXISTS metadata (id TEXT PRIMARY KEY, config BLOB);
              CREATE TABLE IF NOT EXISTS trials (number INTEGER PRIMARY KEY, params BLOB, state TEXT, result BLOB);
              CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, number INTEGER, state TEXT, time REAL, detail TEXT);
            """)
            db.execute("INSERT OR IGNORE INTO metadata VALUES (?,?)",(study_id,canonical(config)))
            if list(db.execute("SELECT id,config FROM metadata"))!=[(study_id,canonical(config))]:
                raise IntegrityError("Unexpected study configuration")
            db.commit()
            sampler=optuna.samplers.TPESampler(seed=config["optimization_seed"],**sampler_config["settings"])
            study=optuna.create_study(sampler=sampler,direction="maximize",pruner=optuna.pruners.NopPruner())
            study.set_user_attr("configuration_identity",study_id)
            prior=list(db.execute("SELECT number,params,state,result FROM trials ORDER BY number"))
            if ([r[0] for r in prior]!=list(range(len(prior))) or any(r[2]=="running" for r in prior[:-1])
                or any(r[2] not in ("COMPLETE","running") for r in prior)):
                raise IntegrityError("Invalid trial journal order or status")
            def event(number,state,detail=""):
                db.execute("INSERT INTO events(number,state,time,detail) VALUES (?,?,?,?)",(number,state,time.time(),detail))
            for number in range(budget):
                old=prior[number] if number<len(prior) else None
                trial=study.ask()
                params=suggest(trial,config["search_space"])
                if old and canonical(params)!=old[1]:
                    raise IntegrityError(f"Sampler trajectory mismatch at trial {number}")
                if old and old[2]!="running":
                    state,result=old[2],json.loads(old[3])
                    if verify_result is not None:
                        verify_result(params,number,state,result,folder)
                    for step,value in result.get("intermediate",{}).items():
                        trial.report(value,int(step))
                else:
                    if old:
                        event(number,"resuming")
                    else:
                        db.execute("INSERT INTO trials VALUES (?,?,?,NULL)",(number,canonical(params),"running"))
                    event(number,"running")
                    db.commit()
                    started=time.perf_counter()
                    try:
                        result=dict(objective(params,trial,folder))
                        if not math.isfinite(result["value"]):
                            raise IntegrityError("Invalid objective result")
                        state="COMPLETE"
                    except Exception as exc:
                        event(number,"blocked",canonical(dict(category=classification(exc),traceback=traceback.format_exc())).decode())
                        db.commit()
                        # Never tell the sampler an operational failure is a failed proposal.
                        raise
                    result.update(runtime_s=time.perf_counter()-started,intermediate=dict(trial.storage.get_trial(trial._trial_id).intermediate_values))
                    if verify_result is not None:
                        try:
                            verify_result(params,number,state,result,folder)
                        except Exception as exc:
                            event(number,"blocked",canonical(dict(category=classification(exc),traceback=traceback.format_exc())).decode())
                            db.commit()
                            raise
                    db.execute("UPDATE trials SET state=?,result=? WHERE number=?",(state,canonical(result),number))
                    event(number,state)
                    db.commit()
                study.tell(trial,result.get("value") if state=="COMPLETE" else None,state=TrialState[state])
            return study_id,study

def prefix_winner(study,budget):
    from optuna.trial import TrialState
    if type(budget) is not int or not 1<=budget<=len(study.trials):
        raise IntegrityError("Requested prefix is unavailable")
    eligible=[t for t in study.trials[:budget] if t.state==TrialState.COMPLETE]
    if not eligible:
        raise IntegrityError("Prefix has no completed trial")
    return min(eligible,key=lambda t:(-t.value,t.number))

def study_build():
    files=("studies.py","fold_evidence.py","coverage.py","partitions.py","admission.py","parameters.py","engine.py","oof.py","fold_assignment.py","search_validation.py")
    return identity({name:checksum(BASE/"src"/name) for name in files})

def model_objective(config,*,coverage=None,evaluator=None,observer=None):
    from admission import admitted_evaluate,selected
    from engine import evaluate,build_identity
    from data import verify_inputs
    from coverage import load_coverage
    from fold_evidence import checkpoint_path,fold_config,load_checkpoint,record,save_checkpoint
    from parameters import validate_candidate
    from oof import pooled_r2
    from search_validation import validate_space
    from workplan import fold_key
    ident=identity(config)
    job=config["job_template"]
    if coverage is None:
        if job["implementation"]!=build_identity() or config.get("study_implementation")!=study_build():
            raise IntegrityError("Study or estimator implementation changed")
        selected(job)
        verify_inputs(job)
        _,coverage=load_coverage(config)
    validate_space(job,config["search_space"],min(m["train_rows"] for m in coverage),native=coverage is not None and evaluator is None)
    evaluator=evaluator if evaluator is not None else evaluate

    def objective(params,trial,folder):
        first=fold_config(config,params,0)
        validate_candidate(first,min(m["train_rows"] for m in coverage))
        values=[]
        commits=[]
        for i,membership in enumerate(coverage):
            c=fold_config(config,params,i)
            path=checkpoint_path(folder,trial.number,i)
            if path.exists():
                e=load_checkpoint(path,c,membership,ident,trial.number)
                digest=identity(e)
            else:
                key=fold_key(ident,trial.number,i)
                if observer is not None:
                    observer.start_fit(key,trial.number+1,i+1)
                try:
                    predictions,metrics,trace=admitted_evaluate(c,evaluator,mode="inner")
                    del predictions
                    e=record(c,metrics,trace,membership,ident,trial.number)
                    digest=save_checkpoint(path,e)
                    if observer is not None:
                        verified=load_checkpoint(path,c,membership,ident,trial.number)
                        observer.complete_fit(key,{**observer.plan.slots[key]["work"],"params":c["params"]},verified["resources"])
                except Exception as exc:
                    if observer is not None:
                        observer.fail_fit(key,exc)
                    raise
            values.append(e["oof_sufficient"])
            commits.append(digest)
            trial.report(pooled_r2(values),i)
        return dict(value=pooled_r2(values),fold_sha256=commits)

    def verify_result(params,number,state,result,folder):
        from campaign_checks import verify_trial
        verify_trial(config,coverage,folder,number,params,state,result)

    return objective,verify_result

def refit_config(conf,study,budget):
    if study.user_attrs.get("configuration_identity")!=identity(conf):
        raise IntegrityError("Cannot reuse winners across studies or outer partitions")
    winner=prefix_winner(study,budget)
    job=conf["job_template"]
    return {**job,"label":f'{job["label"]}-prefix-{budget}',"params":{**job["params"],**winner.params},
            "inner":identity(conf["inner_partitions"]),"inner_name":None,"optimizer_seed":conf["optimization_seed"],
            "study":identity(conf),"winner_trial":winner.number,"budget":budget}

