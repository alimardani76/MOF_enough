"""Atomic content-verified inner-fold checkpoints, without prediction retention."""
import math
from core import identity,read,save
from coverage import require
from errors import BackendError,IntegrityError
from oof import validate_statistics

SCORES=("r2","mae","rmse")
TIMES=("wall_s","cpu_s","load_s","preprocess_s","fit_s","predict_s","peak_rss","min_available")

def fold_config(conf,params,i):
    job=conf["job_template"]
    fold=conf["inner_partitions"][i]
    return {**job,"params":{**job["params"],**params},"optimizer_seed":conf["optimization_seed"],
            "inner_name":fold["name"],"inner":fold["sha256"]}

def record(c,m,trace,membership,study_id,trial):
    backend=m["estimator_class"]
    native=m.get("native_class")
    rf=c["model"]=="rf"
    lines=[line[:600] for line in trace if any(token in line.lower() for token in
           ("running accelerated","decision_forest.regression.","fallback","setting "))]
    if rf and any("fallback" in line.lower() for line in trace):
        raise BackendError("RF fallback reported in inner fold")
    evidence=dict(study=study_id,trial=trial,job_sha256=identity(c),membership=membership,
                  estimator_class=backend,native_class=native,dispatch=lines,
                  effective_params=m["effective_params"],
                  preprocessing=dict(digest=identity(m["preprocessing"]),training_ids_sha256=m["preprocessing"]["scope"],
                                     feature_order_sha256=identity(m["preprocessing"]["features"])),
                  profile_sha256=c["profile_sha256"],environment=m["environment"],threads=c["threads"],
                  pools=[{k:p[k] for k in ("internal_api","user_api","num_threads")} for p in m["pools"]],
                  scores={k:m[k] for k in SCORES},oof_sufficient=m["oof_sufficient"],resources={k:m[k] for k in TIMES})
    require(m["train_rows"]==membership["train_rows"] and m["test_rows"]==membership["test_rows"],
            "Worker fold counts differ from independently validated membership")
    verify(evidence,c,membership,study_id,trial)
    return evidence

def verify(e,c,membership,study_id,trial):
    require(e["study"]==study_id and e["trial"]==trial and e["job_sha256"]==identity(c)
            and e["membership"]==membership and e["profile_sha256"]==c["profile_sha256"]
            and e["environment"]==c["environment"] and e["threads"]==c["threads"],
            "Inner checkpoint does not match the trial, fold, configuration or environment")
    require(e["preprocessing"]["training_ids_sha256"]==membership["train_ids_sha256"],
            "Inner preprocessing was fit against the wrong training ID order")
    require(all(isinstance(e["preprocessing"][k],str) and len(e["preprocessing"][k])==64
            for k in ("digest","feature_order_sha256")),"Missing preprocessing fingerprint")
    require(all(k in e["effective_params"] and e["effective_params"][k]==v for k,v in c["params"].items()),
            "Effective model parameters differ from the requested values")
    for p in e["pools"]:
        require(p["num_threads"]<=(1 if p["user_api"]=="blas" else c["threads"]),
                "Thread pool exceeds the pinned limit")
    if c["model"]=="rf":
        require(e["estimator_class"].startswith("sklearnex.") and (e["native_class"] or "").startswith("onedal."),
                "Inner checkpoint is missing oneDAL estimator evidence")
        require(all(any(token in line.lower() for line in e["dispatch"]) for token in
            ("randomforestregressor.fit: running accelerated version on cpu",
             "randomforestregressor.predict: running accelerated version on cpu",
             "decision_forest.regression.train","decision_forest.regression.infer"))
            and not any("fallback" in line.lower() for line in e["dispatch"]), "Invalid oneDAL dispatch evidence")
    elif c["model"]=="lgbm":
        require(e["estimator_class"].startswith("lightgbm.") and e["effective_params"].get("deterministic") is True
                and e["effective_params"].get("force_col_wise") is True and e["effective_params"].get("device_type")=="cpu",
                "LightGBM evidence violates CPU execution policy")
    else:
        require(e["estimator_class"].startswith("sklearn.linear_model.") and e["effective_params"].get("solver")=="lsqr",
                "Ridge evidence violates execution policy")
    validate_statistics(e["oof_sufficient"],membership["test_rows"])
    ep=e["effective_params"]
    if c["model"]!="ridge":
        require(ep.get("n_jobs")==c["threads"] and ep.get("random_state")==c["estimator_seed"],
                "Estimator thread count or seed differs")
    for field,names in (("scores",SCORES),("resources",TIMES)):
        require(set(e[field])==set(names) and all(type(v) in (int,float) and math.isfinite(v)
                for v in e[field].values()),f"Invalid inner checkpoint {field}")
    require(e["scores"]["mae"]>=0 and e["scores"]["rmse"]>=0 and min(e["resources"].values())>=0,
            "Negative recorded error or resource metric")

def checkpoint_path(folder,trial,fold):
    return folder/"folds"/f"{trial:06d}"/f"fold-{fold:03d}.json"

def load_checkpoint(path,c,membership,study_id,trial):
    try:
        envelope=read(path)
        e=envelope["evidence"]
        require(envelope["sha256"]==identity(e),"Inner checkpoint checksum mismatch")
        verify(e,c,membership,study_id,trial)
        return e
    except (OSError,ValueError,TypeError,KeyError) as exc:
        raise IntegrityError(f"Unreadable inner checkpoint: {path.name}") from exc

def save_checkpoint(path,e):
    if path.exists():
        raise IntegrityError("Cannot replace a committed fold checkpoint")
    digest=identity(e)
    save(path,dict(evidence=e,sha256=digest))
    return digest

