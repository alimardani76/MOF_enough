"""Receiving-only full-size capacity, backend, and memory preflight."""
import argparse
from core import BASE,checksum,identity,lock,read,save
from errors import IntegrityError,InfrastructureError

REPORT=BASE/"runtime/full_size_preflight.json"

def plan(bound):
    found={}
    for model,params in (
        ("rf",dict(n_estimators=350,max_depth=30,min_samples_leaf=1,max_features=1.0)),
        ("lgbm",dict(objective="regression",n_estimators=1200,num_leaves=127,max_depth=14,
                     min_child_samples=25,learning_rate=.05,colsample_bytree=1.,
                     subsample_freq=0,subsample=1.,reg_lambda=.1))):
        template=[j for j in bound["finals"] if j["outer_name"]=="alternative_group_fold_4"
                  and j["model"]==model and j["family"]=="geo_plus_rac" and j["target"]=="postcomb_CO2_0.015bar"]
        if len(template)!=1:
            raise IntegrityError("Full-size preflight template changed")
        found[model]={**template[0],"label":f"preflight-{model}","experiment":"preflight","params":params}
    return found

def verify_preflight(bound,sha):
    from data import ENVIRONMENT,PROFILE
    proof=read(REPORT)
    if (proof["bound_manifest_sha256"]!=sha or proof["environment"]!=read(ENVIRONMENT)["identity"]
        or proof["profile_sha256"]!=checksum(PROFILE)):
        raise IntegrityError("Full-size preflight does not match the receiving campaign binding")
    jobs=plan(bound)
    if set(proof["jobs"])!=set(jobs):
        raise IntegrityError("Incomplete full-size preflight")
    reserve=read(PROFILE)["reserve_runtime_bytes"]
    for model,job in jobs.items():
        e=proof["jobs"][model]
        if (e["job_sha256"]!=identity(job) or e["train_rows"]!=238331 or e["test_rows"]!=17608
            or e["threads"]!=job["threads"] or e["min_available"]<reserve or not e["passed"]):
            raise InfrastructureError("Full-size preflight failed the admission reserve or result binding")
        if model=="rf" and (not (e["native_class"] or "").startswith("onedal.") or
            not all(any(t in line.lower() for line in e["dispatch"])
                    for t in ("decision_forest.regression.train","decision_forest.regression.infer"))):
            raise InfrastructureError("Full-size preflight lacks native RF dispatch")
    return proof

def main(expected):
    from admission import admitted_evaluate,set_thread_environment
    set_thread_environment()
    from data import ENVIRONMENT,PROFILE,frozen_inputs
    from engine import evaluate
    from partitions import split_path
    from production import BOUND
    from receive import verify_certificate
    from parameters import validate_candidate
    verify_certificate()
    if checksum(BOUND)!=expected:
        raise IntegrityError("Approved bound-manifest digest differs")
    bound=read(BOUND)
    jobs=plan(bound)
    profile=read(PROFILE)
    state=dict(bound_manifest_sha256=expected,environment=read(ENVIRONMENT)["identity"],profile_sha256=checksum(PROFILE),jobs={})
    with lock(BASE/"runtime/preflight.lock"):
        if REPORT.exists():
            print(verify_preflight(bound,expected))
            return
        with frozen_inputs(jobs["rf"],protected=[BOUND,PROFILE,ENVIRONMENT,split_path("alternative_group_fold_4")],extra_digests={BOUND:expected}):
            for model,job in jobs.items():
                validate_candidate(job,238331)
                checkpoint=BASE/"runtime"/f"full_size_preflight_{model}.json"
                if checkpoint.exists():
                    row=read(checkpoint)
                    if row["job_sha256"]!=identity(job) or row["bound_manifest_sha256"]!=expected:
                        raise IntegrityError("Stale full-size preflight checkpoint")
                else:
                    predictions,metrics,trace=admitted_evaluate(job,evaluate)
                    del predictions
                    row={k:metrics[k] for k in ("train_rows","test_rows","wall_s","cpu_s","fit_s","predict_s","peak_rss","min_available","native_class","estimator_class")}
                    row.update(job_sha256=identity(job),bound_manifest_sha256=expected,threads=job["threads"],
                               dispatch=[s for s in trace if "decision_forest.regression." in s or "running accelerated" in s],
                               passed=metrics["min_available"]>=profile["reserve_runtime_bytes"])
                    save(checkpoint,row)
                if not row["passed"]:
                    raise InfrastructureError(f"{model} consumed the reserved memory. Review the measured peak before production.")
                state["jobs"][model]=row
        save(REPORT,state)
        print(verify_preflight(bound,expected),flush=True)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--expected-bound-sha256",required=True)
    arg=cli.parse_args()
    main(arg.expected_bound_sha256)

