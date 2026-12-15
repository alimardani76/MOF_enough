"""Bind the immutable roster to a receiving environment and execute only on request."""
import argparse
from core import BASE,checksum,identity,read,save,lock
from admission import set_thread_environment
set_thread_environment()

from aliases import match_jobs
from data import frozen_inputs,CACHE,COLUMNS,CONTEXT,ENVIRONMENT,META,PRECISION,PROFILE,SOURCE

ROSTER=BASE/"design/EXPECTED_SCIENTIFIC_JOBS.json"
BOUND=BASE/"runtime/production/expected_bound.json"

def thread_count(profile,model,family):
    default=profile["threads"][model]
    return profile["rf_family_threads"].get(family,default) if model=="rf" else default

def materialize(expected_sha):
    from admission import BACKENDS,selected
    from engine import build_identity
    from partitions import split_path
    from studies import study_build
    if CONTEXT!="production" or checksum(ROSTER)!=expected_sha:
        raise ValueError("Frozen production roster SHA-256 mismatch")
    science=read(ROSTER)
    path=BASE/"design/protocol.json"
    if checksum(path)!=science["protocol_sha256"] or checksum(BASE/"design/FIT_MATRIX.csv.gz")!=science["fit_matrix_sha256"]:
        raise ValueError("Frozen specification or fit matrix changed")
    if checksum(BASE/"design/analysis_rules.json")!=science["analysis_rules_sha256"] or checksum(META)!=science["cache_identity_sha256"]:
        raise ValueError("Frozen analysis rules changed")
    for p,key in ((SOURCE,"dataset_sha256"),(CACHE,"cache_sha256"),(COLUMNS,"column_manifest_sha256")):
        if checksum(p)!=science[key]:
            raise ValueError(f"Frozen data mismatch: {p.name}")
    for name,digest in science["folds"].items():
        if identity(read(split_path(name)))!=digest:
            raise ValueError(f"Outer partition changed: {name}")
    for entries in science["inner"].values():
        for entry in entries:
            if identity(read(split_path(entry["name"])))!=entry["sha256"]:
                raise ValueError("Inner partition changed")
    proto=read(path)
    profile=read(PROFILE)
    env=read(ENVIRONMENT)
    common=dict(preprocessing="median-onehot-ridge-scale-v1",precision=PRECISION,
                environment=env["identity"],profile_sha256=checksum(PROFILE),implementation=build_identity(),
                input=read(META),estimator_seed=proto["estimator_seed"],execution_workers=1,inner=None,
                optimizer_seed=None,inner_name=None)
    def job(cell,params):
        model=cell["model"]
        family=cell["family"]
        return {**common,"label":f'{cell["experiment"]}-{cell["id"]}',"scientific_cell":cell["id"],
                "experiment":cell["experiment"],"target":cell["target"],"family":family,
                "model":model,"backend":BACKENDS[model],"threads":thread_count(profile,model,family),
                "outer_name":cell["outer"],"outer":science["folds"][cell["outer"]],"params":params}
    all_finals={c["id"]:job(c,c["params"]) for c in science["fixed_finals"]}
    alias= science["shared_final_aliases"]
    finals=[j for k,j in all_finals.items() if k not in alias]
    final_aliases=[]
    proof_cache=set()
    for logical,physical in alias.items():
        match_jobs(all_finals[logical],all_finals[physical],proof_cache)
        final_aliases.append(dict(logical=all_finals[logical],representative_id=identity(all_finals[physical])))
    selected(finals[0])
    studies=[]
    refits=[]
    impl=study_build()
    for c in science["studies"]:
        space=proto[c["search"]+"_search"][c["model"]]
        conf=dict(job_template=job(c,proto["study_fixed"][c["model"]]),inner_mode="grouped",
                  inner_partitions=science["inner"][c["outer"]],optimization_seed=c["sampler_seed"],
                  optuna_version=env["packages"]["optuna"],study_implementation=impl,
                  sampler=dict(name="TPESampler",settings=dict(n_startup_trials=proto["n_startup_trials"])),
                  pruner="NopPruner",trial_order="sequential",direction="maximize",study_objective=proto["study_objective"],
                  search_space={k:dict(type="categorical",settings=dict(choices=v)) for k,v in space.items()})
        sid=identity(conf)
        studies.append(dict(id=sid,config=conf,trials=c["trials"],allowed_trial_states=["COMPLETE"]))
        refits.extend(dict(study=sid,budget=b) for b in c["prefixes"])
    bound=dict(schema="p5-production-campaign/1.2",campaign="paper5",scientific_manifest_sha256=expected_sha,
               studies=studies,finals=finals,refits=refits,final_aliases=final_aliases)
    if BOUND.exists() and read(BOUND)!=bound:
        raise ValueError("A different production binding already exists")
    save(BOUND,bound)
    return bound

def execute(bound,sha):
    import sys
    from contextlib import redirect_stdout,redirect_stderr
    from campaign import campaign_area
    area=campaign_area(bound["campaign"])
    area.mkdir(parents=True,exist_ok=True)
    terminal=sys.stdout
    print(f"Checking receiving profile and durable checkpoints. Logs: {area/'execution.log'}",flush=True)
    with lock(area/"orchestrator.lock"),(area/"execution.log").open("a",encoding="utf-8",buffering=1) as log:
        with redirect_stdout(log),redirect_stderr(log):
            try:
                execute_locked(bound,sha,area,terminal)
            except Exception:
                import traceback
                traceback.print_exc(file=log)
                raise
    print("Production manifest validation passed.",file=terminal,flush=True)

def execute_locked(bound,sha,area,terminal):
    import psutil
    from campaign import validate_manifest
    from campaign_checks import derived_refit
    from engine import run
    from studies import model_objective,run_study
    from receive import verify_certificate
    from preflight import verify_preflight
    from hardware import detected,compatible_host,pack_pair
    from parallel import assert_no_orphans,execute_pair
    from progress import Progress
    from workplan import WorkPlan,refit_key
    from checkpoint_inventory import inventory,final_sample
    from data import lease_receipt
    from partitions import split_path
    verify_certificate()
    proof=verify_preflight(bound,sha)
    profile=read(PROFILE)
    if not compatible_host(profile["hardware"],detected()):
        raise RuntimeError("Available cores decreased from the receiving profile")
    assert_no_orphans()
    science=read(ROSTER)
    protected=[BOUND,ROSTER,PROFILE,ENVIRONMENT,BASE/"design/protocol.json",BASE/"design/analysis_rules.json"]
    protected.extend(split_path(name) for name in science["folds"])
    protected.extend(split_path(x["name"]) for entries in science["inner"].values() for x in entries)
    with frozen_inputs(bound["finals"][0],protected=protected,extra_digests={BOUND:sha,ROSTER:bound["scientific_manifest_sha256"]}):
        plan=WorkPlan(bound,proof)
        verified=inventory(area,bound,plan)
        if len(plan.slots)!=18838:
            raise RuntimeError("Progress does not match the physical fit roster")
        with Progress(area,plan,sha,verified,terminal=terminal) as progress:
            def finish(job,key):
                sample=final_sample(area,job,plan.slots,key)
                if sample is None:
                    raise RuntimeError("A final fit is missing its verified commit")
                progress.complete_fit(key,*sample)
                print(job["label"],"committed",flush=True)
            def fit(job,key):
                if key in progress.done:
                    return
                progress.start_fit(key)
                try:
                    if run(job,area/"production",retry_failed=True)!="completed":
                        raise RuntimeError("A final fit did not complete")
                    finish(job,key)
                except Exception as exc:
                    progress.fail_fit(key,exc)
                    raise
            from collections import deque
            ready=deque()
            for job in bound["finals"]:
                if identity(job) in progress.done:
                    continue
                if job["family"]=="geo_plus_rac" and job["model"] in ("rf","lgbm"):
                    ready.append(job)
                else:
                    fit(job,identity(job))
            # Compare parallel batches with the current workload-calibrated serial estimate.
            receipt=lease_receipt()
            while ready:
                first=ready.popleft()
                second=ready[0] if ready else None
                slowdown=len(progress.pair_rates)>=3 and max(progress.pair_rates[-3:])<.9
                if second is None or slowdown or not pack_pair(first,second,profile,proof,psutil.virtual_memory().available):
                    fit(first,identity(first))
                    continue
                ready.popleft()
                jobs=(first,second)
                keys=[identity(job) for job in jobs]
                estimate=progress.estimate_serial(keys)
                for key in keys:
                    progress.start_fit(key)
                try:
                    exits,elapsed=execute_pair(jobs,area,profile,receipt)
                    for job,key,code in zip(jobs,keys,exits,strict=True):
                        if code==0:
                            finish(job,key)
                    if any(exits):
                        raise RuntimeError(f"Parallel refit did not complete: {exits}. See execution_logs.")
                    progress.pair_observation(elapsed,estimate)
                except Exception as exc:
                    for key in keys:
                        progress.fail_fit(key,exc)
                    raise
            prefixes={}
            for r in bound["refits"]:
                prefixes.setdefault(r["study"],[]).append(r["budget"])
            for entry in bound["studies"]:
                c=entry["config"]
                objective,verify=model_objective(c,observer=progress)
                sid,study=run_study(c,entry["trials"],objective,area=area/"studies",verify_result=verify)
                trials=[dict(number=t.number,state=t.state.name,params=t.params,value=t.value) for t in study.trials]
                for budget in prefixes[sid]:
                    fit(derived_refit(c,trials,budget),refit_key(sid,budget))
                print(c["job_template"]["label"],"study and refits committed",flush=True)
            if len(progress.done)!=len(plan.slots):
                raise RuntimeError("Verified physical progress is incomplete")
            report=validate_manifest(BOUND,sha)
    save(area/"independent_validation.json",report)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--scientific-sha256",required=True)
    cli.add_argument("--execute-bound-sha256")
    args=cli.parse_args()
    bound=materialize(args.scientific_sha256)
    sha=checksum(BOUND)
    print(f"Bound expected-job SHA-256 {sha}",flush=True)
    if args.execute_bound_sha256 is not None:
        if args.execute_bound_sha256!=sha:
            raise SystemExit("Authorized bound-manifest digest does not match")
        try:
            execute(bound,sha)
        except Exception as exc:
            raise SystemExit(f"Execution stopped: {exc}. See campaigns/paper5/execution.log.") from None

