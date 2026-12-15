"""Nine-fit end-to-end certification on a deterministic, small cohort subset."""
import os
os.environ["PAPER5_CONTEXT"]="certification"
from admission import set_thread_environment
set_thread_environment()

import argparse
from core import BASE,atomic,checksum,identity,read,save
from data import CACHE,COLUMNS,META,PROFILE
from bind_runtime import bind

def prepare_subset():
    import pandas as pd
    base=BASE/"data/frozen.parquet"
    source_meta=read(BASE/"data/cache_identity.json")
    if checksum(base)!=source_meta["cache_sha256"]:
        raise ValueError("Canonical cohort hash mismatch")
    ids=pd.read_parquet(base,columns=["filename","Crystalnet"])
    groups=ids.Crystalnet.value_counts().head(10).index
    positions=[]
    for group in groups:
        rows=ids.index[ids.Crystalnet==group]
        positions.extend(sorted(rows,key=lambda i:identity(["certification-v1",ids.filename.iloc[i]]))[:150])
    source=pd.read_parquet(base).iloc[sorted(positions)].reset_index(drop=True)
    if not CACHE.exists():
        atomic(CACHE,lambda path:source.to_parquet(path,index=False,compression="zstd"))
    cached=pd.read_parquet(CACHE)
    pd.testing.assert_frame_equal(cached,source,check_exact=True)
    save(META,{**source_meta,"cache_sha256":checksum(CACHE),"rows":len(source),"ordered_ids_sha256":identity(source.filename.tolist())})
    return source,groups[-1]

def run():
    import optuna
    from campaign import campaign_area,validate_manifest
    from configuration import make_job
    from campaign_checks import derived_refit
    from partitions import save_outer,make_inner
    from studies import model_objective,run_study,study_build
    from engine import run as run_final
    from ledger import Ledger
    from errors import InfrastructureError
    import numpy as np
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    env,profile=bind()
    frame,group=prepare_subset()
    outer=frame.Crystalnet==group
    save_outer("cert_outer",frame.filename[~outer].tolist(),frame.filename[outer].tolist())
    inner=make_inner("cert_outer","grouped",3,941)
    jobs=[]
    confs=[]
    target="postcomb_CO2_0.015bar"
    for model,fam,backend,params in (
        ("rf","geometry_plus_topology","sklearnex-cpu",dict(n_estimators=12,max_depth=6,min_samples_leaf=2,max_features=.5)),
        ("lgbm","geo_plus_rac","lightgbm-cpu",dict(n_estimators=25,max_depth=5,num_leaves=15,min_child_samples=10))):
        threads=profile["rf_family_threads"].get(fam,profile["threads"][model]) if model=="rf" else profile["threads"][model]
        job=make_job(dict(label=f"cert-{model}",model=model,family=fam,backend=backend,threads=threads,
                          estimator_seed=42,target=target,outer_name="cert_outer",params=params))
        space={"min_samples_leaf" if model=="rf" else "num_leaves":dict(type="categorical",
               settings=dict(choices=[2 if model=="rf" else 15]))}
        confs.append(dict(job_template=job,inner_partitions=inner,inner_mode="grouped",
                          optuna_version=optuna.__version__,study_implementation=study_build(),
                          sampler=dict(name="TPESampler",settings=dict(n_startup_trials=10)),
                          pruner="NopPruner",optimization_seed=42,trial_order="sequential",study_objective="pooled-inner-oof-r2-v1",
                          direction="maximize",search_space=space))
    ridge=make_job(dict(label="cert-ridge",model="ridge",family="topology_only",backend="scikit-learn",
                  threads=1,estimator_seed=42,target=target,outer_name="cert_outer",params=dict(alpha=1.0)))
    area=campaign_area("reference")
    expected=BASE/"certification/expected.json"
    manifest=dict(schema="p5-production-campaign/1.1",campaign="reference",
                studies=[dict(id=identity(c),config=c,trials=1) for c in confs],finals=[ridge],
                refits=[dict(study=identity(c),budget=1) for c in confs])
    save(expected,manifest)
    expected_hash=checksum(expected)
    from data import frozen_inputs
    with frozen_inputs(ridge):
        checkpoint_check={}
        for c in confs:
            if c["job_template"]["model"]=="rf":
                from engine import evaluate
                from fold_evidence import checkpoint_path
                cp=checkpoint_path(area/"studies"/identity(c),0,0)
                if not cp.exists():
                    def interrupt_once(job,mode,on_fit):
                        if job["inner_name"]==inner[1]["name"]:
                            raise InfrastructureError("Certification interruption after committing inner fold 0")
                        return evaluate(job,mode=mode,on_fit=on_fit)
                    objective,verify=model_objective(c,evaluator=interrupt_once)
                    try:
                        run_study(c,1,objective,area=area/"studies",verify_result=verify)
                    except InfrastructureError as e:
                        if not str(e).startswith("Certification interruption"):
                            raise
                    else:
                        raise RuntimeError("Expected controlled interruption did not occur")
                before=checksum(cp)
            objective,verify=model_objective(c)
            sid,study=run_study(c,1,objective,area=area/"studies",verify_result=verify)
            if c["job_template"]["model"]=="rf":
                checkpoint_check=dict(first_fold_sha256=before,unchanged_after_resume=before==checksum(cp))
                if not checkpoint_check["unchanged_after_resume"]:
                    raise ValueError("Fold checkpoint changed during resume")
            trials=[dict(number=t.number,state=t.state.name,params=t.params,value=t.value) for t in study.trials]
            jobs.append(derived_refit(c,trials,1))
        jobs.append(ridge)
        for job in jobs:
            run_final(job,area/"production")
        result=validate_manifest(expected,expected_hash)
    predictions={}
    for job in jobs:
        folder=area/"production"/"fits"/identity(job)
        predictions[job["label"]]=dict(path=(folder/"predictions.parquet").relative_to(BASE).as_posix(),
                    sha256=checksum(folder/"predictions.parquet"))
    fit_starts=sum(e["state"]=="running" for e in Ledger(area/"production/ledger.sqlite").rows("events"))
    if fit_starts!=3:
        raise ValueError("Unexpected certification refit count")
    result.update(training_rows=int((~outer).sum()),evaluation_rows=int(outer.sum()),fits=6+fit_starts,
                  checkpoint=checkpoint_check,predictions=predictions)
    save(BASE/"certification/result.json",result)
    print(result,flush=True)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.parse_args()
    run()

