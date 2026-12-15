"""Build the portable science roster without importing or calling a model."""
import argparse
import csv
import gzip
import io
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from core import BASE,atomic,checksum,identity,read,save,table
from coverage import validate_outer,validate_cv
from partitions import aligned_frame,make_inner,split_path
from data import COLUMNS,CACHE,META
from admission import BACKENDS
from aliases import membership

def write_fit_matrix(path,rows):
    def write(p):
        with p.open("wb") as stream, gzip.GzipFile(fileobj=stream,mode="wb",mtime=0) as zipped:
            with io.TextIOWrapper(zipped,encoding="utf-8",newline="") as out:
                w=csv.DictWriter(out,fieldnames=("fit_id","physical_fit_id","experiment","cell","kind","outer","trial","inner_fold","prefix"))
                w.writeheader()
                w.writerows(rows)
    atomic(path,write)

def build():
    meta=read(META)
    if checksum(CACHE)!=meta["cache_sha256"] or checksum(COLUMNS)!=meta["manifest_sha256"]:
        raise ValueError("Frozen cohort inputs changed")
    frame=aligned_frame()
    n=len(frame)
    manifest=read(COLUMNS)
    protocol=read(BASE/"design/protocol.json")
    splits_from_history=BASE/"history/splits"
    random_from_history=BASE/"history/splits"
    folds,info={},[]
    def registered(name,tr,te,grouped,lineage,original_hash=None):
        d=dict(role="outer",source_order=meta["ordered_ids_sha256"],grouped=grouped,train=list(map(int,tr)),
               test=list(map(int,te)),provenance=lineage)
        validate_outer(frame,d)
        save(split_path(name),d)
        folds[name]=identity(d)
        info.append(dict(name=name,train=len(tr),test=len(te),test_topologies=frame.Crystalnet.iloc[te].nunique(),
                         largest_test_group=int(frame.Crystalnet.iloc[te].value_counts().iloc[0]),
                         source_sha256=original_hash,assignment_sha256=folds[name],lineage=lineage))
        return d
    for seed in range(42,46):
        name=f"random_seed_{seed}"
        p=random_from_history/(name+".json")
        old=read(p)
        tr,te=train_test_split(np.arange(n),test_size=.2,random_state=seed,shuffle=True)
        if tr.tolist()!=old["train"] or te.tolist()!=old["test"]:
            raise ValueError(f"Recovered random split recipe mismatch: {name}")
        registered(name,tr,te,False,"Saved historical positions on canonical order; Computer B ID identity unproven",checksum(p))
    assigned={}
    for i in (1,2,3):
        p=splits_from_history/f"balanced_group_fold_{i}.json"
        assigned[i]=set(read(p)["test_groups"]),checksum(p)
    groups=frame.Crystalnet.value_counts().to_dict()
    assigned[0]=set(groups).difference(*(x[0] for x in assigned.values())),None
    historical=[]
    for i in range(4):
        labels,h=assigned[i]
        test=frame.Crystalnet.isin(labels).to_numpy()
        d=registered(f"balanced_group_fold_{i}",np.flatnonzero(~test),np.flatnonzero(test),True,
                     "Inferred complement of the other three Computer B group lists" if i==0 else "Computer B topology list",h)
        historical.extend(d["test"])
    if sorted(historical)!=list(range(n)):
        raise ValueError("Historical grouped folds do not cover the cohort exactly once")

    # Constrained greedy assignment with one dominant topology anchor per bin.
    # Seeded hashes break group size ties and order the five anchors within the first five bins.
    seed=protocol["alternative_partition_seed"]
    order=sorted(groups,key=lambda g:(-groups[g],identity([seed,g])))
    bins=[{g} for g in sorted(order[:5],key=lambda g:identity([seed,g]))]+[set()]
    sizes=[sum(groups[g] for g in labels) for labels in bins]
    # At every step, add the next-largest remaining group to the smallest bin.
    for g in order[5:]:
        i=min(range(6),key=lambda j:(sizes[j],identity([seed,g,j])))
        bins[i].add(g)
        sizes[i]+=groups[g]
    if set.union(*bins)!=set(groups) or sum(map(len,bins))!=len(groups) or any(not b for b in bins):
        raise ValueError("Six-fold topology partition failed")
    for i,labels in enumerate(bins):
        test=frame.Crystalnet.isin(labels).to_numpy()
        registered(f"alternative_group_fold_{i}",np.flatnonzero(~test),np.flatnonzero(test),True,
                   "Independent seeded six-fold assignment with dominant topology anchors")
    table(BASE/"design/PARTITION_AUDIT.csv",info)
    hist_names=[f"balanced_group_fold_{i}" for i in range(4)]
    inner={name:make_inner(name,"grouped",3,protocol["inner_seed"]) for name in hist_names}
    for name in hist_names:
        validate_cv(frame,read(split_path(name)),[read(split_path(x["name"])) for x in inner[name]],"grouped")
    table(BASE/"design/INNER_PARTITION_AUDIT.csv",[dict(outer=name,fold=i,train=len(v["train"]),validation=len(v["test"]),
        validation_groups=frame.Crystalnet.iloc[v["test"]].nunique()) for name,entries in inner.items()
        for i,v in enumerate(read(split_path(e["name"])) for e in entries)])
    targets=manifest["targets"]
    families=list(manifest["descriptor_families"])
    models=list(BACKENDS)
    if len(targets)!=27 or len(families)!=6 or len(folds)!=14:
        raise ValueError("A matrix cardinality mismatch")
    finals,studies=[],[]
    for name in folds:
        for t in targets:
            for fam in families:
                for model in models:
                    job=dict(experiment="A",outer=name,target=t,family=fam,model=model,params=protocol["A_fixed"][model])
                    finals.append(dict(**job,id=identity(job)))
    physical={ (f["target"],f["family"],f["model"]):f["id"] for f in finals if f["outer"]=="balanced_group_fold_0" }
    alias={f["id"]:physical[f["target"],f["family"],f["model"]] for f in finals if f["outer"]=="alternative_group_fold_2"}
    if membership(read(split_path("alternative_group_fold_2"))) != membership(read(split_path("balanced_group_fold_0"))):
        raise ValueError("pcu holdout ordered memberships differ")
    def study(experiment,name,t,fam,model,kind,sampler,budgets):
        d=dict(experiment=experiment,outer=name,target=t,family=fam,model=model,search=kind,sampler_seed=sampler,
               prefixes=budgets,trials=max(budgets))
        studies.append(dict(**d,id=identity(d)))
    for t,pairs in protocol["pairs"].items():
        if t not in targets or len(set(pairs))!=len(pairs) or set(pairs)-set(families):
            raise ValueError("Invalid nested target or descriptor family")
        for fam in pairs:
            for model in ("rf","lgbm"):
                for name in hist_names:
                    study("B",name,t,fam,model,"expanded",protocol["sampler_seed_B"],[10,30])
                if fam not in protocol["pairs_C"].get(t,[]):
                    continue
                for name in protocol["sensitivity_outer"]:
                    study("C",name,t,fam,model,"expanded",protocol["sampler_seed_C"],[10,30])
                    study("C",name,t,fam,model,"historical",protocol["sampler_seed_C"],[10])
    per_fit=[]
    def row(cell,kind,trial=None,fold=None,prefix=None):
        r=dict(experiment=cell["experiment"],cell=cell["id"],kind=kind,outer=cell["outer"],trial=trial,inner_fold=fold,prefix=prefix)
        fit_id=identity(r)
        physical_id=identity({**r,"cell":alias[cell["id"]],"outer":"balanced_group_fold_0"}) if cell["id"] in alias else fit_id
        per_fit.append(dict(fit_id=fit_id,physical_fit_id=physical_id,**r))
    for f in finals:
        row(f,"fixed_outer")
    for s in studies:
        for t in range(s["trials"]):
            for i in range(3):
                row(s,"inner",t+1,i)
        for k in s["prefixes"]:
            row(s,"tuned_outer",prefix=k)
    counts={exp:sum(r["experiment"]==exp for r in per_fit) for exp in "ABC"}
    if counts!={"A":6804,"B":9568,"C":2952} or len({r["fit_id"] for r in per_fit})!=19324:
        raise ValueError("Unexpected fit accounting")
    write_fit_matrix(BASE/"design/FIT_MATRIX.csv.gz",per_fit)
    physical_counts={exp:len({r["physical_fit_id"] for r in per_fit if r["experiment"]==exp}) for exp in "ABC"}
    if len(alias)!=486 or physical_counts!={"A":6318,"B":9568,"C":2952}:
        raise ValueError("Unexpected shared-fit accounting")
    m=dict(schema="paper5-scientific-roster/1.1",dataset_sha256=meta["source_sha256"],cache_sha256=meta["cache_sha256"],
           column_manifest_sha256=meta["manifest_sha256"],protocol_sha256=checksum(BASE/"design/protocol.json"),
           analysis_rules_sha256=checksum(BASE/"design/analysis_rules.json"),
           fit_matrix_sha256=checksum(BASE/"design/FIT_MATRIX.csv.gz"),folds=folds,inner=inner,
           fixed_finals=finals,studies=studies,counts=counts,physical_counts=physical_counts,shared_final_aliases=alias,
           cache_identity_sha256=checksum(META))
    save(BASE/"design/EXPECTED_SCIENTIFIC_JOBS.json",m)
    print(counts, len(studies), flush=True)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.parse_args()
    build()


