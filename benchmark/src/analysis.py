"""Calculate paired scientific evidence from a validated production campaign."""
import argparse
import csv
import hashlib
import itertools
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from core import BASE,checksum,identity,read,save
from campaign import campaign_area,validate_manifest
from campaign_checks import derived_refit
from configuration import local
from data import COLUMNS
from production import BOUND,ROSTER

KS=(100,500,1000)

class Csv:
    def __init__(self,path):
        self.final=path
        self.temp=path.with_suffix(".csv.partial")
        self.file=self.temp.open("w",encoding="utf-8",newline="")
        self.writer=None

    def add(self,row):
        if self.writer is None:
            self.writer=csv.DictWriter(self.file,fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)

    def close(self,success):
        self.file.close()
        if success:
            self.temp.replace(self.final)
        else:
            self.temp.unlink(missing_ok=True)

def aligned(frames, require_truth=True):
    ref=frames[0]
    for f in frames[1:]:
        if not ref.structure_id.equals(f.structure_id) or not ref.topology.equals(f.topology):
            raise ValueError("Prediction structure order or topology differs")
        if require_truth and not ref.y_true.equals(f.y_true):
            raise ValueError("Prediction ground truth differs")
    if not ref.structure_id.is_unique:
        raise ValueError("Duplicate held-out structures in comparison")

def partition(fold):
    return "historical_grouped" if fold.startswith("balanced_") else (
        "alternative_grouped" if fold.startswith("alternative_") else "random")

def grouping(f):
    codes,labels=pd.factorize(f.topology,sort=True)
    return codes,labels

def regression_sufficient(f, pred, codes, ng):
    y=f.y_true.to_numpy(np.float64)
    e=np.asarray(pred,dtype=np.float64)-y
    y=y-y.mean()
    return np.stack([np.bincount(codes,weights=v,minlength=ng) for v in (np.ones(len(y)),y,y*y,np.abs(e),e*e)],axis=1)

def summarize(stat, count=None, weighting="structure"):
    weights=np.ones(len(stat)) if count is None else count
    if weighting=="topology":
        weights=weights/stat[:,0]
    totals=weights@stat
    n,sy,y2,ae,se=totals.T
    tss=y2-sy*sy/n
    r2=np.full_like(tss,np.nan,dtype=float)
    np.divide(se,tss,out=r2,where=tss>0)
    return np.asarray(1-r2),np.asarray(ae/n),np.asarray(np.sqrt(se/n))

def scalar(v):
    return float(v) if np.isfinite(v) else None

def hit_vector(y,p,ids,k):
    n=min(k,len(y))
    true=np.lexsort((ids,-y))[:n]
    selected=np.lexsort((ids,-p))[:n]
    hit=np.zeros(len(y),dtype=np.int8)
    hit[np.intersect1d(true,selected)]=1
    truth=np.zeros(len(y),dtype=np.int8)
    truth[true]=1
    return truth,hit

def resamples(seed,reps,groups,minimum):
    if groups<minimum:
        return None
    r=np.random.default_rng(seed)
    return r.multinomial(groups,np.full(groups,1/groups),size=reps)

def bounds(values):
    if values is None:
        return None,None
    finite=np.asarray(values)[np.isfinite(values)]
    if not len(finite):
        return None,None
    a,b=np.quantile(finite,[.025,.975])
    return float(a),float(b)

def seed_for(seed,*parts):
    return seed^int(identity(list(parts))[:8],16)

def metric_row(f):
    codes,groups=grouping(f)
    stat=regression_sufficient(f,f.prediction,codes,len(groups))
    row=dict(rows=len(f),topologies=len(groups))
    for w in ("structure","topology"):
        for name,value in zip(("r2","mae","rmse"),summarize(stat,weighting=w),strict=True):
            row[f"{w}_{name}"]=scalar(value)
    ids=f.structure_id.to_numpy(str)
    y=f.y_true.to_numpy(float)
    p=f.prediction.to_numpy(float)
    row["spearman"]=scalar(spearmanr(y,p).statistic) if np.ptp(p)>0 and np.ptp(y)>0 else None
    for k in KS:
        truth,hit=hit_vector(y,p,ids,k)
        row[f"recall_{k}"]=hit.sum()/truth.sum()
    return row

def compare_set(tag,frames,outputs,settings,collection,folds=None):
    names=sorted(frames)
    if len(names)<2:
        return {},{}
    ref=frames[names[0]]
    aligned(list(frames.values()))
    codes,groups=grouping(ref)
    draws=resamples(seed_for(settings["bootstrap_seed"],*map(str,tag.values())),
                    settings["bootstrap_reps"],len(groups),settings["minimum_topology_groups_for_conditional_interval"])
    stats={k:regression_sufficient(f,f.prediction,codes,len(groups)) for k,f in frames.items()}
    est={}
    boot={}
    for name in names:
        for w in ("structure","topology"):
            est[name,w]=summarize(stats[name],weighting=w)
            boot[name,w]=None if draws is None else summarize(stats[name],draws,w)
    losses={}
    for a,b in itertools.combinations(names,2):
        for w in ("structure","topology"):
            cols={}
            for i,key in enumerate(("r2","mae","rmse")):
                delta=est[b,w][i]-est[a,w][i]
                sample=None if draws is None else boot[b,w][i]-boot[a,w][i]
                lo,hi=bounds(sample)
                cols.update({f"delta_{key}":scalar(delta),f"{key}_conditional_lo":lo,f"{key}_conditional_hi":hi})
                if key=="r2":
                    losses[a,b,w]=(scalar(delta),hi)
                    losses[b,a,w]=(scalar(-delta),None if lo is None else -lo)
            outputs["contrasts"].add({**tag,"collection":collection,"left":a,"right":b,"weighting":w,
                                      "rows":len(ref),"topologies":len(groups),**cols})
    fold_slices=[slice(0,len(ref))] if folds is None else folds
    ids=ref.structure_id.to_numpy(str)
    y=ref.y_true.to_numpy(float)
    pred={k:f.prediction.to_numpy(float) for k,f in frames.items()}
    recall={}
    for k in KS:
        hits={}
        denominator=np.zeros(len(groups))
        for name in names:
            counts=np.zeros(len(groups))
            for sl in fold_slices:
                tr,ht=hit_vector(y[sl],pred[name][sl],ids[sl],k)
                counts+=np.bincount(codes[sl],weights=ht,minlength=len(groups))
                if name==names[0]:
                    denominator+=np.bincount(codes[sl],weights=tr,minlength=len(groups))
            hits[name]=counts
            recall[name,k]=counts.sum()/denominator.sum()
        for a,b in itertools.combinations(names,2):
            h=hits[b]-hits[a]
            interval=None
            if draws is not None:
                denom=draws@denominator
                interval=np.divide(draws@h,denom,out=np.full(denom.shape,np.nan),where=denom>0)
            lo,hi=bounds(interval)
            outputs["screening"].add({**tag,"collection":collection,"left":a,"right":b,"k":k,
                "left_recall":recall[a,k],"right_recall":recall[b,k],"delta_recall":h.sum()/denominator.sum(),
                "conditional_lo":lo,"conditional_hi":hi,"fold_local_shortlists":len(fold_slices),"topologies":len(groups)})
    return losses,recall

def reconstruction(a,b,d,floor,factor=None):
    aligned([a,b,d],False)
    x,y=a.prediction.to_numpy(float),b.prediction.to_numpy(float)
    if factor is None:
        return x-y,0,0
    return np.log(np.maximum(x,floor))-np.log(np.maximum(y,floor))+np.log(factor),int((x<floor).sum()),int((y<floor).sum())

def analyze(expected_sha, output):
    import sqlite3
    from campaign_checks import read_db
    evidence=validate_manifest(BOUND,expected_sha)
    bound=read(BOUND)
    roster=read(ROSTER)
    a_rules=BASE/"design/analysis_rules.json"
    if checksum(a_rules)!=roster["analysis_rules_sha256"]:
        raise ValueError("Frozen analysis rules changed")
    rule=read(a_rules)
    settings=read(BASE/"design/protocol.json")["analysis"]
    area=campaign_area("paper5")
    fits=area/"production/fits"
    lookup={c["id"]:c for c in roster["studies"]}
    refits=defaultdict(list)
    for r in bound["refits"]:
        refits[r["study"]].append(r["budget"])
    job_index={}
    for job in bound["finals"]:
        job_index[("A","fixed",None,None,job["target"],job["model"],job["family"],job["outer_name"])]=job
    physical={identity(job):job for job in bound["finals"]}
    for a in bound["final_aliases"]:
        logical=a["logical"]
        job_index[("A","fixed",None,None,logical["target"],logical["model"],logical["family"],logical["outer_name"])]=physical[a["representative_id"]]
    for s in bound["studies"]:
        c=lookup[s["config"]["job_template"]["scientific_cell"]]
        with read_db(area/"studies"/s["id"]/"trials.sqlite") as db:
            import json
            trials=[dict(number=n,state=st,params=json.loads(p),value=json.loads(r).get("value"))
                    for n,p,st,r in db.execute("SELECT number,params,state,result FROM trials ORDER BY number")]
        for budget in refits[s["id"]]:
            job=derived_refit(s["config"],trials,budget)
            job_index[(c["experiment"],c["search"],c["sampler_seed"],budget,c["target"],c["model"],c["family"],c["outer"])]=job

    def get(key):
        return pd.read_parquet(fits/identity(job_index[key])/"predictions.parquet")
    output.mkdir(parents=True,exist_ok=True)
    handles={k:Csv(output/f"{k}.csv") for k in ("metrics","topology_metrics","contrasts","screening","recommendations",
                                                "partition_sensitivity","reconstruction","fold3_new_error")}
    good=False
    try:
        by_target_model=defaultdict(list)
        for key in job_index:
            e,search,s,b,t,m,f,o=key
            by_target_model[t,m].append(key)
            frame=get(key)
            tag=dict(experiment=e,search=search,sampler_seed=s,prefix=b,target=t,model=m,family=f,fold=o)
            handles["metrics"].add({**tag,**metric_row(frame)})
            for g,d in frame.groupby("topology",sort=False,observed=True):
                y=d.y_true.to_numpy(float)
                pv=d.prediction.to_numpy(float)
                err=pv-y
                ss=np.square(y-y.mean()).sum()
                row=dict(topology=g,rows=len(d),r2=scalar(1-np.square(err).sum()/ss) if ss>0 else None,
                    mae=np.abs(err).mean(),rmse=np.sqrt(np.square(err).mean()),mean_error=err.mean())
                handles["topology_metrics"].add({**tag,**row})
                if o=="balanced_group_fold_3":
                    handles["fold3_new_error"].add({**tag,**row})
        partition_cache={}
        for (t,m),keys in by_target_model.items():
            fixed=[k for k in keys if k[0]=="A"]
            for fold in sorted({k[-1] for k in fixed}):
                fs={k[-2]:get(k) for k in fixed if k[-1]==fold}
                compare_set(dict(target=t,model=m,fold=fold,partition=partition(fold),experiment="A"),
                            fs,handles,settings,"descriptor_fold")
            for part in ("historical_grouped","alternative_grouped"):
                ordered=[o for o in roster["folds"] if partition(o)==part]
                grp=defaultdict(list)
                for o in ordered:
                    for k in fixed:
                        if k[-1]==o:
                            grp[k[-2]].append(get(k))
                combined={f:pd.concat(a,ignore_index=True) for f,a in grp.items()}
                lengths=[len(x) for x in next(iter(grp.values()))]
                endpoints=np.cumsum([0,*lengths])
                slices=[slice(a,b) for a,b in zip(endpoints[:-1],endpoints[1:],strict=True)]
                for family,frame in combined.items():
                    pooled=metric_row(frame)
                    for k in KS:
                        hits=0
                        count=0
                        for sl in slices:
                            q=frame.iloc[sl]
                            truth,hit=hit_vector(q.y_true.to_numpy(float),q.prediction.to_numpy(float),q.structure_id.to_numpy(str),k)
                            hits+=hit.sum()
                            count+=truth.sum()
                        pooled[f"recall_{k}"]=hits/count
                    handles["metrics"].add(dict(experiment="A",search="fixed",sampler_seed=None,prefix=None,
                        target=t,model=m,family=family,fold=part,**pooled))
                loss,recall=compare_set(dict(target=t,model=m,fold="pooled",partition=part,experiment="A"),
                                combined,handles,settings,"descriptor_partition",slices)
                partition_cache[t,m,part]=(loss,recall)
            nested=defaultdict(dict)
            effects=defaultdict(dict)
            for k in keys:
                e,search,s,b,_,_,f,o=k
                if e=="A":
                    continue
                nested[e,search,s,b,o][f]=k
                if search=="expanded":
                    effects["budget",e,s,f,o][str(b)]=k
                    effects["sampler","BC",b,f,o][str(s)]=k
                if e=="C" and b==10:
                    effects["space",e,s,f,o][search]=k
            for (e,search,s,b,o),mapping in nested.items():
                compare_set(dict(target=t,model=m,fold=o,partition="historical_grouped",experiment=e),
                            {f:get(k) for f,k in mapping.items()},handles,settings,f"descriptor_{search}_{s}_{b}")
            for (factor,e,context,f,o),mapping in effects.items():
                if len(mapping)==2:
                    compare_set(dict(target=t,model=m,fold=o,partition="historical_grouped",experiment=e),
                                {v:get(k) for v,k in mapping.items()},handles,settings,f"{factor}_{f}_{context}")
        recommend(partition_cache,rule,settings,handles)
        reconstruct_all(get,job_index,settings,rule,handles)
        save(output/"INPUT_VALIDATION.json",evidence)
        good=True
    finally:
        for handle in handles.values():
            handle.close(good)

def recommend(cache,rule,settings,handles):
    order=rule["operational_order"]
    for target in sorted({k[0] for k in cache}):
        libs=[k for k in cache if k[0]==target]
        screen=[k for k in libs if k[1] in ("rf","lgbm")]
        chosen_screen=[f for f in order if all(all(cache[k][1][f,n]>=max(cache[k][1][g,n] for g in order)-1e-12
                        for n in KS) for k in screen)]
        for model in sorted({k[1] for k in libs}):
            a=cache[target,model,"historical_grouped"]
            b=cache[target,model,"alternative_grouped"]
            for (left,right,w),(av,_) in sorted(a[0].items()):
                bv=b[0][left,right,w][0]
                handles["partition_sensitivity"].add(dict(target=target,model=model,left=left,right=right,
                    weighting=w,historical_gap=av,alternative_gap=bv,difference=bv-av if av is not None and bv is not None else None,
                    sign_reversal=bool(av is not None and bv is not None and av*bv<0)))
        for tol in settings["sensitivity_tolerances"]:
            viable=[]
            for f in order:
                gaps=[cache[k][0][f,g,w] for k in libs for g in order if f!=g for w in ("structure","topology")]
                if all(point is not None and upper is not None and point<=tol and upper<=tol for point,upper in gaps):
                    viable.append(f)
            pick=viable[0] if viable else "inconclusive"
            penalties=([max(cache[k][1][g,n] for g in order)-cache[k][1][pick,n] for k in screen for n in KS]
                if viable else [])
            handles["recommendations"].add(dict(target=target,tolerance=tol,
                primary=tol==settings["primary_tolerance"],regression_family=pick,regression_eligible=";".join(viable),
                screening_family=chosen_screen[0] if chosen_screen else "inconclusive",
                screening_tied_leaders=";".join(chosen_screen),max_screening_penalty=max(penalties) if penalties else None,
                screening_deficit_flag=bool(penalties and max(penalties)>settings["screening_recall_gap_flag"])))

def reconstruct_all(get,job_index,settings,rule,handles):
    manifest=read(COLUMNS)
    recon={d["direct_log_selectivity_target"]:(d["numerator_uptake_target"],d["denominator_uptake_target"],d["composition_factor"])
           for d in manifest["posthoc_selectivity_definitions"].values()}
    recon.update({t:(h,l,None) for t,(h,l) in rule["working_capacity_components"].items()})
    for key in job_index:
        e,space,s,b,target,model,family,fold=key
        if e!="A" or target not in recon:
            continue
        hi,lo,factor=recon[target]
        a,q=(get((e,space,s,b,t,model,family,fold)) for t in (hi,lo))
        d=get(key)
        prediction,low_num,low_den=reconstruction(a,q,d,settings["log_uptake_floor"],factor)
        if factor is None and not np.allclose(a.y_true.to_numpy()-q.y_true.to_numpy(),d.y_true.to_numpy(),rtol=0,atol=1e-8):
            raise ValueError("Working-capacity reconstruction truth does not match canonical target")
        rec=d.assign(prediction=prediction)
        handles["reconstruction"].add(dict(target=target,model=model,family=family,fold=fold,
            high_or_numerator=hi,low_or_denominator=lo,floor_hits_num=low_num,floor_hits_den=low_den,
            **{"direct_"+k:v for k,v in metric_row(d).items()},**{"reconstructed_"+k:v for k,v in metric_row(rec).items()}))
        compare_set(dict(target=target,model=model,fold=fold,partition=partition(fold),experiment=e),
                    {"direct":d,"reconstructed":rec},handles,settings,"direct_vs_reconstructed_"+family)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--expected-bound-sha256",required=True)
    cli.add_argument("--output",required=True)
    args=cli.parse_args()
    analyze(args.expected_bound_sha256,local(args.output))

