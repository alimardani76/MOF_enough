"""Check the frozen scientific job matrix independently without fitting."""
import argparse
import csv
import gzip
import itertools
from collections import Counter
import math
import pandas as pd
from core import BASE,checksum,identity,read,save
from coverage import require,validate_cv,validate_outer
from data import SOURCE,CACHE,COLUMNS,META
from aliases import membership
from partitions import aligned_frame,split_path

def verify(path):
    m=read(path)
    proto=read(BASE/"design/protocol.json")
    cols=read(COLUMNS)
    meta=read(META)
    for p,key in [(SOURCE,"dataset_sha256"),(CACHE,"cache_sha256"),(COLUMNS,"column_manifest_sha256"),
        (BASE/"design/protocol.json","protocol_sha256"),(BASE/"design/analysis_rules.json","analysis_rules_sha256"),
        (BASE/"design/FIT_MATRIX.csv.gz","fit_matrix_sha256"),(META,"cache_identity_sha256")]:
        require(checksum(p)==m[key],f"Frozen file hash mismatch: {p.name}")
    require((meta["source_sha256"],meta["cache_sha256"],meta["manifest_sha256"])==
            (m["dataset_sha256"],m["cache_sha256"],m["column_manifest_sha256"]),"Cache provenance changed")
    frame=aligned_frame()
    populations={}
    for name,digest in m["folds"].items():
        data=read(split_path(name))
        require(identity(data)==digest,"Outer membership changed")
        _,test=validate_outer(frame,data)
        populations[name]=test
    hn=[f"balanced_group_fold_{i}" for i in range(4)]
    an=[f"alternative_group_fold_{i}" for i in range(6)]
    rn=[f"random_seed_{i}" for i in range(42,46)]
    require(set(populations)==set(hn+an+rn),"Expected 14 named outer folds")
    for names in (hn,an):
        require(sum(len(populations[o]) for o in names)==len(frame) and
                len(set.union(*(populations[o] for o in names)))==len(frame),"Grouped partition is incomplete")
    for name in hn:
        entries=m["inner"][name]
        inner=[read(split_path(e["name"])) for e in entries]
        require(len(inner)==3 and all(identity(s)==e["sha256"] and s["allocation"]==proto["inner_allocation"] for s,e in zip(inner,entries,strict=True)),
                "Expected three intact inner folds")
        validate_cv(frame,read(split_path(name)),inner,"grouped")
    full=set(itertools.product(cols["targets"],cols["descriptor_families"],("rf","lgbm","ridge"),m["folds"]))
    seen={(c["target"],c["family"],c["model"],c["outer"]) for c in m["fixed_finals"]}
    require(seen==full and len(seen)==len(m["fixed_finals"])==6804,"Wrong A fit grid")
    for c in m["fixed_finals"]:
        require(c["params"]==proto["A_fixed"][c["model"]] and identity({k:v for k,v in c.items() if k!="id"})==c["id"],
                "Fixed configuration identity changed")
    a_by_id={c["id"]:c for c in m["fixed_finals"]}
    alias=m["shared_final_aliases"]
    require(len(alias)==486 and set(alias)=={c["id"] for c in a_by_id.values() if c["outer"]=="alternative_group_fold_2"},
            "Shared pcu roster is incomplete")
    require(membership(read(split_path("alternative_group_fold_2")))==membership(read(split_path("balanced_group_fold_0"))),
            "Shared pcu ID order differs")
    for logical,physical in alias.items():
        a,b=a_by_id[logical],a_by_id[physical]
        require(b["outer"]=="balanced_group_fold_0" and {k:v for k,v in a.items() if k not in ("outer","id")}
                =={k:v for k,v in b.items() if k not in ("outer","id")},"Shared pcu configurations differ")
    count=Counter()
    expected={c["id"]:Counter({("fixed_outer","","",""):1}) for c in m["fixed_finals"]}
    b_seen=set()
    c_seen=set()
    for c in m["studies"]:
        sid=c["id"]
        e=c["experiment"]
        require(sid not in expected and sid==identity({k:v for k,v in c.items() if k!="id"}),"Duplicate or invalid study ID")
        require(c["family"] in proto["pairs"][c["target"]] and c["model"] in ("rf","lgbm"),"Nested family or model mismatch")
        if e=="B":
            require(c["sampler_seed"]==proto["sampler_seed_B"] and c["search"]=="expanded" and
                    c["prefixes"]==[10,30] and c["outer"] in hn,"Invalid Experiment B design")
            b_seen.add((c["target"],c["family"],c["model"],c["outer"]))
        else:
            require(e=="C" and c["sampler_seed"]==proto["sampler_seed_C"] and c["outer"] in proto["sensitivity_outer"]
                    and c["family"] in proto["pairs_C"].get(c["target"],[]),"Invalid sensitivity factor")
            c_seen.add((c["target"],c["family"],c["model"],c["outer"],c["search"]))
            require(c["search"] in ("historical","expanded") and c["prefixes"]==([10] if c["search"]=="historical" else [10,30]),
                    "Sensitivity search or budget changed")
        require(c["trials"]==max(c["prefixes"]),"Study prefix mismatch")
        expected[sid]=Counter({("inner",str(n+1),str(i),""):1 for n in range(c["trials"]) for i in range(3)})
        expected[sid].update({("tuned_outer","","",str(k)):1 for k in c["prefixes"]})
        count[e]+=1
    require(len(b_seen)==count["B"]==104 and len(c_seen)==count["C"]==48,"Incomplete nested study grid")
    cells={c["id"]:c for c in m["fixed_finals"]+m["studies"]}
    seen=set()
    totals=Counter()
    physical={exp:set() for exp in "ABC"}
    with gzip.open(BASE/"design/FIT_MATRIX.csv.gz","rt",encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            fit_id=r["fit_id"]
            require(fit_id not in seen and r["cell"] in expected,"Unexpected or repeated matrix fit")
            require(all(r[k]==cells[r["cell"]][k] for k in ("experiment","outer")),"Fit row is assigned to the wrong scientific cell")
            x=tuple(r[k] for k in ("kind","trial","inner_fold","prefix"))
            require(expected[r["cell"]][x]==1,"Unexpected fit slot")
            typed={k:r[k] for k in ("experiment","cell","kind","outer")}
            typed.update({k:int(r[k]) if r[k] else None for k in ("trial","inner_fold","prefix")})
            require(identity(typed)==fit_id,"Fit slot identity mismatch")
            binding={**typed,"cell":alias[r["cell"]],"outer":"balanced_group_fold_0"} if r["cell"] in alias else typed
            require(identity(binding)==r["physical_fit_id"],"Incorrect logical-to-physical fit mapping")
            physical[r["experiment"]].add(r["physical_fit_id"])
            expected[r["cell"]][x]-=1
            totals[r["experiment"]]+=1
            seen.add(fit_id)
    require(not any(+v for v in expected.values()) and dict(totals)==m["counts"]=={"A":6804,"B":9568,"C":2952},
            "Fit matrix coverage mismatch")
    physical_counts={k:len(v) for k,v in physical.items()}
    require(physical_counts==m["physical_counts"]=={"A":6318,"B":9568,"C":2952},"Physical fit count differs")
    return dict(physical_fits=sum(physical_counts.values()),logical_fits=len(seen),shared_aliases=len(alias),rows=len(frame),targets=len(cols["targets"]),families=len(cols["descriptor_families"]),
                validated_fits=len(seen),validated_studies=dict(count),expected_manifest_sha256=checksum(path))

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--save",action="store_true")
    args=cli.parse_args()
    result=verify(BASE/"design/EXPECTED_SCIENTIFIC_JOBS.json")
    if args.save:
        save(BASE/"design/ROSTER_VALIDATION.json",result)
    print(result)

