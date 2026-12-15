"""Independent, whole-CV validation of ID and topology membership."""
from collections import Counter
from core import identity, read
from errors import IntegrityError

def require(condition,message):
    if not condition:
        raise IntegrityError(message)

def indices(split,field,size):
    rows=split.get(field)
    require(isinstance(rows,list) and bool(rows)
            and all(type(i) is int and 0<=i<size for i in rows),
            f"Invalid {field} indices")
    require(len(set(rows))==len(rows),f"Duplicate {field} indices")
    return set(rows)

def validate_outer(frame,outer):
    require(frame.filename.notna().all() and frame.filename.is_unique and frame.Crystalnet.notna().all(),
            "Invalid canonical identifiers or topology")
    require(outer.get("role")=="outer" and type(outer.get("grouped")) is bool,"Invalid outer contract")
    require(outer["source_order"]==identity(frame.filename.tolist()),"Outer ID order mismatch")
    train,test=(indices(outer,k,len(frame)) for k in ("train","test"))
    require(not train&test and len(train|test)==len(frame),"Outer split must partition the canonical cohort")
    if outer["grouped"]:
        require(set(frame.Crystalnet.iloc[outer["train"]]).isdisjoint(frame.Crystalnet.iloc[outer["test"]]),
                "Outer topology leakage")
    return train,test

def validate_cv(frame,outer,splits,mode):
    train,test=validate_outer(frame,outer)
    require(mode in ("grouped","random") and len(splits)>=2,"Invalid inner-CV design")
    coverage=Counter()
    group_coverage=Counter()
    results=[]
    seed=splits[0].get("seed")
    require(type(seed) is int,"Inner seed must be explicit")
    for i,split in enumerate(splits):
        require(type(split.get("fold")) is int and split.get("fold")==i and split.get("n_splits")==len(splits)
                and split.get("mode")==mode and split.get("grouped") is (mode=="grouped") and split.get("seed")==seed,
                "Inner fold numbering, mode or seed mismatch")
        require(split.get("outer")==identity(outer) and split.get("source_order")==outer["source_order"],
                "Inner split lineage mismatch")
        fit,val=(indices(split,k,len(frame)) for k in ("train","test"))
        require((fit|val).isdisjoint(test),"Inner partition contains outer-test rows")
        require(not fit&val and fit|val==train,"Inner fold does not partition the full outer training cohort")
        tr=frame.iloc[split["train"]]
        va=frame.iloc[split["test"]]
        val_groups=set(va.Crystalnet)
        if mode=="grouped":
            require(set(tr.Crystalnet).isdisjoint(val_groups),"Inner topology leakage")
            group_coverage.update(val_groups)
        coverage.update(val)
        results.append(dict(fold=i,split_sha256=identity(split),train_rows=len(tr),test_rows=len(va),
                       train_ids_sha256=identity(tr.filename.tolist()),validation_ids_sha256=identity(va.filename.tolist())))
    require(set(coverage)==train and all(n==1 for n in coverage.values()),
            "Inner validation rows must cover outer training exactly once")
    if mode=="grouped":
        require(all(n==1 for n in group_coverage.values()),"A topology group appears in several validation folds")
    return results

def load_coverage(config, frame=None):
    from partitions import aligned_frame,split_path
    frame=aligned_frame() if frame is None else frame
    job=config["job_template"]
    outer=read(split_path(job["outer_name"]))
    require(identity(outer)==job["outer"],"Outer partition checksum mismatch")
    splits=[read(split_path(entry["name"])) for entry in config["inner_partitions"]]
    require(all(identity(s)==e["sha256"] for s,e in zip(splits,config["inner_partitions"],strict=True)),
            "Inner partition checksum mismatch")
    return outer,validate_cv(frame,outer,splits,config["inner_mode"])

