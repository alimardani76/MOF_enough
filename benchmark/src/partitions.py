"""Create new, explicitly named splits under the patch directory."""
import re
import numpy as np
import pandas as pd
from fold_assignment import balanced_groups
from core import BASE, identity, read, save
from data import CACHE, META, SPLITS
from coverage import validate_cv, validate_outer
from errors import IntegrityError

def split_path(name):
    if not isinstance(name,str) or not re.fullmatch(r"[a-zA-Z0-9_-]+",name):
        raise IntegrityError("Invalid partition name")
    return SPLITS/(name+".json")

def aligned_frame():
    frame=pd.read_parquet(CACHE,columns=["filename","Crystalnet"])
    meta=read(META)
    if len(frame)!=meta["rows"] or identity(frame.filename.tolist())!=meta["ordered_ids_sha256"]:
        raise IntegrityError("Canonical ID order mismatch")
    return frame

def save_outer(name,train_ids,test_ids,grouped=True):
    frame=aligned_frame()
    idx=pd.Index(frame.filename)
    c=dict(train=idx.get_indexer(train_ids).tolist(),test=idx.get_indexer(test_ids).tolist(),
           grouped=grouped,source_order=identity(idx.tolist()),role="outer")
    validate_outer(frame,c)
    path=split_path(name)
    if path.exists() and read(path)!=c:
        raise IntegrityError("Named outer partition already exists with different membership")
    save(path,c)
    return c

def make_inner(outer_name, mode, n_splits, seed):
    if mode!="grouped":
        raise ValueError(mode)
    outer=read(split_path(outer_name))
    frame=aligned_frame()
    ix=np.asarray(outer["train"],dtype=np.int64)
    outer_hash=identity(outer)
    groups=frame.Crystalnet.iloc[ix].tolist()
    assigned=balanced_groups(groups,n_splits,seed)
    fold_id=np.asarray([assigned[g] for g in groups])
    splits=[]
    for i in range(n_splits):
        tr,va=fold_id!=i,fold_id==i
        splits.append(dict(train=ix[tr].tolist(),test=ix[va].tolist(),grouped=mode=="grouped",
                    outer=outer_hash,source_order=outer["source_order"],seed=seed,mode=mode,fold=i,n_splits=n_splits,allocation="longest-first-whole-topology-v1"))
    validate_cv(frame,outer,splits,mode)
    for split in splits:
        save(split_path("inner-"+identity(split)),split)
    return [dict(name="inner-"+identity(split),sha256=identity(split)) for split in splits]

