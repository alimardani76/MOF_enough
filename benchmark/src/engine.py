import argparse
import logging
import platform
import sys
import time
import traceback
import warnings
import importlib.metadata as md
from core import BASE, identity, checksum, read, save, atomic, lock
from errors import BackendError, IntegrityError
from ledger import Ledger, FILES, recovery_state

BUILD_FILES = ("core.py","data.py","ledger.py","engine.py","admission.py","parameters.py","errors.py","oof.py")
def build_identity():
    return identity({name:checksum(BASE/"src"/name) for name in BUILD_FILES})

def split_check(split, frame, outer=None):
    import numpy as np
    train, test = (np.array(split[k], dtype=np.int64) for k in ("train","test"))
    for name, ix in (("train",train),("test",test)):
        if not len(ix) or ix.min()<0 or ix.max()>=len(frame) or len(np.unique(ix))!=len(ix):
            raise ValueError(f"Invalid {name} row index")
    if np.intersect1d(train,test).size:
        raise ValueError("ID leakage")
    if split["grouped"] and set(frame.Crystalnet.iloc[train]) & set(frame.Crystalnet.iloc[test]):
        raise ValueError("Group leakage")
    if outer and not set(np.r_[train,test]).issubset(outer["train"]):
        raise ValueError("Inner partition escapes outer train")
    return train,test

def preprocess(df, spec, train, test, model):
    import numpy as np
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    import pandas as pd
    num, cat = spec["num"],spec["cat"]
    parts = [[],[]]
    learned = {}
    if num:
        block = df[num].to_numpy(dtype=np.float64)
        if np.isinf(block).any():
            raise ValueError("Infinite feature")
        imputer = SimpleImputer(strategy="median",keep_empty_features=True)
        parts[0].append(imputer.fit_transform(block[train]))
        parts[1].append(imputer.transform(block[test]))
        learned["medians"] = imputer.statistics_.tolist()
        if model=="ridge":
            scaler=StandardScaler()
            parts[0][0]=scaler.fit_transform(parts[0][0])
            parts[1][0]=scaler.transform(parts[1][0])
            learned["scale"] = scaler.scale_.tolist()
            learned["mean"] = scaler.mean_.tolist()
    names=list(num)
    if cat:
        raw=df[cat].astype("string").fillna("__P5_MISSING_CATEGORY__")
        if (df[cat]=="__P5_MISSING_CATEGORY__").any().any():
            raise ValueError("Category sentinel collides with real label")
        enc=OneHotEncoder(handle_unknown="ignore",sparse_output=False,dtype=np.float32)
        parts[0].append(enc.fit_transform(raw.iloc[train]))
        parts[1].append(enc.transform(raw.iloc[test]))
        learned["categories"]=[v.tolist() for v in enc.categories_]
        names.extend(enc.get_feature_names_out(cat).tolist())
    dtype=np.float64 if model=="ridge" else np.float32
    return (*(np.ascontiguousarray(v[0] if len(v)==1 else np.concatenate(v,axis=1),dtype=dtype)
              for v in parts), {"features":names,"learned":learned,"scope":identity(df.filename.iloc[train].tolist())})

def score(y,p,ids):
    import numpy as np
    e=p-y
    ss=np.sum((y-y.mean())**2)
    sse=np.sum(e**2)
    metrics=dict(r2=float(1-sse/ss if ss else int(sse==0)), mae=float(np.abs(e).mean()),rmse=float(np.sqrt((e**2).mean())))
    for k in (100,500,1000):
        n = min(k,len(y))
        a=np.lexsort((ids,-y))[:n]
        b=np.lexsort((ids,-p))[:n]
        metrics[f"recall_{k}"]=len(set(a)&set(b))/n
    return metrics

def construct(c):
    p=dict(c["params"])
    model=c["model"]
    t=c["threads"]
    s=c["estimator_seed"]
    if model=="rf" and c["backend"]=="sklearnex-cpu":
        baseline={"criterion":"squared_error","bootstrap":True,"oob_score":False,"warm_start":False,
                  "ccp_alpha":0.0,"monotonic_cst":None}
        if set(p)-({"n_estimators","max_depth","min_samples_leaf","min_samples_split","max_features",
                    "max_samples","min_impurity_decrease","max_leaf_nodes"}|baseline.keys()):
            raise ValueError("RF parameter outside production contract")
        if any(p.get(k,v)!=v for k,v in baseline.items()):
            raise ValueError("Unapproved RF backend setting")
        from sklearnex import patch_sklearn, set_config
        patch_sklearn("sklearn.ensemble.RandomForestRegressor",verbose=False)
        set_config(target_offload="auto",allow_fallback_to_host=False,allow_sklearn_after_onedal=False)
        from sklearn.ensemble import RandomForestRegressor
        if not RandomForestRegressor.__module__.startswith("sklearnex."):
            raise BackendError("RF patch did not activate")
        return RandomForestRegressor(**{**baseline,**p},n_jobs=t,random_state=s)
    if model=="lgbm" and c["backend"]=="lightgbm-cpu":
        from lightgbm import LGBMRegressor
        if set(p) & {"n_jobs","num_threads","num_thread","nthread","nthreads","seed","random_state",
                     "device_type","device","deterministic","force_col_wise","force_row_wise"}:
            raise ValueError("LightGBM execution override in scientific parameters")
        return LGBMRegressor(**p,n_jobs=t,random_state=s,deterministic=True,force_col_wise=True,verbosity=-1,device_type="cpu")
    if model=="ridge" and c["backend"]=="scikit-learn":
        from sklearn.linear_model import Ridge
        return Ridge(**p,solver="lsqr")
    raise ValueError("Incompatible model/backend pair")

def evaluate(c, mode="final", on_fit=None):
    import numpy as np
    import pandas as pd
    import psutil
    from threadpoolctl import threadpool_limits, threadpool_info
    from data import CACHE, COLUMNS, META, ENVIRONMENT, PRECISION, project, Sample
    from partitions import split_path
    m=read(META)
    e=read(ENVIRONMENT)
    if (c["input"]!=m or c["environment"]!=e["identity"] or c["implementation"]!=build_identity()
        or c["precision"]!=PRECISION or c["preprocessing"]!="median-onehot-ridge-scale-v1"):
        raise IntegrityError("Job identity is incompatible with local inputs")
    if sys.executable!=e["executable"] or sys.version!=e["python"] or platform.platform()!=e["os"]:
        raise IntegrityError("Python executable, runtime or OS differs from the execution profile")
    if any(md.version(k)!=v for k,v in e["packages"].items()):
        raise IntegrityError("Package version mismatch")
    if np.__version__!=e["packages"]["numpy"]:
        raise IntegrityError("Imported NumPy differs from the pinned runtime")
    outer=read(split_path(c["outer_name"]))
    if identity(outer)!=c["outer"] or outer["source_order"]!=m["ordered_ids_sha256"]:
        raise IntegrityError("Outer split identity mismatch")
    split=outer
    if mode=="inner":
        split=read(split_path(c["inner_name"]))
        if identity(split)!=c["inner"] or split["outer"]!=c["outer"] or split["source_order"]!=m["ordered_ids_sha256"]:
            raise IntegrityError("Inner split identity mismatch")
    manifest=read(COLUMNS)
    names=project(manifest,c["family"],c["target"])
    before=psutil.Process().cpu_times()
    start=time.perf_counter()
    disk=psutil.disk_io_counters()
    with Sample() as sample:
        # Project only the selected family and target from the shared immutable store.
        frame=pd.read_parquet(CACHE,columns=names,use_threads=False)
        train,test=split_check(split,frame,outer if mode=="inner" else None)
        ids=frame.filename.iloc[test].to_numpy(str)
        y=frame[c["target"]].to_numpy(np.float64)
        if not np.isfinite(y[train]).all() or not np.isfinite(y[test]).all():
            raise ValueError("Invalid target vector")
        load=time.perf_counter()
        try:
            estimator=construct(c)
        except (ImportError,OSError) as exc:
            raise BackendError("Estimator could not be loaded") from exc
        trace=[]
        pools_inside=[]
        class Capture(logging.Handler):
            def emit(self, record):
                trace.append(record.getMessage())
        log=logging.getLogger("sklearnex")
        handler=Capture()
        log.addHandler(handler)
        log.setLevel(logging.DEBUG)
        try:
            with threadpool_limits(1,user_api="blas"), threadpool_limits(c["threads"],user_api="openmp"):
                pools_inside=threadpool_info()
                x1,x2,prep=preprocess(frame,manifest["descriptor_families"][c["family"]],train,test,c["model"])
                prepared=time.perf_counter()
                if c["model"]=="rf":
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore",FutureWarning)
                        status=estimator._onedal_cpu_supported("fit",x1,y[train],None)
                    if not status.get_status():
                        trace.extend(str(reason) for reason in getattr(status,"messages",[]))
                        raise BackendError(f"oneDAL rejected RF configuration: {trace}")
                if on_fit:
                    on_fit()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    estimator.fit(x1,y[train])
                    trained=time.perf_counter()
                    p=np.asarray(estimator.predict(x2),dtype=np.float64)
                    predicted=time.perf_counter()
                trace.extend("warning: "+str(w.message) for w in caught)
        finally:
            log.removeHandler(handler)
        native = getattr(estimator,"_onedal_estimator",None)
        if c["model"]=="rf":
            if native is None or any("fallback" in line.lower() and "sklearn" in line.lower() for line in trace):
                raise BackendError(f"RF fallback detected: {trace}")
            for op in ("fit","predict"):
                if not any(f"RandomForestRegressor.{op}" in line and "accelerated" in line.lower() for line in trace):
                    raise BackendError(f"RF {op} acceleration unverified: {trace}")
        if p.shape!=(len(test),) or not np.isfinite(p).all():
            raise IntegrityError("Invalid predictions")
        predictions=pd.DataFrame(dict(structure_id=ids,topology=frame.Crystalnet.iloc[test].to_numpy(str),
                                      y_true=y[test],prediction=p))
        result=dict(**score(y[test],p,ids),train_rows=len(train),test_rows=len(test),load_s=load-start,
                    preprocess_s=prepared-load,fit_s=trained-prepared,predict_s=predicted-trained,
                    preprocessing=prep, estimator_class=type(estimator).__module__+"."+type(estimator).__name__,
                    effective_params=estimator.get_params(), pools=pools_inside,
                    native_class=type(native).__module__+"."+type(native).__name__ if native else None)
    after=psutil.Process().cpu_times()
    end=psutil.disk_io_counters()
    result.update(wall_s=time.perf_counter()-start,cpu_s=after.user+after.system-before.user-before.system,
                  peak_rss=sample.peak,min_available=sample.available,disk_read_bytes=end.read_bytes-disk.read_bytes,
                  disk_write_bytes=end.write_bytes-disk.write_bytes,environment=c["environment"])
    if mode=="inner":
        from oof import fold_statistics
        result["oof_sufficient"]=fold_statistics(y[test],p)
    return predictions,result,trace

def run(c, area, retry_failed=False):
    from admission import admitted_evaluate, selected
    from data import verify_inputs
    from parameters import validate_candidate
    from partitions import split_path
    selected(c)
    verify_inputs(c)
    validate_candidate(c,len(read(split_path(c["outer_name"]))["train"]))
    key=identity(c)
    ledger=Ledger(area/"ledger.sqlite")
    job=area/"fits"/key
    with lock(area/"locks"/(key+".lock")):
        state=recovery_state(ledger,job,key,c["label"])
        if state=="completed" or (state=="failed" and not retry_failed):
            return state
        if state is None:
            ledger.update(key,c["label"],"pending")
        try:
            prediction,metrics,trace=admitted_evaluate(c,evaluate,on_fit=lambda:ledger.update(key,c["label"],"running"))
            start=time.perf_counter()
            atomic(job/"predictions.parquet",lambda p:prediction.to_parquet(p,index=False,compression="zstd"))
            save(job/"config.json",c)
            atomic(job/"dispatch.log",lambda p:p.write_text("\n".join(trace)+"\n",encoding="utf-8"))
            metrics["serialize_s"]=time.perf_counter()-start
            save(job/"metrics.json",metrics)
            record={f:checksum(job/f) for f in FILES}
            save(job/"commit.json",dict(id=key,hashes=record))
            ledger.update(key,c["label"],"completed")
            return "completed"
        except Exception:
            ledger.update(key,c["label"],"failed",traceback.format_exc())
            raise

if __name__=="__main__":
    from admission import set_thread_environment
    from configuration import local
    set_thread_environment()
    cli=argparse.ArgumentParser()
    cli.add_argument("config")
    cli.add_argument("--campaign",required=True)
    cli.add_argument("--retry-failed",action="store_true")
    args=cli.parse_args()
    c=read(local(args.config))
    from campaign import campaign_area
    outcome=run(c,campaign_area(args.campaign)/"production",args.retry_failed)
    print(c["label"],outcome,flush=True)
    if outcome!="completed":
        raise SystemExit(1)
