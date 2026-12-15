"""Check frozen search choices and backend support before reserving any trial."""
import warnings
from errors import BackendError,IntegrityError,InvalidScientificConfiguration
from parameters import validate_candidate

ALLOWED={
    "rf":{"n_estimators","max_depth","min_samples_leaf","max_features"},
    "lgbm":{"n_estimators","learning_rate","num_leaves","max_depth","min_child_samples","colsample_bytree","reg_lambda"},
    "ridge":{"alpha"}
}

def validate_space(job,space,min_rows,*,native=True):
    model=job["model"]
    if not space or set(space)-ALLOWED[model]:
        raise IntegrityError(f"Unexpected optimizer dimensions for {model}")
    if model=="lgbm" and (job["params"].get("subsample",1.0)!=1.0 or job["params"].get("subsample_freq",0)!=0):
        raise IntegrityError("LightGBM row subsampling must remain disabled")
    baseline={}
    variants=[]
    for name in sorted(space):
        dim=space[name]
        choices=dim.get("settings",{}).get("choices",[])
        if dim.get("type")!="categorical" or set(dim.get("settings",{}))!={"choices"} or not choices or len(set(choices))!=len(choices):
            raise IntegrityError(f"Invalid categorical dimension {name}")
        baseline[name]=choices[0]
        variants.extend((name,value) for value in choices)
    if native:
        import numpy as np
        from engine import construct
        n=min(min_rows,128)
        x=np.arange(n*16,dtype=np.float32).reshape(n,16)
        y=np.arange(n,dtype=np.float64)
    for name,value in variants:
        c={**job,"params":{**job["params"],**baseline,name:value}}
        validate_candidate(c,min_rows)
        p=c["params"]
        if model=="rf" and (p.get("n_estimators",100)>6024 or p.get("max_samples") is not None):
            raise InvalidScientificConfiguration("Search space exceeds the verified native RF contract")
        if model=="lgbm" and (p.get("max_depth",-1)<1 or p.get("max_depth",1)>64):
            raise InvalidScientificConfiguration("LightGBM search requires a positive supported tree depth")
        if native:
            estimator=construct(c)
            effective=estimator.get_params()
            if any(k not in effective or effective[k]!=v for k,v in p.items()):
                raise BackendError("A sampled parameter is not retained by the estimator")
            if model=="rf":
                estimator._validate_params()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore",FutureWarning)
                    status=estimator._onedal_cpu_supported("fit",x,y,None)
                if not status.get_status():
                    raise BackendError(f"Native RF no-fit preflight failed: {status.messages}")

