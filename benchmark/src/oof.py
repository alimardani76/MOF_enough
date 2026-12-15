"""Numerically stable sufficient statistics for pooled inner validation R²."""
import math
from errors import IntegrityError

def fold_statistics(y,pred):
    import numpy as np
    y=np.asarray(y,dtype=np.float64)
    e=np.asarray(pred,dtype=np.float64)-y
    mean=float(np.mean(y))
    return dict(n=len(y),mean=mean,m2=float(np.sum((y-mean)**2)),sse=float(np.sum(e*e)))

def validate_statistics(stat,n):
    if (set(stat)!={"n","mean","m2","sse"} or type(stat["n"]) is not int or stat["n"]!=n or n<1
        or not all(type(stat[k]) in (int,float) and math.isfinite(stat[k]) for k in ("mean","m2","sse"))
        or stat["m2"]<0 or stat["sse"]<0):
        raise IntegrityError("Invalid inner-fold sufficient statistics")

def pooled_r2(stats):
    n=0
    mean=m2=sse=0.
    for s in stats:
        validate_statistics(s,s["n"])
        total=n+s["n"]
        delta=s["mean"]-mean
        m2+=s["m2"]+delta*delta*n*s["n"]/total
        mean+=delta*s["n"]/total
        sse+=s["sse"]
        n=total
    if not n:
        raise IntegrityError("Cannot score empty pooled validation")
    return 1-sse/m2 if m2 else float(sse==0)

