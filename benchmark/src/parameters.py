"""Recognize only explicit candidate-domain violations as optimization failures."""
from math import isfinite
from errors import InvalidScientificConfiguration,IntegrityError

def number(value):
    return type(value) in (float,int) and isfinite(value)

def validate_candidate(job, min_train_rows):
    params=job["params"]
    model=job["model"]
    def domain(key,test):
        if key in params and not test(params[key]):
            raise InvalidScientificConfiguration(f"Invalid candidate value for {model}.{key}: {params[key]!r}")
    def integer(lo,hi=None):
        return lambda x:type(x) is int and x>=lo and (hi is None or x<=hi)
    def fraction(x):
        return number(x) and 0<x<=1
    if model=="rf":
        domain("n_estimators",integer(1))
        domain("max_depth",lambda x:x is None or integer(1)(x))
        domain("min_samples_leaf",lambda x:integer(1)(x) or type(x) is float and fraction(x))
        domain("min_samples_split",lambda x:integer(2)(x) or type(x) is float and fraction(x))
        domain("max_features",lambda x:x is None or x in ("sqrt","log2") or integer(1)(x) or type(x) is float and fraction(x))
        domain("max_leaf_nodes",lambda x:x is None or integer(2)(x))
        domain("min_impurity_decrease",lambda x:number(x) and x>=0)
        domain("max_samples",lambda x:x is None or integer(1,min_train_rows)(x) or type(x) is float and fraction(x))
    elif model=="lgbm":
        domain("n_estimators",integer(1))
        domain("num_leaves",integer(2))
        domain("learning_rate",lambda x:number(x) and x>0)
        for key in ("subsample","colsample_bytree","feature_fraction","bagging_fraction"):
            domain(key,fraction)
        for key in ("reg_alpha","reg_lambda","min_child_weight"):
            domain(key,lambda x:number(x) and x>=0)
        domain("min_child_samples",integer(0))
    elif model=="ridge":
        domain("alpha",lambda x:number(x) and x>=0)
    else:
        raise IntegrityError(f"Unknown estimator {model!r}")

