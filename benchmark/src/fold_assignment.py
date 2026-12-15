"""Deterministic longest-first allocation of complete topology groups."""
from collections import Counter
from core import identity

def balanced_groups(groups,n_folds,seed):
    sizes=Counter(groups)
    if n_folds<2 or len(sizes)<n_folds:
        raise ValueError("Insufficient independent groups for grouped validation")
    order=sorted(sizes,key=lambda g:(-sizes[g],identity([seed,g])))
    total=[0]*n_folds
    assignment={}
    for group in order:
        fold=min(range(n_folds),key=lambda j:(total[j],identity([seed,group,j])))
        assignment[group]=fold
        total[fold]+=sizes[group]
    return assignment

