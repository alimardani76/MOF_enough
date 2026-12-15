"""Validate independent logical and physical identities for the shared pcu runs."""
from core import identity,read
from errors import IntegrityError

def membership(split):
    return {k:split[k] for k in ("train","test","grouped","source_order")}

def match_jobs(logical,representative,proof_cache=None):
    from partitions import split_path
    meta_keys={"outer_name","outer","label","scientific_cell"}
    if ({k:v for k,v in logical.items() if k not in meta_keys}
        !={k:v for k,v in representative.items() if k not in meta_keys}):
        raise IntegrityError("Shared fit has different model, preprocessing, data or execution settings")
    if (logical.get("experiment")!="A" or representative.get("experiment")!="A"
        or logical["outer_name"]!="alternative_group_fold_2"
        or representative["outer_name"]!="balanced_group_fold_0" or logical.get("study") or representative.get("study")):
        raise IntegrityError("Shared fit is outside the authorized fixed pcu reuse")
    key=(logical["outer_name"],logical["outer"],representative["outer_name"],representative["outer"])
    if proof_cache is None or key not in proof_cache:
        a,b=(read(split_path(j["outer_name"])) for j in (logical,representative))
        if identity(a)!=logical["outer"] or identity(b)!=representative["outer"] or membership(a)!=membership(b):
            raise IntegrityError("Shared fit ordered input or evaluation memberships differ")
        if proof_cache is not None:
            proof_cache.add(key)
