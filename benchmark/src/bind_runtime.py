"""Bind a received package to a local software and thread profile."""
import argparse
import importlib.metadata as md
import os
import platform
import sys
from core import BASE,checksum,identity,read,save
from data import CONTEXT,ENVIRONMENT,PROFILE

PINNED={"scipy":"1.17.1","pandas":"2.3.2","scikit-learn":"1.9.0","scikit-learn-intelex":"2026.1.0",
        "daal":"2026.1.0","lightgbm":"4.6.0","optuna":"4.5.0","pyarrow":"21.0.0","threadpoolctl":"3.6.0",
        "psutil":"7.0.0","sqlalchemy":"2.0.43"}

def bind(threads=None,start_bytes=None,reserve_bytes=None):
    import numpy as np
    from hardware import detected,allocation
    certified=read(BASE/"reference/runtime/certification/environment.json")
    if (sys.platform!="win32" or platform.machine().lower() not in ("amd64","x86_64")
        or sys.version!=certified["python"] or sys.prefix==sys.base_prefix):
        raise RuntimeError("Use an isolated Windows x86-64 environment with the certified CPython 3.13.13 build")
    found=[d for d in md.distributions() if d.metadata["Name"].lower()=="numpy"]
    if len(found)!=1 or found[0].version!="1.26.4" or np.__version__!="1.26.4":
        raise RuntimeError("Exactly one certified NumPy 1.26.4 distribution must be installed")
    from pathlib import Path
    if Path(np.__file__).resolve()!=Path(found[0].locate_file("numpy/__init__.py")).resolve():
        raise RuntimeError("NumPy import path and certified installed distribution differ")
    wheel=read(BASE/"runtime/numpy_wheel_provenance.json")
    for record in wheel["native"]:
        if checksum(found[0].locate_file(record["path"]))!=record["sha256"]:
            raise RuntimeError(f'Native NumPy file differs from certification: {record["path"]}')
    numbers={k:md.version(k) for k in PINNED}
    if numbers!=PINNED or np.__version__!=md.version("numpy") or np.__version__!="1.26.4":
        raise RuntimeError("Package identity does not satisfy the portability envelope")
    env=dict(executable=sys.executable,python=sys.version,os=platform.platform(),packages={**numbers,"numpy":np.__version__})
    env["identity"]=identity(env)
    profile=read(BASE/"runtime/profile_template.json")
    keys=("threads","rf_family_threads","workers","minimum_start_available_bytes","reserve_runtime_bytes","sklearnex","lightgbm")
    hw=detected()
    profile={k:profile[k] for k in keys}
    profile["hardware"]=hw
    if CONTEXT=="certification":
        profile.update(threads=dict(rf=1,lgbm=1,ridge=1),rf_family_threads={},minimum_start_available_bytes=1024**3,
                       reserve_runtime_bytes=512*1024**2)
        if os.environ.get("PAPER5_CERT_USE_RECEIVER_PROFILE")=="1":
            receiving=read(BASE/"runtime/production/profile.json")
            if receiving["environment"]!=env["identity"]:
                raise RuntimeError("Receiving runtime environment differs from the production binding")
            profile.update(threads=receiving["threads"],rf_family_threads=receiving["rf_family_threads"],hardware=receiving["hardware"])
    else:
        profile["threads"]=allocation(profile,hw,threads)
        profile["rf_family_threads"]={k:min(v,profile["threads"]["rf"]) for k,v in profile["rf_family_threads"].items()}
        if start_bytes is not None:
            if start_bytes<profile["minimum_start_available_bytes"]:
                raise ValueError("Production start threshold cannot be below the local engineering floor")
            profile["minimum_start_available_bytes"]=start_bytes
        if reserve_bytes is not None:
            if not profile["reserve_runtime_bytes"]<=reserve_bytes<=profile["minimum_start_available_bytes"]:
                raise ValueError("Invalid production reserve")
            profile["reserve_runtime_bytes"]=reserve_bytes
    profile["environment"]=env["identity"]
    for path,obj in ((ENVIRONMENT,env),(PROFILE,profile)):
        if path.exists() and read(path)!=obj:
            raise RuntimeError(f"Refusing to overwrite an existing runtime binding: {path.name}")
        save(path,obj)
    return env,profile

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--threads",type=int,nargs=2,metavar=("RF","LGBM"))
    cli.add_argument("--start-gib",type=float)
    cli.add_argument("--reserve-gib",type=float)
    a=cli.parse_args()
    print(bind(a.threads,int(a.start_gib*1024**3) if a.start_gib else None,
               int(a.reserve_gib*1024**3) if a.reserve_gib else None)[0]["identity"])

