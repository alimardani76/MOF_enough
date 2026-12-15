"""Bind a reviewed job to immutable inputs and local partition manifests."""
import argparse
from pathlib import Path
from core import BASE, checksum, identity, read, save
from data import ENVIRONMENT, META, PRECISION, PROFILE

def local(path):
    resolved=Path(path).resolve()
    if BASE.resolve() not in resolved.parents:
        raise ValueError(f"Path outside the patch directory: {resolved}")
    return resolved

def make_job(spec):
    from admission import selected
    from engine import build_identity
    from partitions import split_path
    outer=read(split_path(spec["outer_name"]))
    if outer.get("role")!="outer":
        raise ValueError("Use a registered outer partition")
    job={**spec,"input":read(META),"environment":read(ENVIRONMENT)["identity"],
         "profile_sha256":checksum(PROFILE),"outer":identity(outer),"inner":None,"inner_name":None,
         "optimizer_seed":None,"precision":PRECISION,"preprocessing":"median-onehot-ridge-scale-v1",
         "implementation":build_identity(),"execution_workers":1}
    selected(job)
    return job

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("spec")
    cli.add_argument("output")
    args=cli.parse_args()
    save(local(args.output),make_job(read(local(args.spec))))

