"""Certify a distinct receiving runtime against archived reference predictions."""
import os
import subprocess
import sys
import argparse
from core import BASE,checksum,identity,read,save

def verify_certificate():
    from data import ENVIRONMENT,PROFILE
    p=BASE/"runtime/receiving_certificate.json"
    cert=read(p)
    actual=read(ENVIRONMENT)
    if (cert["environment_identity"]!=actual["identity"] or cert["profile_sha256"]!=checksum(PROFILE)
        or cert["reference_sha256"]!=checksum(BASE/"reference/certification/result.json")):
        raise ValueError("Receiving certificate is stale or does not bind this environment")
    if len(cert["checks"])!=3 or not all(c["passed"] for c in cert["checks"]):
        raise ValueError("Receiving prediction certification failed")
    return cert

def compare():
    import numpy as np
    import pandas as pd
    from scipy.stats import spearmanr
    from data import ENVIRONMENT,PROFILE
    ref_path=BASE/"reference/certification/result.json"
    local_result=read(BASE/"certification/result.json")
    ref=read(ref_path)
    if local_result["fits"]!=9 or not local_result["checkpoint"]["unchanged_after_resume"]:
        raise ValueError("Receiving certification did not complete the exact smoke protocol")
    if set(ref["predictions"])!=set(local_result["predictions"]):
        raise ValueError("Smoke prediction roster differs")
    rows=[]
    for label,record in ref["predictions"].items():
        actual=local_result["predictions"][label]
        ref_file=BASE/"reference"/record["path"]
        actual_file=BASE/actual["path"]
        if checksum(ref_file)!=record["sha256"] or checksum(actual_file)!=actual["sha256"]:
            raise ValueError("Certification prediction checksum differs")
        a,b=(pd.read_parquet(p) for p in (ref_file,actual_file))
        if not (a.structure_id.equals(b.structure_id) and a.topology.equals(b.topology) and a.y_true.equals(b.y_true)):
            raise ValueError("Certification ID or truth alignment differs")
        pred,got=a.prediction.to_numpy(),b.prediction.to_numpy()
        d=np.abs(pred-got)
        tolerance=1e-5*max(1.,np.max(np.abs(a.y_true.to_numpy())))
        rho=1.0 if np.array_equal(pred,got) else float(spearmanr(pred,got).statistic) if np.ptp(pred)>0 and np.ptp(got)>0 else None
        ids=a.structure_id.to_numpy(str)
        k= min(100,len(ids))
        agree=len(set(np.lexsort((ids,-pred))[:k])&set(np.lexsort((ids,-got))[:k]))/k
        constant=np.ptp(pred)==0 and np.ptp(got)==0
        passed=bool(d.max()<=tolerance and (constant or (rho is not None and rho>=.9999)) and agree>=.99)
        rows.append(dict(label=label,passed=passed,max_abs=float(d.max()),tolerance=float(tolerance),
                         spearman=rho,candidate_agreement_100=agree,exact=np.array_equal(pred,got)))
    local_env=read(BASE/"runtime/certification/environment.json")
    prod_env=read(ENVIRONMENT)
    smoke_profile=read(BASE/"runtime/certification/profile.json")
    prod_profile=read(PROFILE)
    if any(smoke_profile[k]!=prod_profile[k] for k in ("threads","rf_family_threads","workers","hardware")):
        raise ValueError("Receiving smoke did not use the bound production thread settings")
    if local_env!=prod_env:
        raise ValueError("Receiving smoke and production environments differ")
    cert=dict(environment_identity=prod_env["identity"],profile_sha256=checksum(PROFILE),
              reference_sha256=checksum(ref_path),checks=rows)
    save(BASE/"runtime/receiving_certificate.json",cert)
    return verify_certificate()

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--certify",action="store_true",required=True)
    args=cli.parse_args()
    if not (BASE/"runtime/production/profile.json").exists():
        raise SystemExit("Bind the receiving runtime and profile before certification")
    subprocess.run([sys.executable,"-B",str(BASE/"src/certify.py")],cwd=BASE,check=True,
                   env={**os.environ,"PAPER5_CERT_USE_RECEIVER_PROFILE":"1"})
    import json
    print(json.dumps(compare()))

