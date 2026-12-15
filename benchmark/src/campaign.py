"""Validate a completed campaign against a frozen, externally pinned manifest."""
import argparse
import re
from core import BASE,checksum,identity,read,save
from coverage import require
from errors import IntegrityError
from configuration import local
from campaign_checks import derived_refit,read_db,validate_final,validate_study

def campaign_area(name):
    if not isinstance(name,str) or not re.fullmatch(r"[a-zA-Z0-9_-]+",name):
        raise IntegrityError("Invalid campaign name")
    from data import CONTEXT
    area=BASE if CONTEXT=="production" else BASE/"certification"
    return area/"campaigns"/name

def validate_manifest(path,expected_sha256,*,frame=None,area=None,study_validator=None,final_validator=None):
    """Dependency injection is for mock tests. The CLI uses the actual validators."""
    require(path.is_file() and checksum(path)==expected_sha256,"Expected-job manifest SHA-256 mismatch")
    manifest=read(path)
    require(manifest.get("schema") in ("p5-production-campaign/1.1","p5-production-campaign/1.2"),"Unknown expected-job schema")
    require(bool(manifest["studies"] or manifest["finals"] or manifest["refits"]),"Expected-job manifest is empty")
    area=campaign_area(manifest["campaign"]) if area is None else area
    if frame is None:
        from data import verify_inputs
        from partitions import aligned_frame
        jobs=[s["config"]["job_template"] for s in manifest["studies"]]+manifest["finals"]
        require(bool(jobs),"Missing inputs for expected campaign")
        reference=verify_inputs(jobs[0])
        require(all(j["input"]==reference for j in jobs),"Campaign mixes input identities")
        frame=aligned_frame()
    study_validator=validate_study if study_validator is None else study_validator
    final_validator=validate_final if final_validator is None else final_validator
    specs={}
    for s in manifest["studies"]:
        require(s["id"]==identity(s["config"]) and s["id"] not in specs,"Duplicate or invalid expected study")
        specs[s["id"]]=s
    study_root=area/"studies"
    found={p.name for p in study_root.iterdir() if p.is_dir()} if study_root.exists() else set()
    require(found==set(specs),f"Study roster differs: missing={sorted(set(specs)-found)}, unexpected={sorted(found-set(specs))}")
    histories={key:study_validator(spec,study_root/key,frame) for key,spec in specs.items()}
    final=list(manifest["finals"])
    for refit in manifest["refits"]:
        sid=refit["study"]
        require(sid in specs,"Refit has no expected parent study")
        final.append(derived_refit(specs[sid]["config"],histories[sid],refit["budget"]))
    for job in manifest["finals"]:
        if job.get("study") is not None:
            sid=job["study"]
            require(sid in specs and job==derived_refit(specs[sid]["config"],histories[sid],job["budget"]),
                    "Explicit refit differs from its expected trial winner or outer partition")
    expected={identity(job):job for job in final}
    require(len(expected)==len(final),"Duplicate expected final jobs")
    from aliases import match_jobs
    logical_ids=set()
    proof_cache=set()
    for alias in manifest.get("final_aliases",[]):
        logical=alias["logical"]
        logical_id=identity(logical)
        representative=alias["representative_id"]
        require(logical_id not in expected and logical_id not in logical_ids and representative in expected,
                "Invalid or duplicate shared fit identity")
        match_jobs(logical,expected[representative],proof_cache)
        logical_ids.add(logical_id)
    prod=area/"production"
    fits=prod/"fits"
    actual={p.name for p in fits.iterdir() if p.is_dir()} if fits.is_dir() else set()
    require(actual==set(expected),f"Final artifact roster differs: missing={sorted(set(expected)-actual)}, unexpected={sorted(actual-set(expected))}")
    statuses={}
    ledger=prod/"ledger.sqlite"
    if expected or ledger.exists():
        with read_db(ledger) as db:
            statuses=dict(db.execute("SELECT id,state FROM jobs"))
    require(set(statuses)==set(expected) and all(s=="completed" for s in statuses.values()),
            "Final job ledger has missing, extra or noncompleted records")
    for key,job in expected.items():
        final_validator(job,fits/key,frame)
    return dict(campaign=manifest["campaign"],expected_manifest_sha256=expected_sha256,
                validated_studies=sorted(histories),validated_final_jobs=sorted(expected),validated_final_aliases=len(logical_ids),
                validated_trials=sum(map(len,histories.values())))

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("manifest")
    cli.add_argument("--expected-sha256",required=True)
    cli.add_argument("--output",required=True)
    args=cli.parse_args()
    save(local(args.output),validate_manifest(local(args.manifest),args.expected_sha256))

