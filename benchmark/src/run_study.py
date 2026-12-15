"""Run one explicitly configured study on the patched infrastructure."""
import argparse
from core import BASE, read, save
from admission import set_thread_environment
from configuration import local
from campaign import campaign_area

if __name__=="__main__":
    set_thread_environment()
    from studies import model_objective,run_study,refit_config
    cli=argparse.ArgumentParser()
    cli.add_argument("configuration")
    cli.add_argument("--campaign",required=True)
    cli.add_argument("--trials",type=int,required=True)
    cli.add_argument("--refit-prefix",type=int,action="append",default=[])
    args=cli.parse_args()
    conf=read(local(args.configuration))
    objective,verify=model_objective(conf)
    area=campaign_area(args.campaign)/"studies"
    study_id,study=run_study(conf,args.trials,objective,area=area,verify_result=verify)
    for k in args.refit_prefix:
        save(area/study_id/f"refit_prefix_{k}.json",refit_config(conf,study,k))
    print(study_id,len(study.trials),flush=True)

