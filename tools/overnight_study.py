"""Run registered M6.2 rolling-origin trials with four fit slots and a frozen source snapshot."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "local_outputs/overnight_m62"
RECORD = ROOT / "verification/issue38_overnight"
PREPARED = Path(os.environ.get("ADTG_PREPARED_ROOT", Path.home()/"Desktop/CERT r5.2/prepared_m4_41_v2")).expanduser().resolve()
ARMS = {
    "partner_allocation": {"history":{"partner_allocation":True}},
    "plain_hops": {"history":{"two_hop":True}},
    "pooled_paths": {"history":{"path_max":True}},
    "spaced": {"history":{"spaced_history":True}},
    "spaced_t": {"history":{"spaced_history":True,"rhythm_history":True}},
    "query": {"history":{"query_pool":True}},
    "peer": {"history":{"peer_context":True}},
    "peer_exercise": {"history":{"peer_context":True},"sampling":{"context_probability":.5}},
    "peer_exercise_timing": {"history":{"peer_context":True,"rhythm_history":True},"sampling":{"context_probability":.5}},
    "exercise_only": {"sampling":{"context_probability":.5}},
    "conditional": {"history":{"query_pool":True,"peer_context":True},"sampling":{"context_probability":.5}},
    "path_query": {"history":{"path_max":True,"path_attention":True,"query_pool":True}},
    "base": {}, "older_t": {"history":{"rhythm_history":True}},
    "long": {"history":{"latest":32}}, "hops_t":{"history":{"two_hop":True,"rhythm_history":True}},
}


def run_batch(stage, tasks):
    source = OUT/"sources"/stage
    if not source.exists():
        shutil.copytree(ROOT/"src",source/"src",ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    if not (source/"requirements-reference.txt").exists():
        shutil.copy2(ROOT/"requirements-reference.txt",source)
    def run(task):
        origin,size,arm,seed = task
        name = f"f{origin}_{size}_{arm}_s{seed}"
        dest = OUT/"runs"/name
        planfile = RECORD/"plans"/(name+".json")
        planfile.parent.mkdir(parents=True,exist_ok=True)
        plan = json.loads((ROOT/"verification/issue38_preservation/july_history32_timing_plan.json").read_text())
        plan["split"] = f"overnight_{origin}_{size}k"
        plan["limits"]["seconds"] = 7200
        plan["study_seconds"] = plan["trial_seconds"] = 28800
        c=plan["candidates"][0]
        c.update(name=arm,seeds=[seed],settings={"history":{"latest":16},"training":{"epochs":10}})
        for group,fields in deepcopy(ARMS[arm]).items():
            c["settings"].setdefault(group,{}).update(fields)
        if size in (350,500):
            c["checkpoints"] = sorted({4 if size==500 else 6, 5, 10})
            plan["max_attempts"] = 6
        if planfile.exists():
            assert json.loads(planfile.read_text())==plan
        else:
            planfile.write_text(json.dumps(plan,indent=2)+"\n")
        summary=dest/"summary.json"
        if summary.exists() and json.loads(summary.read_text())["complete"]:
            return
        print(time.strftime("%H:%M:%S"),"start",name,flush=True)
        subprocess.run([sys.executable,"-B","-m","src.eval.study","--plan",str(planfile),
                        "--prepared-root",str(PREPARED),"--output-root",str(dest)],cwd=source,check=True)
        assert json.loads(summary.read_text())["complete"], name
        print(time.strftime("%H:%M:%S"),"complete",name,flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run,tasks))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage")
    p.add_argument("--arms",nargs="+",required=True,choices=ARMS)
    p.add_argument("--origins",type=int,nargs="+",default=[1,2,3])
    p.add_argument("--size",type=int,choices=[200,350,500],default=200)
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    run_batch(args.stage,[(i,args.size,a,args.seed) for a in args.arms for i in args.origins])
