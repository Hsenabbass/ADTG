"""Execute the fixed screens, conditional comparisons, size ladder and locked confirmation."""
from copy import deepcopy
import json
from pathlib import Path
import time

from tools.overnight_study import ARMS, OUT, RECORD, run_batch
from tools.overnight_review import audit, order


def record(name, data):
    path=RECORD/(name+".json")
    if path.exists():
        assert json.loads(path.read_text()) == data, name
    else:
        path.write_text(json.dumps(data,indent=2)+"\n")


def tasks(arms,sizes=(200,),origins=(1,2,3),seeds=(42,)):
    return [(i,n,a,s) for n in sizes for s in seeds for a in arms for i in origins]


def note(text):
    print(time.strftime("%H:%M:%S"),text,flush=True)


def leading(rows,excluded):
    return next(r for r in rows if r["model"] not in excluded)


def run():
    references=["base","older_t","long","hops_t"]
    while not all((OUT/"runs"/f"f{i}_200_{a}_s42"/"summary.json").exists() for i in (1,2,3) for a in references):
        time.sleep(10)
    ref=order(audit(),models=references)
    assert len(ref)==8
    record("reference_screen",ref)
    new=["query","peer","exercise_only","peer_exercise","conditional","path_query"]
    note("T-S-C screening")
    run_batch("mechanisms",tasks(new))
    first=order(audit(),models=references+new)
    candidate=leading(first,{"base"})
    record("mechanism_screen",dict(order=first,selected=candidate))
    best=candidate["model"]
    for suffix,training in (("wide",{"edge_hidden":32,"edge_output":24,"score_hidden":64}),
                            ("slow",{"learning_rate":.0005}),
                            ("wide_slow",{"edge_hidden":32,"edge_output":24,"score_hidden":64,"learning_rate":.0005})):
        arm=deepcopy(ARMS[best])
        arm.setdefault("training",{}).update(training)
        ARMS[best+"_"+suffix]=arm
    other=deepcopy(ARMS[best])
    h=other.setdefault("history",{})
    h["rhythm_history"]=not h.get("rhythm_history", False)
    # Reuse an identical existing arm by comparing effective settings.
    if not h["rhythm_history"]:
        del h["rhythm_history"]
    other={k:v for k,v in other.items() if v}
    timing=next((a for a,v in ARMS.items() if v==other),best+"_timing")
    ARMS[timing]=other
    hyper=[best+"_wide",best+"_slow",best+"_wide_slow",timing]
    note("Hyperparameter and timing checks")
    run_batch("settings",tasks(hyper))
    ranks=order(audit(),models=references+new+hyper)
    contender=leading(ranks,{"base"})
    challenger=contender["model"]
    record("size_candidate_lock",dict(order=ranks,challenger=contender))
    note("Matched size comparison")
    run_batch("size",tasks(["base",challenger],sizes=(350,500)))
    report=audit()
    joint=[]
    for size in (200,350,500):
        for row in order(report,size=size,models=["base",challenger]):
            joint.append(dict(size=size,**row))
    # Choose from the common 5/10 passes. Equal-exposure extra checkpoints are diagnostic.
    joint=[r for r in joint if r["step"] in (5,10)]
    joint.sort(key=lambda r:(-r["mean50"],-r["mean100"],-r["mean_ap"],r["size"],r["step"]))
    choice=next(r for r in joint if r["model"]==challenger)
    size=choice["size"]
    record("replication_lock",dict(ranking=joint,candidate=choice))
    note("Seed replication")
    run_batch("replicate",tasks(["base",challenger],sizes=(size,),seeds=(43,)))
    audit()
    # Choices are locked before any forecast or label audit on the reserved origin.
    families=list(dict.fromkeys(["base","older_t","long",challenger]))
    locked=tasks(families,origins=(4,))+tasks(["base",challenger],sizes=(size,),origins=(4,),seeds=(42,43))
    locked=list(dict.fromkeys(locked))
    record("confirmation_lock",dict(candidate=choice,tasks=[list(t) for t in locked]))
    note("Reserved November confirmation")
    run_batch("confirmation",locked)
    audit(allow_confirmation=True)
    note("Initial campaign complete")


if __name__=="__main__":
    run()
