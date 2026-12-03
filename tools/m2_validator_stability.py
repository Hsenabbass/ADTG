"""Review daily priorities using stability across label-free reference block subsamples."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from file_context import DAY,sha256
from file_context_baselines import dump
from m2_validator_forest_ablation import forest_scores
from m2_validator_neighbors import coordinates
from m2_validator_periods import experiment
from m2_validator_queue import daily_rank
from m2_validator_review import calibrated
from run_m2_preprocessing import require_run_path


def sample_blocks(t,rng):
    block=t//(6*3600)
    choices=np.unique(block)
    # Keep three quarters of the nonempty blocks without duplicating observations.
    picked=rng.choice(choices,max(1,int(np.ceil(.75*len(choices)))),replace=False)
    return np.isin(block,picked)


def rerank(draws,anchor,days,tie):
    mean=draws.mean(axis=0)
    result={key:np.empty(len(days),dtype=np.int32) for key in ("mean","votes","review","union_mean","anchor")}
    disagreement=[]
    for day in np.unique(days):
        rows=np.flatnonzero(days==day)
        keys=tie[rows]
        ranks=np.stack([daily_rank(v[rows],keys) for v in draws])
        tally=(ranks<=50).sum(axis=0)
        mean_rank=daily_rank(mean[rows],keys)
        anchor_rank=daily_rank(anchor[rows],keys)
        votes=np.lexsort((mean_rank,-tally))
        # Keep unanimous top-50 rows. Reorder the disputed union using the frozen TGN.
        group=np.where(tally==len(draws),0,np.where(tally>0,1,2))
        reviewed=np.lexsort((mean_rank,np.where(group==1,anchor_rank,mean_rank),group))
        union_mean=np.lexsort((mean_rank,group))
        for name,rank in (("mean",mean_rank),("votes",np.argsort(votes)+1),
                          ("review",np.argsort(reviewed)+1),("union_mean",np.argsort(union_mean)+1),("anchor",anchor_rank)):
            result[name][rows]=-rank
        disagreement.append({"union":int((tally>0).sum()),"unanimous":int((tally==len(draws)).sum()),
                             "majority":int((tally>len(draws)/2).sum())})
    return result,disagreement


def study(block,repeats,seed,neighbor_only=False,prefixes=()):
    x,t,r,b=block["X"],block["time"],block["relation"],block["tgn"]
    cut,s=block["cut"],int(block["split"])
    rng=np.random.default_rng(seed)
    names=block["names"]
    ct=np.array([n.split(":",1)[0] in ("context","temporal") for n in names])
    xct=np.ascontiguousarray(x[:,ct])
    methods={"neighbor":[]} if neighbor_only else {"context_forest":[],"neighbor":[]}
    anchor=calibrated(b[cut:s],b[s:],r[cut:s],r[s:])
    for rep in range(repeats):
        train=np.flatnonzero(sample_blocks(t[:cut],rng))
        cal=cut+np.flatnonzero(sample_blocks(t[cut:s],rng))
        # Score both calibration and review rows with exactly the same resampled fit.
        if not neighbor_only:
            ref,query=forest_scores(x[train],x[cal],x[s:],names,"context",seed+rep)
            methods["context_forest"].append(calibrated(ref,query,r[cal],r[s:]))
        query_rows=np.r_[cal,np.arange(s,len(t))]
        raw=np.zeros(len(query_rows))
        for group in np.unique(r[query_rows]):
            f=train[r[train]==group]
            if len(f)<96:
                f=train
            m=r[query_rows]==group
            a,v=coordinates(xct[f],xct[query_rows[m]])
            model=NearestNeighbors(algorithm="brute",n_neighbors=32,n_jobs=1).fit(a)
            raw[m]=model.kneighbors(v,return_distance=True)[0].mean(axis=1)
        methods["neighbor"].append(calibrated(raw[:len(cal)],raw[len(cal):],r[cal],r[s:]))
    output={}
    diagnostics={}
    for name,rows in methods.items():
        draws=np.stack(rows)
        output[name+"-arrival-mean"]=draws.mean(axis=0)
        scores,diagnostics[name]=rerank(draws,anchor,t[s:]//DAY,block["tie"])
        for k,v in scores.items():
            output[f"{name}-{k}"]=v
        for n in prefixes:
            part=draws[:n]
            subset,diagnostics[f"{name}-{n}"]=rerank(part,anchor,t[s:]//DAY,block["tie"])
            output[f"{name}-{n}-arrival-mean"]=part.mean(axis=0)
            for key in ("review","union_mean"):
                output[f"{name}-{n}-{key}"]=subset[key]
    return output,diagnostics


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset",choices=["short","long","archive"])
    cli.add_argument("--output",required=True,type=Path)
    cli.add_argument("--repeats",type=int,default=12)
    cli.add_argument("--seed",type=int,default=42)
    cli.add_argument("--neighbor-only",action="store_true")
    cli.add_argument("--prefixes",type=int,nargs="+",default=[])
    args=cli.parse_args()
    if args.repeats<2 or any(n<2 or n>=args.repeats for n in args.prefixes):
        cli.error("stability needs at least two draws")
    require_run_path(args.output)
    args.output.mkdir(parents=True,exist_ok=False)
    dump(args.output/"contract.json",{"seed":args.seed,"draws":args.repeats,"block_hours":6,
         "sampling_fraction":.75,"review_budget":50,"prefixes":args.prefixes,"neighbor_only":args.neighbor_only,
         "code_sha256":sha256(Path(__file__))})
    with threadpool_limits(1):
        experiment(args.dataset,args.output,partial(study,repeats=args.repeats,seed=args.seed,
                                                   neighbor_only=args.neighbor_only,prefixes=args.prefixes))
