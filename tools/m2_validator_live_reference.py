"""Compare a fixed neighborhood bank with strictly earlier rolling banks in the same evidence coordinates."""

import argparse
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics.pairwise import euclidean_distances
from threadpoolctl import threadpool_limits

from file_context import DAY,sha256
from file_context_baselines import dump
from m2_validator_neighbors import fit_coordinates,transform_coordinates
from m2_validator_periods import experiment
from m2_validator_review import calibrated
from run_m2_preprocessing import require_run_path


def mean_nearest(distance,mask,k=32):
    counts=mask.sum(axis=1)
    if (counts==0).any():
        raise ValueError("An empty earlier library needs the declared pooled fallback")
    restricted=np.where(mask,distance,np.inf)
    count=min(k,restricted.shape[1])
    found=np.partition(restricted,count-1,axis=1)[:,:count]
    return np.where(np.isfinite(found),found,0.).sum(axis=1)/np.minimum(k,counts)


def live_group(coords,target,bank,t,source,width,cut,chunk=96):
    responses={k:np.empty(len(target)) for k in ("rolling","other_source","earlier_date")}
    support={key:0 for key in ("fallback_to_current_group","no_earlier_date","small_rolling_library")}
    for i in range(0,len(target),chunk):
        sl=slice(i,min(i+chunk,len(target)))
        query=target[sl]
        qt=t[query]
        # Select a superset once per batch, then enforce each row's own half-open time range.
        lo,hi=np.searchsorted(t[bank],[qt[0]-width-DAY,qt[-1]],side="left")
        historical=bank[lo:hi]
        if not len(historical):
            historical=bank[bank<cut]
        ht=t[historical]
        dist=euclidean_distances(coords[query],coords[historical])
        current=(ht[None,:]>=qt[:,None]-width)&(ht[None,:]<qt[:,None])
        midnight=(qt//DAY*DAY)[:,None]
        previous=(ht[None,:]>=midnight-width)&(ht[None,:]<midnight)
        other=current&(source[historical][None,:]!=source[query,None])
        # The same rule applies on all relations. Rare libraries borrow the fixed earlier reference.
        fallback_rows=np.flatnonzero(current.sum(axis=1)<32)
        if len(fallback_rows):
            support["small_rolling_library"]+=len(fallback_rows)
        weak_peer=other.sum(axis=1)<32
        support["fallback_to_current_group"]+=int(weak_peer.sum())
        other[weak_peer]=current[weak_peer]
        weak_midnight=previous.sum(axis=1)<32
        support["no_earlier_date"]+=int(weak_midnight.sum())
        previous[weak_midnight]=current[weak_midnight]
        for key,eligible in (("rolling",current),("other_source",other),("earlier_date",previous)):
            supported=eligible.any(axis=1)
            values=np.empty(len(query))
            if supported.any():
                values[supported]=mean_nearest(dist[supported],eligible[supported])
            if not supported.all():
                fit=bank[bank<cut]
                safer=euclidean_distances(coords[query[~supported]],coords[fit])
                values[~supported]=mean_nearest(safer,np.ones_like(safer,dtype=bool))
            responses[key][sl]=values
    return responses,support


def score(block,window,chunk):
    x,r,t,src=block["X"],block["relation"],block["time"],block["source"]
    cols=[i for i,n in enumerate(block["names"]) if n.split(":",1)[0] in ("context","temporal")]
    features=x[:,cols]
    cut,s=block["cut"],int(block["split"])
    scores={}
    diag={}
    for group in np.unique(r[cut:]):
        earlier=np.flatnonzero(r[:cut]==group)
        if len(earlier)<128:
            earlier=np.arange(cut)
            bank=np.arange(len(t))
        else:
            bank=np.flatnonzero(r==group)
        query=cut+np.flatnonzero(r[cut:]==group)
        transform=fit_coordinates(features[earlier])
        coords=transform_coordinates(features,transform)
        start=perf_counter()
        distances,support=live_group(coords,query,bank,t,src,window*DAY,cut,chunk)
        diag[str(group)]={"reference_rows":len(earlier),"seconds":perf_counter()-start,**support}
        for key,values in distances.items():
            scores.setdefault(key,np.empty(len(t)-cut))[query-cut]=values
    return {key:calibrated(v[:s-cut],v[s-cut:],r[cut:s],r[s:]) for key,v in scores.items()},diag


def probe():
    time=np.array([0,1,1,3,4,4,5,6,7,8])
    indices=np.arange(len(time))
    x=np.arange(len(time),dtype=np.float32)[:,None]
    src=indices%2
    for width in (3,8):
        full,_=live_group(x,indices[3:],indices,time,src,width,3,3)
        for j in range(3,len(time)):
            expected=np.abs(x[j,0]-x[(time<time[j])&(time>=time[j]-width),0]).mean()
            np.testing.assert_allclose(full["rolling"][j-3],expected)
            part,_=live_group(x[:j+1],np.array([j]),indices[:j+1],time[:j+1],src[:j+1],width,3,1)
            np.testing.assert_allclose(part["rolling"][0],expected)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset",choices=["short","archive"])
    cli.add_argument("--window",type=int,default=4)
    cli.add_argument("--chunk",type=int,default=96)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    if args.window<1 or args.chunk<1 or args.dataset=="short" and args.window!=4:
        cli.error("Short folds use four days; chunk and duration must be positive")
    probe()
    require_run_path(args.output)
    args.output.mkdir(parents=True,exist_ok=False)
    dump(args.output/"contract.json",{"window_days":args.window,"chunk":args.chunk,"fit_refresh_days":7,
         "code_sha256":sha256(Path(__file__))})
    with threadpool_limits(1):
        experiment(args.dataset,args.output,partial(score,window=args.window,chunk=args.chunk),
                   fit_days=args.window,continuous=True)
