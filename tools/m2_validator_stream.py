"""Measure immediate and buffered service of the same fitted validator on frozen event streams."""

import argparse
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from file_context import DAY,sha256
from file_context_baselines import dump
from m2_validator_arrival import NeighborValidator
from m2_validator_periods import experiment, fixed_periods
from run_m2_preprocessing import ROOT, require_run_path


def servings(time,width):
    if width<0:
        raise ValueError("A buffering interval cannot be negative")
    if width==0:
        return np.arange(len(time)+1)
    # width=1 is one distinct integer timestamp; no extra source-clock delay.
    return np.r_[0,np.flatnonzero(np.diff(time//width))+1,len(time)]


def service(model,names,x,r,t,width):
    bounds=servings(t,width)
    out=np.empty(len(t))
    elapsed=np.empty(len(bounds)-1)
    total=perf_counter()
    for i,(a,b) in enumerate(zip(bounds[:-1],bounds[1:])):
        begin=perf_counter()
        out[a:b]=model.score(names,x[a:b],r[a:b],t[a:b])
        elapsed[i]=perf_counter()-begin
    seconds=perf_counter()-total
    waits=(width-1-t%width) if width else np.zeros(len(t))
    return out,{"seconds":seconds,"calls":len(elapsed),"rows_per_second":len(t)/seconds,
                "call_ms_quantiles":(1000*np.quantile(elapsed,[.5,.95,.99,1.])).tolist(),
                "buffer_wait_seconds_quantiles":np.quantile(waits,[.5,.95,1.]).tolist()}


def benchmark(block,widths):
    s=int(block["split"])
    x,t,r,names=block["X"],block["time"],block["relation"],tuple(block["names"])
    begin=perf_counter()
    model=NeighborValidator(names,x[:s],r[:s],t[:s],block["cut"])
    info={"fit_and_calibration_seconds":perf_counter()-begin,"support":{str(g):model.support(g) for g in np.unique(r[s:])}}
    begin=perf_counter()
    reference=model.score(names,x[s:],r[s:],t[s:])
    info["whole_block_seconds"]=perf_counter()-begin
    scores={"batch":reference}
    for width in widths:
        key=f"buffer-{width}"
        scores[key],info[key]=service(model,names,x[s:],r[s:],t[s:],width)
        delta=np.abs(scores[key]-reference)
        info[key].update({"nonidentical":int(np.count_nonzero(delta)),"max_abs_delta":float(delta.max())})
        print(key,len(delta),"rows",round(info[key]["seconds"],1),"seconds",info[key]["nonidentical"],"differences",flush=True)
    return scores,info


def stream_to_queue(output, encoding):
    """Measure both fitted heads and day-close selection from the same individual arrivals."""
    from m2_validator_graph_review import DailyReviewQueue, load_short
    from m2_validator_graph_stream import ProfileGraph

    report = {}
    control = ROOT / "runs/m2-validator-profile-controls-short-v1"
    key = f"{encoding}-10"
    for fold, block, meta in fixed_periods():
        x, relation, time = block["X"], block["relation"], block["time"]
        names = tuple(block["names"])
        split = int(block["split"])
        ranks = load_short(control, fold, meta["sha256"], (key,))[key]
        began = perf_counter()
        neighbor = NeighborValidator(names, x[:split], relation[:split], time[:split], block["cut"])
        graph = ProfileGraph(block, encoding=encoding)
        fit_seconds = perf_counter() - began
        days = time[split:] // DAY
        samples = np.empty(len(days))
        n_alerts = 0
        for day in np.unique(days):
            rows = np.flatnonzero(days == day)
            queue = DailyReviewQueue()
            for row in rows:
                started = perf_counter()
                part = slice(split + row, split + row + 1)
                values, relations, times = x[part], relation[part], time[part]
                base = neighbor.score(names, values, relations, times)
                priority, available = graph.score_for_review(
                    values, relations, times, block["source"][part], block["target"][part])
                queue.offer(int(row), block["tie"][row], base[0], priority[0] if available[0] else None)
                samples[row] = perf_counter() - started
            selected = queue.selected()
            expected = rows[np.argsort(-ranks[rows])[:50]]
            np.testing.assert_array_equal(selected, expected)
            n_alerts += len(selected)
        report[fold] = {"rows": len(days), "dates": len(np.unique(days)), "identical_ordered_alerts": n_alerts,
                        "fit_and_calibration_seconds": fit_seconds, "score_and_offer_seconds": float(samples.sum()),
                        "call_ms_p50_p95_p99_max": (1000 * np.quantile(samples, [.5, .95, .99, 1])).tolist()}
        dump(output / "verification.json", report)
        print(fold, n_alerts, "ordered alerts matched", flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset",choices=["short","archive"])
    experiment_type = cli.add_mutually_exclusive_group(required=True)
    experiment_type.add_argument("--widths",type=int,nargs="+")
    experiment_type.add_argument("--queue-profile", choices=("mixture", "centroid"),
                                 help="Verify both live heads and the bounded queue on the standard folds")
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    if args.widths and min(args.widths)<0:
        cli.error("Widths must be nonnegative")
    if args.queue_profile and args.dataset != "short":
        cli.error("--queue-profile uses the standard folds")
    require_run_path(args.output)
    args.output.mkdir(parents=True,exist_ok=False)
    contract = {"widths_seconds":args.widths,"code_sha256":sha256(Path(__file__)),
                "validator_sha256":sha256(Path(__file__).with_name("m2_validator_arrival.py"))}
    if args.queue_profile:
        contract.update({"encoding": args.queue_profile, "source": "preprocessed arrivals",
                         "graph_sha256": sha256(Path(__file__).with_name("m2_validator_graph_stream.py")),
                         "queue_sha256": sha256(Path(__file__).with_name("m2_validator_graph_review.py"))})
    dump(args.output/"contract.json",contract)
    with threadpool_limits(1):
        if args.queue_profile:
            stream_to_queue(args.output,args.queue_profile)
        else:
            experiment(args.dataset,args.output,partial(benchmark,widths=args.widths))
