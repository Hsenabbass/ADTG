"""Reserve a fixed share of the daily review queue for a second, independently frozen evidence score."""

import argparse
from bisect import bisect_left
import json
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np

from file_context import DAY,sha256
from file_context_baselines import dump
from m2_validator_longitudinal import evaluate_long
from m2_validator_periods import fixed_periods
from m2_validator_queue import daily_rank
from m2_validator_study import evaluate,freeze
from run_m2_preprocessing import ROOT,require_run_path


class DailyReviewQueue:
    """Collect immutable arrival scores for one source date using at most budget + reserve entries."""

    def __init__(self, budget=50, reserve=10):
        if budget < 1 or not 0 <= reserve <= budget:
            raise ValueError("The reserve must fit inside a positive daily budget")
        self.budget = budget
        self.reserve = reserve
        self.neighbors = []
        self.nominations = []

    @staticmethod
    def _retain(items, size, entry):
        if not size or (len(items)==size and entry>=items[-1]):
            return
        position = bisect_left(items, entry)
        if position < len(items) and items[position]==entry:
            return
        items.insert(position, entry)
        if len(items)>size:
            items.pop()

    def offer(self, row, tie, neighbor, graph):
        """row is a unique event index; tie is its stable ordering key. None means no graph evidence."""
        if not isfinite(neighbor) or (graph is not None and not isfinite(graph)):
            raise ValueError("Provide finite priorities or explicitly omit the graph nomination")
        base = (-neighbor, tie, row)
        self._retain(self.neighbors, self.budget, base)
        if graph is not None:
            self._retain(self.nominations, self.reserve, (-graph, tie, row, base))

    def selected(self):
        first = sorted(entry[-1] for entry in self.nominations)
        selected = {entry[2] for entry in first}
        ordered = first + [entry for entry in self.neighbors if entry[2] not in selected]
        return [entry[2] for entry in ordered[:self.budget]]


def available_review(base, priority, available, days, tie, reserve=10):
    """Leave unsupported nominations open for the day’s primary ranking."""
    result = np.empty(len(base),np.int32)
    for day in np.unique(days):
        rows = np.flatnonzero(days==day)
        initial = daily_rank(base[rows],tie[rows])
        eligible = np.flatnonzero(available[rows])
        order = np.lexsort((tie[rows][eligible],-priority[rows][eligible]))
        chosen = np.zeros(len(rows),bool)
        chosen[eligible[order[:reserve]]] = True
        result[rows] = -(np.argsort(np.lexsort((initial,~chosen)))+1)
    return result


def review(base,lanes,times,tie):
    output={}
    by_day=[]
    days=times//DAY
    for day in np.unique(days):
        rows=np.flatnonzero(days==day)
        original=daily_rank(base[rows],tie[rows])
        opts={k:daily_rank(v[rows],tie[rows]) for k,v in lanes.items()}
        def save(name,rank):
            output.setdefault(name,np.empty(len(base),dtype=np.int32))[rows]=-rank
        save("original",original)
        for key,order in opts.items():
            for reserve in (5,10,25):
                name=f"{key}-{reserve}"
                chosen=order<=reserve
                rank=np.argsort(np.lexsort((original,~chosen)))+1
                save(name,rank)
                enter=(rank<=50)&(original>50)
                by_day.append({"day":int(day),"lane":name,"new_alerts":int(enter.sum()),
                               "deepest_original_rank":int(original[enter].max()) if np.any(enter) else 0})
    return output,by_day


def load_short(root,pair,evidence,names):
    record=json.loads((root/pair/"freeze.json").read_text())
    path=root/pair/"scores.npz"
    if sha256(path)!=record["score_sha256"] or record["evidence_sha256"]!=evidence:
        raise ValueError("Frozen short scores changed")
    with np.load(path) as d:
        return {k:d[k] for k in names}


def load_long(root,cache,names):
    record=json.loads((root/"freeze.json").read_text())
    if record["start"]!=0 or record["cache_sha256"]!=sha256(cache/"cache.json"):
        raise ValueError("Archive populations differ")
    scores={}
    for k in names:
        path=root/f"{k}.npy"
        if sha256(path)!=record["scores"][k]:
            raise ValueError("Frozen archive scores changed")
        scores[k]=np.load(path)
    return scores


def delivery(dataset, graph, out):
    from m2_validator_review_ties import observe
    from prepare_m1_splits import PAIRS
    from m2_validator_graph_audit import open_archive, open_fold

    report = {}
    for fold in (("archive",) if dataset=="archive" else PAIRS):
        obs,_ = observe(dataset,fold)
        time = obs.timestamp.to_numpy()
        tie = (obs.relation+":"+obs.id).to_numpy()
        names = ("neighbor","source","target")
        arms = open_archive(graph,names) if dataset=="archive" else open_fold(graph,fold,names)
        base = arms["neighbor"]
        priority = (arms["source"]+arms["target"])/2
        reviewed = ROOT/f"runs/m2-validator-graph-absolute-{dataset}-v1"
        frozen = open_archive(reviewed,("both-10",)) if dataset=="archive" else open_fold(reviewed,fold,("both-10",))
        days = time//DAY
        times = []
        slots = 0
        for day in np.unique(days):
            rows = np.flatnonzero(days==day)
            active = DailyReviewQueue()
            began = perf_counter()
            for row in rows:
                active.offer(int(row), tie[row], base[row], priority[row])
            selected = active.selected()
            times.append(perf_counter()-began)
            expected = rows[np.argsort(-frozen["both-10"][rows])[:50]]
            np.testing.assert_array_equal(selected, expected)
            slots += len(selected)
        report[fold] = {"rows":len(time),"source_days":len(times),"identical_ordered_alerts":slots,
                     "retained_entries_upper_bound":60,"seconds":sum(times),"rows_per_second":len(time)/sum(times),
                     "day_seconds_p50_p95_max":np.quantile(times,[.5,.95,1]).tolist()}
    dump(out/"delivery.json",report)


def study(dataset,graph,out,absolute=False,external_base=False,ensemble=()):
    primary=ROOT/f"runs/m2-validator-finalists-{dataset}-v1"
    names=("neighbor","emission","transition","source","target","profile_frequency") if absolute else ("neighbor","emission","transition")
    if external_base and absolute:
        names=("source","target","profile_frequency")
    def combine(read):
        items=[read(path) for path in (graph,*ensemble)]
        return {k:np.mean([v[k] for v in items],axis=0) for k in names} if ensemble else items[0]
    def lanes(g,baseline):
        if absolute:
            return {"source":g["source"],"target":g["target"],"both":(g["source"]+g["target"])/2,
                    "frequency":g["profile_frequency"]}
        return {"transition":g["transition"],"emission":g["emission"],"tgn":baseline["relation_tgn"]}
    diag={}
    if dataset=="short":
        for pair,block,meta in fixed_periods():
            begin=perf_counter()
            g=combine(lambda path:load_short(path,pair,meta["sha256"],names))
            baseline=load_short(primary,pair,meta["sha256"],("neighbor","relation_tgn"))
            if not external_base:
                np.testing.assert_allclose(g["neighbor"],baseline["neighbor"],rtol=0,atol=1e-8)
            s=int(block["split"])
            scores,diag[pair]=review(baseline["neighbor"],lanes(g,baseline),block["time"][s:],block["tie"])
            freeze(out,pair,meta,scores,{"all_reviews":perf_counter()-begin})
        evaluate(out)
    else:
        begin=perf_counter()
        cache=ROOT/"runs/m2-validator-archive-cache-v1"
        spec=json.loads((cache/"cache.json").read_text())
        if sha256(cache/"stream.npz")!=spec["stream_sha256"]:
            raise ValueError("Archive inputs changed")
        with np.load(cache/"stream.npz") as d:
            s=spec["validation_offset"]
            times=d["time"][s:]
            tie=np.char.add(np.char.add(d["relations"][d["relation"][s:]],":"),d["tie"][s:])
        g=combine(lambda path:load_long(path,cache,names))
        baseline=load_long(primary,cache,("neighbor","relation_tgn"))
        if not external_base:
            np.testing.assert_allclose(g["neighbor"],baseline["neighbor"],rtol=0,atol=1e-8)
        scores,diag["archive"]=review(baseline["neighbor"],lanes(g,baseline),times,tie)
        digests={}
        for k,v in scores.items():
            path=out/f"{k}.npy"
            np.save(path,v)
            digests[k]=sha256(path)
        dump(out/"freeze.json",{"scores":digests,"cache_sha256":sha256(cache/"cache.json"),"start":0,
             "graph_sha256":sha256(graph/"freeze.json"),"seconds":perf_counter()-begin})
        evaluate_long(cache,out)
    dump(out/"diagnostics.json",diag)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset",choices=["short","archive"])
    cli.add_argument("--graph",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--absolute",action="store_true",help="Review conditional profile probabilities and their marginal control")
    cli.add_argument("--delivery",action="store_true",help="Replay the arrival priorities through a bounded day-close queue")
    cli.add_argument("--external-base",action="store_true",help="Use the original four-day neighbor as the common primary score")
    cli.add_argument("--ensemble",type=Path,nargs="+",default=[],help="Additional frozen graphs for an equal mean of relation-calibrated priorities")
    args=cli.parse_args()
    require_run_path(args.output)
    args.output.mkdir(parents=True,exist_ok=False)
    dump(args.output/"contract.json",{"reservations":[5,10,25],"primary_reservation":10,
         "daily_budget":50,"graph":str(args.graph),"absolute":args.absolute,"external_base":args.external_base,
         "ensemble":[str(p) for p in args.ensemble],"code_sha256":sha256(Path(__file__))})
    if args.delivery:
        delivery(args.dataset,args.graph,args.output)
    else:
        study(args.dataset,args.graph,args.output,args.absolute,args.external_base,args.ensemble)
