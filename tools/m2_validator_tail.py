"""Test upper-tail saturation and relation allocation on the same frozen neighbor readout."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from file_context import DAY, sha256
from file_context_baselines import dump
from m2_validator_finalists import local_distance
from m2_validator_periods import experiment
from m2_validator_queue import daily_rank
from m2_validator_replication import compare_frozen_periods
from m2_validator_review import calibrated
from run_m2_preprocessing import ROOT, require_run_path


def extrapolate(reference, query, ref_relation, relation):
    score = calibrated(reference, query, ref_relation, relation)
    fits = {}
    for g in np.unique(relation):
        earlier = reference[ref_relation==g]
        if len(earlier)<30:
            earlier = reference
        threshold = np.quantile(earlier,.95)
        excess = earlier[earlier>threshold]-threshold
        fits[str(int(g))] = {"earlier":len(earlier),"strict_excess":len(excess)}
        if len(excess)<32:
            continue
        mask = (relation==g)&(query>threshold)
        at_threshold = np.log1p(len(earlier)) - np.log1p((earlier>=threshold).sum())
        score[mask] = at_threshold + (query[mask]-threshold)/excess.mean()
    return score, fits


def examine(reference, query, rcal, relation, days, tie):
    original = calibrated(reference,query,rcal,relation)
    curve, diagnostics = extrapolate(reference,query,rcal,relation)
    scores = {"calibrated":original,"raw":query,"exponential_tail":curve}
    names = ("daily","raw_tie","one_per_relation","equal_relations","sqrt_volume","tail_daily")
    rank = {k:np.empty(len(days),dtype=np.int32) for k in names}
    concentration=[]
    for day in np.unique(days):
        rows=np.flatnonzero(days==day)
        base=daily_rank(original[rows],tie[rows])
        resolved=np.argsort(np.lexsort((tie[rows],-query[rows],-original[rows])))+1
        local=np.empty(len(rows),int)
        volume=np.empty(len(rows),float)
        for g in np.unique(relation[rows]):
            use=relation[rows]==g
            local[use]=daily_rank(original[rows][use],tie[rows][use])
            volume[use]=use.sum()
        def ordered(priority):
            return np.argsort(np.lexsort((base,priority)))+1
        ranks={"daily":base,"raw_tie":resolved,"one_per_relation":ordered(local>1),
               "equal_relations":ordered(local),"sqrt_volume":ordered((local-.5)/np.sqrt(volume)),
               "tail_daily":daily_rank(curve[rows],tie[rows])}
        for k, order in ranks.items():
            rank[k][rows]=-order
        selected=base<=50
        cutoff=original[rows][base==min(50,len(rows))][0]
        concentration.append({"rows":len(rows),"same_score_as_cutoff":int((original[rows]==cutoff).sum()),
            "relations_in_original_queue":int(len(np.unique(relation[rows][selected]))),
            "alerts_changed_by_raw_tie":int(((resolved<=50)&~selected).sum())})
    scores.update(rank)
    return scores, {"fits":diagnostics,"dates":concentration}


def cert(block):
    r,t=block["relation"],block["time"]
    cut,s=block["cut"],int(block["split"])
    cols=[i for i,n in enumerate(block["names"]) if n.partition(":")[0] in ("context","temporal")]
    d=local_distance(block["X"][:,cols],r,cut,0,42)
    return examine(d[:s-cut],d[s-cut:],r[cut:s],r[s:],t[s:]//DAY,block["tie"])


def native(dataset,out):
    import m2_validator_provenance as source
    if dataset=="atlas":
        import duckdb
        root=ROOT/"Data/ATLASv2/EDR"
        with duckdb.connect(config={"threads":1}) as db:
            db.read_parquet([str(p) for p in sorted((root/"event_table").glob("*.parquet"))]).create_view("events")
            clock=db.execute("SELECT timestamp_rec // 1000000 AS t FROM events "
                             "ORDER BY timestamp_rec, lower(event_uuid), event_uuid").fetchnumpy()["t"]
        start=json.loads((ROOT/"runs/m1-atlas-v1/contract.json").read_text())["split"]["boundaries"][2]
        t=clock[start:]
    else:
        root=ROOT/"Data/THEIA/E3/darpa_theia_0to24"
        t=pd.read_csv(root/"edges.csv",usecols=["time"]).time.to_numpy()[source.TEST:]
    parent=ROOT/f"runs/m2-validator-{dataset}-profiles-v1"
    prior=json.loads((parent/"freeze.json").read_text())
    if sha256(parent/"scores.npz")!=prior["scores_sha256"]:
        raise ValueError("Parent native score file changed")
    with np.load(parent/"scores.npz") as frozen:
        identity=hashlib.sha256(frozen["neighbor"].tobytes()).digest()
    recorded={}
    # Observe the native adapter's calibration input without changing its fitted estimators or returned scores.
    # The captured call must reproduce the complete previously frozen neighbor vector, at full precision.
    def observe(reference,query,rcal,r):
        result=calibrated(reference,query,rcal,r)
        if hashlib.sha256(result.tobytes()).digest()==identity:
            if recorded:
                raise ValueError("Ambiguous frozen native arm")
            scores, diagnostics=examine(reference,query,rcal,r,t//86_400_000,np.arange(len(t)))
            recorded.update(scores=scores,diagnostics=diagnostics)
        return result
    with TemporaryDirectory(dir=out) as scratch:
        stage=Path(scratch)
        with patch.object(source,"calibrated",observe):
            source.build(root,stage,dataset,neighbors=True)
        frozen=json.loads((stage/"freeze.json").read_text())
        if not recorded:
            raise ValueError("Native replay failed to recover original neighbor scores")
    path=out/"scores.npz"
    np.savez_compressed(path,**recorded["scores"])
    dump(out/"freeze.json",{**frozen,"scores_sha256":sha256(path),"source_run":str(parent),
         "instrument_sha256":sha256(Path(__file__)),"diagnostics":recorded["diagnostics"]})
    source.evaluate(root,out)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset",choices=("short","archive","replication","atlas","theia"))
    cli.add_argument("--output",required=True,type=Path)
    args=cli.parse_args()
    require_run_path(args.output)
    args.output.mkdir(parents=True,exist_ok=False)
    dump(args.output/"contract.json",{"quantile":.95,"minimum_excesses":32,"budget":50,
         "code_sha256":sha256(Path(__file__))})
    with threadpool_limits(1):
        if args.dataset in ("atlas","theia"):
            native(args.dataset,args.output)
        elif args.dataset=="replication":
            compare_frozen_periods(args.output,cert)
        else:
            experiment(args.dataset,args.output,cert)
