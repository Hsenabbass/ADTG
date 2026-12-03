"""Walk-forward review on the recorded 81-day CERT development population."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from evaluate_three_relation import read_labels, read_validation, metric_slice
from file_context import DATE_FORMAT, DAY, sha256
from file_context_baselines import dump, selected_queue
from m2_preprocessing import FAMILIES, Settings, TypedPreprocessing
from run_m1_tgn import prepare_adtg_observations
from run_m2_preprocessing import ROOT, FEATURE_BATCH, cert_marks, focal_marks, require_run_path

STUDY = ROOT/"runs/three-relation-study-2026-12-02"
DATA = ROOT/"Data/CERT"


def prepare(stage, archive=None):
    began = perf_counter()
    manifest = json.loads((STUDY/"manifest.json").read_text())
    targets_path = STUDY/"validation-targets.npz"
    if sha256(targets_path) != manifest["validation_targets_sha256"]:
        raise ValueError("Original target manifest changed")
    start, stop = manifest["cutoffs"][1:]
    origin = (start//DAY-35)*DAY
    frames = []
    for relation in manifest["relations"]:
        columns = ["id","date","user","pc","activity"]
        if relation == "file":
            columns += ["to_removable_media","from_removable_media"]
        raw = DATA/"r5.2"/f"{relation}.csv"
        if sha256(raw) != manifest["source_sha256"][relation]:
            raise ValueError("Original observation source changed")
        for rows in pd.read_csv(raw,usecols=columns,dtype=str,keep_default_na=False,chunksize=100000):
            stamp = pd.to_datetime(rows.pop("date"),format=DATE_FORMAT).dt.as_unit("s").astype("int64")
            use = (stamp>=origin)&(stamp<stop)
            if use.any():
                frames.append(rows.loc[use].assign(timestamp=stamp[use],relation=relation))
    observed = pd.concat(frames,ignore_index=True).sort_values("timestamp",kind="stable",ignore_index=True)
    del frames
    times = observed.timestamp.to_numpy()
    index, events, query, fields, order = prepare_adtg_observations(observed,times)
    offset = np.searchsorted(times,start)
    labels = np.asarray(index.names)[events[1][offset:]]
    with np.load(targets_path) as targets:
        np.testing.assert_array_equal(events[0][offset:],targets["time"])
        np.testing.assert_array_equal(labels,np.array(manifest["relations"])[targets["relation"]])
        np.testing.assert_array_equal(observed.id.to_numpy()[order[offset:]],targets["raw_id"])
        np.testing.assert_array_equal(events[2][offset:],targets["action"])
    baselines = {}
    for arm in ("r_tgn","plain_tgn"):
        record = json.loads((STUDY/arm/"fit.json").read_text())
        path = STUDY/arm/"scores.npy"
        if sha256(path)!=record["score_sha256"] or sha256(STUDY/arm/"checkpoint.pt")!=record["checkpoint_sha256"]:
            raise ValueError("Original TGN scores or checkpoint changed")
        baselines[arm] = np.load(path)
    validation_offset = int(offset)
    if archive is not None:
        record = json.loads((archive/"metadata.json").read_text())
        if sha256(archive/"stream.npz") != record["sha256"]:
            raise ValueError("Full replay changed")
        with np.load(archive/"stream.npz") as previous:
            np.testing.assert_array_equal(times, previous["time"])
            np.testing.assert_array_equal(events[1], previous["relation"])
            np.testing.assert_array_equal(observed.id.to_numpy()[order], previous["tie"])
            assert int(previous["split"]) == validation_offset
            baselines = {k: previous[k] for k in baselines}
        offset = 0
    settings = Settings(int(origin))
    pipeline = TypedPreprocessing(index,events,settings,cert_marks(index,events,fields))
    days = times[offset:]//DAY
    np.savez_compressed(stage/"stream.npz",time=times[offset:],relation=events[1][offset:],
        source=query.user[offset:],target=query.computer[offset:],relations=np.array(index.names),
        tie=observed.id.to_numpy(dtype=str)[order[offset:]],**baselines)
    chunks = {}
    for day in np.unique(days):
        lower,upper = np.searchsorted(days,(day,day+1))
        blocks = []
        for pos in range(offset+lower,offset+upper,FEATURE_BATCH):
            sl = slice(pos,min(pos+FEATURE_BATCH,offset+upper))
            schema,values = pipeline.summarize(query.take(sl),events[1][sl],focal_marks(fields[sl]))
            retained = [v for family,v in zip(FAMILIES,values,strict=True)
                        if archive is None or family in ("temporal","context")]
            blocks.append(np.column_stack(retained))
        path = stage/f"day-{day}.npz"
        np.savez_compressed(path,X=np.concatenate(blocks))
        chunks[path.name] = sha256(path)
    names = [f"{family}:{col}" for family,cols in zip(FAMILIES,schema,strict=True)
             if archive is None or family in ("temporal","context") for col in cols]
    dump(stage/"cache.json",{"archive_sha256":sha256(targets_path),"origin":int(origin),"columns":names,
        "study_cutoffs":manifest["cutoffs"],"stream_sha256":sha256(stage/"stream.npz"),
        "daily_files":chunks,"validation_offset":validation_offset-int(offset),"seconds":perf_counter()-began})
    print("Longitudinal evidence frozen",len(days),len(names),flush=True)


def evaluate_long(cache,run):
    from statistics import mean
    spec = json.loads((cache/"cache.json").read_text())
    record = json.loads((run/"freeze.json").read_text())
    if record["cache_sha256"] != sha256(cache/"cache.json"):
        raise ValueError("Longitudinal evidence changed")
    scores = {}
    for name,digest in record["scores"].items():
        path=run/f"{name}.npy"
        if sha256(path)!=digest:
            raise ValueError("Frozen scores changed")
        scores[name]=np.load(path,mmap_mode="r")
    manifest=json.loads((STUDY/"manifest.json").read_text())
    with np.load(STUDY/"validation-targets.npz") as targets:
        raw_keys,relations,_=read_validation(DATA,targets,manifest)
        time=targets["time"]
        tie=np.char.add(np.char.add(relations.astype(str),":"),targets["raw_id"])
    y,people,_=read_labels(DATA/"answers",raw_keys,*spec["study_cutoffs"][1:],len(time))
    start=record["start"]
    time,tie,relations,y=(x[start:] for x in (time,tie,relations,y))
    membership=defaultdict(set,{i-start:ids for i,ids in people.items() if i>=start})
    days=time//DAY
    w=(days-days[0])//7
    results={}
    for name,values in scores.items():
        if len(values)!=len(y) or not np.isfinite(values).all():
            raise ValueError("Unequal scored populations")
        q=selected_queue(values,days,tie,50)
        metrics=metric_slice(np.ones(len(y),bool),values,y,membership,q)
        by_relation={r:metric_slice(relations==r,values,y,membership,q) for r in np.unique(relations)}
        weekly=[metric_slice(w==i,values,y,membership,q) for i in np.unique(w)]
        results[name]={"overall":metrics,"by_relation":by_relation,"weekly":weekly,
            "auroc":float(roc_auc_score(y,values)),"mean_week_case_recall":mean(x["case_recall"] for x in weekly
                                                                                if x["cases"])}
        print(name,metrics["case_hits"],metrics["cases"],metrics["event_hits"],round(metrics["average_precision"],4),
              flush=True)
    dump(run/"results.json",results)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=["cache","evaluate"])
    cli.add_argument("--cache",type=Path,default=ROOT/"runs/m2-validator-long-cache-v1")
    cli.add_argument("--output",type=Path)
    cli.add_argument("--archive",type=Path,help="Include 35 pre-validation dates and retain temporal and context evidence")
    args=cli.parse_args()
    require_run_path(args.cache)
    if args.action=="cache":
        if args.cache.exists():
            raise FileExistsError(args.cache)
        with TemporaryDirectory(dir=args.cache.parent) as scratch,threadpool_limits(1):
            stage=Path(scratch)/"cache"
            stage.mkdir()
            prepare(stage,args.archive)
            stage.rename(args.cache)
    else:
        if not args.output:
            cli.error("evaluation needs --output")
        require_run_path(args.output)
        evaluate_long(args.cache,args.output)
