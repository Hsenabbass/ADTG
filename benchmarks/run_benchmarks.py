"""Preflight, select settings, or evaluate the two M3 benchmarks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import sys

ROOT = Path(__file__).resolve().parents[1]
for package in ("R-Benchmark", "Final-Benchmark", "tools"):
    sys.path.insert(0, str(ROOT / package))

from models_r import WIDTH
import benchmark_classical
import benchmark_graph
import benchmark_ig
from benchmark_data import load, ranking, evaluate
from benchmark_tuning import GRIDS, select_setting
from file_context import sha256
from file_context_baselines import dump
from prepare_m3_benchmark import MANIFEST, SIZES

RUN = ROOT / "runs/m3-benchmark-v1"
SEEDS = (42, 43, 44)
R_CONFIG = json.loads((ROOT/"R-Benchmark/benchmark.json").read_text())
FINAL = json.loads((ROOT/"Final-Benchmark/benchmark.json").read_text())
ARMS = [(name, arm) for name in R_CONFIG["models"] for arm in R_CONFIG["arms"]]
IG_RECORD = ROOT/"Final-Benchmark"/FINAL["candidate_results"]
ARMS += [(name, "fixed") for name in FINAL["baselines"] if name not in WIDTH]


def jobs():
    for dataset in SIZES:
        for seed in SEEDS:
            for name, arm in ARMS:
                yield dataset, seed, name, arm


def folder(job):
    dataset, seed, name, arm = job
    return RUN / dataset / str(seed) / (name.lower().replace(" ", "-") + "-" + arm)


def fingerprint():
    sources = [p for folder in ("tools","benchmarks","R-Benchmark","Final-Benchmark")
               for p in sorted((ROOT/folder).glob("*.py"))]
    sources += [ROOT/folder/"benchmark.json" for folder in ("R-Benchmark","Final-Benchmark")]
    sources.append(IG_RECORD)
    return {"manifest": sha256(MANIFEST), "sources": {str(p.relative_to(ROOT)): sha256(p) for p in sources},
            "seeds": list(SEEDS), "daily_budget": 100}


def candidates(s, name, arm, seed, settings, testing, checkpoint=None):
    if name in WIDTH:
        return benchmark_graph.candidates(s,name,arm=="on",seed,settings,testing,checkpoint)
    if name == "Isolation Graph":
        return benchmark_ig.candidates(s,arm=="on",seed,settings,testing,FINAL["cross_score_weight_on"][s.dataset])
    return benchmark_classical.candidates(s,name,seed,settings,testing)


def select(s, job, stage):
    _,seed,name,arm = job
    scores, details = candidates(s,name,arm,seed,GRIDS[name],False,stage)
    rankings = {}
    for setting, values in scores.items():
        y, rankings[setting] = ranking(s,s.stop,s.test,values)
    decision = select_setting(name,y,rankings)
    if name in WIDTH:
        best = decision["setting"]
        decision["checkpoint_sha256"] = sha256(stage/f"epoch-{best}.pt")
        for epoch in GRIDS[name]:
            if epoch != best:
                (stage/f"epoch-{epoch}.pt").unlink()
    dump(stage/"selection.json",{**decision, **details})


def test(s, job, stage):
    _,seed,name,arm = job
    decision = json.loads((folder(job)/"selection/selection.json").read_text())
    setting = decision["setting"]
    checkpoint = folder(job)/"selection"
    if name in WIDTH and sha256(checkpoint/f"epoch-{setting}.pt") != decision["checkpoint_sha256"]:
        raise ValueError(f"Selected checkpoint changed for {job}")
    scores, _ = candidates(s,name,arm,seed,(setting,),True,checkpoint)
    values = scores[setting]
    result = evaluate(s,values)
    np.save(stage/"scores.npy",values)
    dump(stage/"result.json",{**result,"setting":setting,"score_sha256":sha256(stage/"scores.npy")})


def summarize():
    rows = []
    for dataset,seed,name,arm in jobs():
        where = folder((dataset,seed,name,arm))
        selected = json.loads((where/"selection/selection.json").read_text())
        tested = json.loads((where/"evaluation/result.json").read_text())
        rows.append(dict(dataset=dataset,seed=seed,model=name,arm=arm,
                         validation_auroc=selected["validation_auroc"][str(selected["setting"])],**tested))
    paired, competitive = [], []
    ig = recorded_ig()
    for dataset in SIZES:
        for seed in SEEDS:
            candidate = next(r for r in ig[dataset]["seeds"] if r["seed"] == seed)
            competitive.append(dict(dataset=dataset, model=FINAL["candidate_model"], arm="on",
                                    candidates=FINAL["candidate_labels"], **candidate))
            for name in FINAL["baselines"]:
                group = {r["arm"]: r for r in rows if (r["dataset"],r["seed"],r["model"]) == (dataset,seed,name)}
                if name in WIDTH:
                    off, on = group["off"], group["on"]
                    paired.append(dict(dataset=dataset,seed=seed,model=name,r_off=off,r_on=on,
                                       delta_auroc=on["auroc"]-off["auroc"]))
                    competitive.append(group[FINAL["graph_baseline_arm"]])
                else:
                    competitive.append(group["fixed"])
    dump(RUN/"paired-results.json",paired)
    dump(RUN/"competitive-results.json",competitive)


def recorded_ig():
    record = json.loads(IG_RECORD.read_text())
    if record["manifest_sha256"] != sha256(MANIFEST):
        raise ValueError("Recorded IG result uses a different split manifest")
    for dataset in SIZES:
        seeds = record["datasets"][dataset]["seeds"]
        if [r["seed"] for r in seeds] != list(SEEDS):
            raise ValueError(f"Missing recorded IG seed for {dataset}")
    return record["datasets"]


def run_dataset(args):
    dataset, seeds, phase = args
    torch.set_num_threads(1)
    s = load(dataset)
    with threadpool_limits(1):
        scheduled = [job for job in jobs() if job[0] == dataset and job[1] in seeds]
        if dataset == "atlas" and len(seeds) == 1:
            # Stagger the large model families across simultaneous seed workers.
            offset = 2 * SEEDS.index(seeds[0])
            scheduled = scheduled[offset:] + scheduled[:offset]
        for job in scheduled:
            where = folder(job)
            if (where/phase).exists():
                if phase == "evaluation":
                    result = json.loads((where/phase/"result.json").read_text())
                    if sha256(where/phase/"scores.npy") != result["score_sha256"]:
                        raise ValueError(f"Saved scores changed: {where}")
                continue
            where.mkdir(parents=True,exist_ok=True)
            with TemporaryDirectory(dir=where) as tmp:
                stage = Path(tmp)/phase
                stage.mkdir()
                print(phase,*job,flush=True)
                start = perf_counter()
                (select if phase == "selection" else test)(s,job,stage)
                dump(stage/"timing.json",{"elapsed_seconds":perf_counter()-start})
                stage.rename(where/phase)


def run_phase(phase, workers):
    files = [folder(j)/"selection/selection.json" for j in jobs()]
    freeze = RUN/"selection-hashes.json"
    if phase == "evaluation":
        hashes = json.loads(freeze.read_text())
        for f in files:
            if hashes[str(f.relative_to(RUN))] != sha256(f):
                raise ValueError(f"Selection changed: {f}")
    if workers <= len(SIZES):
        groups = [(dataset, SEEDS, phase) for dataset in SIZES]
    else:
        # Schedule the larger datasets first while admitting SPEDIA from the first seed.
        groups = [(dataset, (seed,), phase) for seed in SEEDS for dataset in ("atlas", "cert", "spedia")]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        list(pool.map(run_dataset, groups))
    if phase == "selection":
        hashes = {str(f.relative_to(RUN)):sha256(f) for f in files}
        if freeze.exists() and json.loads(freeze.read_text()) != hashes:
            raise ValueError("Frozen selection records changed")
        dump(freeze,hashes)
    else:
        summarize()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", nargs="?", default="preflight", choices=("preflight","select","evaluate","overnight"))
    p.add_argument("--workers", type=int, choices=range(1, 10), default=3)
    args = p.parse_args()
    contract = fingerprint()
    recorded_ig()
    if args.phase == "preflight":
        for directory, config in (("R-Benchmark",R_CONFIG),("Final-Benchmark",FINAL)):
            if (ROOT/directory/config["splits"]).resolve() != MANIFEST.resolve():
                raise ValueError(f"{directory} references a different manifest")
        if set(R_CONFIG["models"]) != set(WIDTH) or ({name for name,_ in ARMS} | {FINAL["candidate_model"]}) != set(GRIDS):
            raise ValueError("Model definitions disagree with registered adapters or tuning grids")
        for dataset in SIZES:
            s = load(dataset)
            for split,lo,hi in (("validation",s.stop,s.test),("test",s.test,s.end)):
                unit_ids = (np.unique(np.r_[s.src[lo:hi],s.dst[lo:hi]]) if dataset == "atlas"
                            else np.arange(lo,hi))
                labels = s.evaluation["label"][unit_ids]
                expected = s.record["splits"][split]
                if (len(labels),int(labels.sum())) != (expected["units"],expected["positives"]):
                    raise ValueError(f"{dataset} {split}: evaluator population differs")
                if np.unique(labels).size != 2:
                    raise ValueError(f"{dataset} {split}: AUROC undefined")
            print(f"{dataset}: verified {s.stop}/{s.test-s.stop}/{s.end-s.test} events")
        print(f"Both benchmark routes available, {len(list(jobs()))} model/arm/dataset/seed jobs.")
        return
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    RUN.mkdir(parents=True,exist_ok=True)
    manifest = RUN/"contract.json"
    if not manifest.exists():
        if args.phase not in ("select", "overnight"):
            p.error("Select and freeze all settings first")
        with manifest.open("x") as f:
            json.dump(contract,f,indent=2)
    if json.loads(manifest.read_text()) != contract:
        raise ValueError("Benchmark inputs or code changed since selection")
    if args.phase in ("select", "overnight"):
        run_phase("selection",args.workers)
    if args.phase in ("evaluate", "overnight"):
        run_phase("evaluation",args.workers)


if __name__ == "__main__":
    main()
