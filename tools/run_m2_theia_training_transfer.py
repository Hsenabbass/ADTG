"""Compare R objectives with the recorded forest-guided binary and R-off controls on bounded THEIA."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from file_context import sha256
from file_context_baselines import dump, selected_queue
from file_context_matched_r import digest
import matched_r_training as tgn
from m2_adaptive_theia import EDGE_SHA256, theia_case
from m2_training_objectives import OBJECTIVES, ObjectiveTGN, anchored_penalty
from review_m2_training_queues import ap, auc
from run_m1_theia import DATA, DAY, metrics
from run_m2_adaptive_sampler import ARMS, tapes
from run_m2_preprocessing import ROOT, require_run_path
from run_m2_training_objectives import read
import three_relation_study as study


REFERENCE = ROOT / "runs/m2-adaptive-sampler-v1/theia"
METHODS = ("ordinary", "standard-r", "r-rank")


def fit(output, seed, r_objective="r-rank"):
    require_run_path(output)
    start = perf_counter()
    methods = ("ordinary", "standard-r", r_objective)
    anchored = r_objective == "anchored-r-interaction"

    def train(folder, dataset, genuine, events, shape, n_actions, cuts, plans, audit, order, _evaluate,
              *, time_scale, activity_window):
        old = read(REFERENCE/"contract.json")
        if (list(cuts) != old["cuts"] or list(dataset["source_row_range"]) != old["dataset"]["source_row_range"]
                or activity_window != old["activity_window_ticks"] or old["epochs"] != study.EPOCHS
                or old["r_weight"] != tgn.R_WEIGHT):
            raise ValueError("Bounded THEIA split or training reference changed")
        prior = REFERENCE / ARMS[0]
        prior_fit = read(prior / "fit.json")
        if (sha256(prior / "scores.npy") != prior_fit["score_sha256"]
                or sha256(prior / "checkpoint.pt") != prior_fit["checkpoint_sha256"]):
            raise ValueError("Recorded THEIA reference checkpoint or score hashes changed")
        np.testing.assert_array_equal(order, np.arange(cuts[-1]))
        folder.mkdir(parents=True, exist_ok=False)
        dump(folder/"donor-audit.json", audit)
        if sha256(folder/"donor-audit.json") != sha256(REFERENCE/"donor-audit.json"):
            raise ValueError("Reconstructed THEIA donor audit differs from the recorded sampler")
        _, first, stop, end = cuts
        plan, other = (plans[k] for k in ARMS)
        ids = events[-1]
        training = tapes((*events[:-1], np.where(ids < first, -1, ids)), shape, n_actions, first, plan, other,
                         time_scale=time_scale, cuts=cuts[:3])
        scoring = tapes((*events[:-1], np.where(ids < stop, -1, ids)), shape, n_actions, first,
                        time_scale=time_scale, cuts=cuts)
        coverage = {}
        actual = np.column_stack((events[3][first:stop], events[4][first:stop]))
        changed = (actual != plan.ordinary.endpoints) & plan.ordinary_valid[:, None]
        for r, name in enumerate(dataset["operation_codes"]):
            focal = events[1][first:stop] == r
            coverage[str(name)] = dict(targets=int(focal.sum()), ordinary=int((focal & plan.ordinary_valid).sum()),
                ordinary_source=int((focal & changed[:,0]).sum()), ordinary_target=int((focal & changed[:,1]).sum()),
                r={str(code): int((focal & (plan.r_relation == j)).sum()) for j,code in enumerate(dataset["operation_codes"])})
        dump(folder/"coverage.json", coverage)
        contract = dict(dataset=dataset, cuts=cuts, seed=seed, contrast_seed=42, epochs=10, r_weight=.5,
            learning_rate=.003, scoring="negative genuine logit", selection="fixed final epoch",
            methods=methods, sampler=ARMS[0], activity_window_ticks=activity_window,
            warmup_mean_rows=first if anchored else 0,
            warmup_mean_sha256=digest(*(x.numpy() for x in genuine.warmup_means)) if anchored else None,
            previous_reference_score_sha256=prior_fit["score_sha256"], reference_contract_sha256=sha256(REFERENCE/"contract.json"),
            donor_audit_sha256=sha256(folder/"donor-audit.json"), coverage_sha256=sha256(folder/"coverage.json"),
            code_sha256={name:sha256(Path(__file__).with_name(name))
                for name in ("run_m2_theia_training_transfer.py","m2_adaptive_theia.py","matched_r_training.py",
                             "m2_training_objectives.py","run_m2_adaptive_sampler.py","three_relation_study.py")},
            plan_sha256=digest(plan.ordinary_valid, plan.ordinary.endpoints, plan.r_relation, plan.r_endpoints),
            preparation_seconds=perf_counter()-start)
        dump(folder/"contract.json", contract)
        freeze = {}
        for arm in methods:
            torch.manual_seed(seed)
            cfg = OBJECTIVES[arm]
            network = ObjectiveTGN(genuine, n_actions, cfg, 0, warmup_means=genuine.warmup_means)
            stage = folder/arm
            stage.mkdir()
            values, info = study.fit_tgn("r_tgn" if cfg.r_on else "plain_tgn", stage,
                (genuine,plan,training,scoring,shape,(first,stop,end)), network=network, n_actions=n_actions,
                cross_penalty=anchored_penalty if cfg.r_mode == "anchored-interaction" else tgn.penalty)
            if values.shape != (end-stop,) or not np.isfinite(values).all():
                raise ValueError("Unaligned THEIA test vector")
            np.save(stage/"scores.npy", values, allow_pickle=False)
            if seed == 42 and arm == "standard-r":
                np.testing.assert_array_equal(values, np.load(REFERENCE/ARMS[0]/"scores.npy", allow_pickle=False))
                info["guided_score_reproduced"] = True
            original = ROOT/"runs/m2-training-theia-v1"/f"seed{seed}"
            if anchored and arm in ("ordinary", "standard-r") and (original/"freeze.json").is_file():
                hashes = read(original/"freeze.json")[arm]
                if sha256(original/arm/"scores.npy") != hashes["score_sha256"]:
                    raise ValueError("The earlier native control has changed")
                np.testing.assert_array_equal(values, np.load(original/arm/"scores.npy", allow_pickle=False))
                info["native_control_reproduced"] = True
            freeze[arm] = dict(score_sha256=sha256(stage/"scores.npy"), checkpoint_sha256=sha256(stage/"checkpoint.pt"),
                               contract_sha256=sha256(folder/"contract.json"))
            dump(stage/"fit.json", dict(**info, **freeze[arm]))
            print(f"THEIA {arm} frozen",flush=True)
        pending = folder/".freeze.json"
        dump(pending,freeze)
        pending.replace(folder/"freeze.json")

    theia_case(ROOT/DATA, output, run=train, include_warmup_means=anchored)


def evaluate(output):
    require_run_path(output)
    cfg, frozen = read(output/"contract.json"), read(output/"freeze.json")
    if (set(frozen) != set(cfg["methods"]) or set(frozen) not in (set(METHODS), {"ordinary", "standard-r", "anchored-r-interaction"})
            or sha256(ROOT/DATA/"edges.csv") != EDGE_SHA256):
        raise ValueError("Changed THEIA population or arms")
    if (sha256(output/"coverage.json") != cfg["coverage_sha256"] or
            sha256(output/"donor-audit.json") != cfg["donor_audit_sha256"]):
        raise ValueError("THEIA contrast coverage or donor audit changed")
    fits = {}
    for arm, hashes in frozen.items():
        stage = output/arm
        fit = read(stage/"fit.json")
        if any(sha256(path)!=hashes[k] or fit[k]!=hashes[k] for k,path in (
                ("score_sha256",stage/"scores.npy"),("checkpoint_sha256",stage/"checkpoint.pt"),
                ("contract_sha256",output/"contract.json"))):
            raise ValueError("Changed THEIA artifacts")
        fits[arm] = fit
    trace_keys = ("targets","ordinary","optimizer_steps")
    for fit in fits.values():
        if fit["initialization_sha256"] != fits["standard-r"]["initialization_sha256"] or fit["selected_epoch"] != 10:
            raise ValueError("Unmatched initialization or training budget")
        if any(a[k]!=b[k] for a,b in zip(fit["trace"],fits["standard-r"]["trace"],strict=True) for k in trace_keys):
            raise ValueError("Unmatched training targets")
    candidate = next(arm for arm in frozen if arm not in ("ordinary", "standard-r"))
    if [x["cross"] for x in fits[candidate]["trace"]] != [x["cross"] for x in fits["standard-r"]["trace"]]:
        raise ValueError("Changed R target coverage")
    source = cfg["dataset"]
    start, end = source["original_test_start_row"], source["source_row_range"][1]
    frame = pd.read_csv(ROOT/DATA/"edges.csv", usecols=["time","syscall","malicious"],
                        dtype={"syscall":np.int8,"malicious":bool}).iloc[start:end]
    time, rel, labels = frame.time.to_numpy(dtype=np.int64), frame.syscall.to_numpy(), frame.malicious.to_numpy()
    result = {}
    for arm in frozen:
        s = np.load(output/arm/"scores.npy", allow_pickle=False)
        m = metrics(labels,s,time)
        queue = selected_queue(s,time//DAY,np.arange(len(s)),50)
        if labels[queue].sum()!=m["hits_at_50_per_day"] or len(queue)!=m["alerts"]:
            raise ValueError("Independent THEIA daily queue disagrees")
        np.testing.assert_allclose((ap(s, labels), auc(s, labels)), (m["average_precision"], m["auroc"]),
                                   atol=1e-12, rtol=0)
        r = {}
        for name in np.unique(rel):
            mask = rel == name
            q = queue[mask[queue]]
            y = labels[mask]
            r[str(name)] = dict(rows=int(mask.sum()), positives=int(y.sum()), alerts=len(q), hits=int(labels[q].sum()),
                ap=float(average_precision_score(y,s[mask])) if y.any() else None,
                auroc=float(roc_auc_score(y,s[mask])) if len(np.unique(y))==2 else None)
        result[arm] = dict(overall=m, by_relation=r)
    dump(output/"results.json",dict(freeze_sha256=sha256(output/"freeze.json"),models=result))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    train=sub.add_parser("fit")
    train.add_argument("--seed",type=int,default=42)
    train.add_argument("--r-objective", choices=("r-rank","anchored-r-interaction"), default="r-rank")
    for cmd in (train, sub.add_parser("evaluate")):
        cmd.add_argument("--output",type=Path,required=True)
    args=vars(p.parse_args())
    command=args.pop("command")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        {"fit":fit,"evaluate":evaluate}[command](**args)
