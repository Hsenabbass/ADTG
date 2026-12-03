"""Transfer training-only objectives to the recorded five-epoch SPEDIA TGN."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits
import torch

from file_context import DAY, sha256
from file_context_baselines import dump, selected_queue
from file_context_matched_r import digest
import matched_r_training as tgn
from m2_preprocessing import Mark, Settings, TypedPreprocessing
from m2_relation_examples import previous_relation_plan
from m2_training_confidence import contrast_confidence, weighted_penalty, within_relation_penalty
from m2_training_objectives import OBJECTIVES, ObjectiveTGN, anchored_penalty
import run_m1_spedia as spedia
from run_m2_preprocessing import ROOT, require_run_path
from run_m2_preprocessing_spedia import action_marks
from run_m2_training_objectives import epoch_budget, read
import three_relation_study as study

SOURCE = ROOT / "Data/SPEDIA/v2/logs_SPEDIA_annotated_en.csv"
BASE = ROOT / "runs/m1-spedia-v2"
ARMS = ("ordinary", "standard-r", "mark-confidence", "mark-confidence-r", "lag-confidence-r",
        "prior-relation", "prior-relation-r", "r-rank", "balanced-mark", "balanced-mark-r",
        "anchored-r-interaction")
WARMUP_TARGET = 5_000


def fit(output, arms, seed):
    require_run_path(output)
    if sha256(SOURCE) != spedia.SOURCE_SHA256:
        raise ValueError("Unexpected SPEDIA release")
    output.mkdir(parents=True, exist_ok=False)
    metadata = read(BASE/"results.json")
    if {info["selected_epoch"] for info in metadata["models"].values()} != {5}:
        raise ValueError("The fixed transfer epoch must agree with both previously recorded M1 fits")
    observed, actions, unknown = spedia.load_observations(SOURCE)
    stop, val_end, end = spedia.FIT_STOP, spedia.VAL_STOP, len(observed)
    start = perf_counter()
    index, events, query, fields, genuine, shape, args, val_order = spedia.prepare_events(observed.iloc[:val_end], actions)
    first = 0
    if "anchored-r-interaction" in arms:
        first = int(np.searchsorted(events[0], events[0][WARMUP_TARGET - 1], side="right"))
        if not 0 < first < stop:
            raise ValueError("Expected a separate reference prefix before SPEDIA fitting")
    plan = study.make_plan(index, events, query, fields, first, stop)
    fit_rows = np.where(events[-1] < first, -1, events[-1])
    training = tgn.tape(tuple(v[:stop] for v in (*events[:-1], fit_rows)),
                        (0, first, stop), *args[:-1], first, plan)
    scoring = tgn.tape(events, (0, first, stop, val_end), *args, None)
    weights = None
    if any(OBJECTIVES[a].confidence for a in arms):
        marks = tuple(Mark("activity", name, events[2][events[1] == i],
                           tuple(j for j, (r, _) in enumerate(actions) if r == name))
                      for i, name in enumerate(index.names))
        preprocessing = TypedPreprocessing(index, events, Settings(int(events[0][0])), marks)
        rule = contrast_confidence(preprocessing, query, events[1], genuine, plan, first, stop, action_marks, index.users)
        weights = dict(ordinary=torch.from_numpy(rule.ordinary), cross=torch.from_numpy(rule.cross),
                       relation=torch.from_numpy(events[1][first:stop]))
        dump(output/"confidence-audit.json", rule.audit)
    example_plan = None
    if any(OBJECTIVES[a].prior_relation for a in arms):
        example_plan, audit = previous_relation_plan(genuine, plan, events[0], events[1], first, stop, index.names, 4)
        dump(output/"relation-example-audit.json", audit)
    dump(output/"coverage.json", plan.audit)
    contract = dict(source_sha256=spedia.SOURCE_SHA256, seed=seed, contrast_seed=study.SEED, epochs=5,
        warmup_rows=first, training_rows=stop-first, validation_rows=val_end-stop, test_rows=end-val_end,
        unknown_actions=unknown,
        arms=arms, learning_rate=.003, r_weight=.5, selection="fixed epoch previously selected by both M1 references",
        preparation_seconds=perf_counter()-start, plan_sha256=digest(plan.ordinary_valid, plan.ordinary.endpoints,
            plan.ordinary.clock_marks.numpy(), plan.r_relation, plan.r_endpoints),
        code_sha256={n: sha256(Path(__file__).with_name(n)) for n in (Path(__file__).name, "run_m1_spedia.py",
           "m2_training_objectives.py", "m2_training_confidence.py", "m2_relation_examples.py", "matched_r_training.py",
           "three_relation_study.py", "m2_preprocessing.py")})
    dump(output/"contract.json", contract)
    fits = {}
    for arm in arms:
        cfg = OBJECTIVES[arm]
        torch.manual_seed(seed)
        model = ObjectiveTGN(genuine, len(actions), cfg, first, weights)
        stage = output/arm
        stage.mkdir()
        work = genuine, example_plan if cfg.prior_relation else plan, training, scoring, shape, (first, stop, val_end)
        ordinary_loss = within_relation_penalty if cfg.preserve_relation_mass else weighted_penalty
        cross_loss = anchored_penalty if cfg.r_mode == "anchored-interaction" else tgn.penalty
        if cfg.confidence == "cross":
            cross_loss = weighted_penalty
        with epoch_budget(5):
            values, info = study.fit_tgn("r_tgn" if cfg.r_on else "plain_tgn", stage, work, network=model,
                n_actions=len(actions), ordinary_penalty=ordinary_loss if cfg.confidence == "ordinary" else tgn.penalty,
                cross_penalty=cross_loss)
        np.save(stage/"validation.npy", spedia.chronological(values, val_order, stop, val_end), allow_pickle=False)
        fits[arm] = info
    _, test_events, _, _, full, test_shape, tape_args, order = spedia.prepare_events(observed, actions)
    warmup, prefix, validation, test = tgn.tape(test_events, (0, first, stop, val_end, end), *tape_args, None)
    for arm, info in fits.items():
        stage = output/arm
        net = tgn.RelationTGN(full, len(actions)).eval()
        net.load_state_dict(torch.load(stage/"checkpoint.pt", weights_only=True, map_location="cpu")["model"])
        state = torch.zeros(test_shape)
        tgn.replay_path(net, state, warmup)
        tgn.replay_path(net, state, prefix)
        val = tgn.replay_path(net, state, validation, full, stop, val_end)
        np.testing.assert_array_equal(spedia.chronological(val, order, stop, val_end), np.load(stage/"validation.npy"))
        values = spedia.chronological(tgn.replay_path(net, state, test, full, val_end, end), order, val_end, end)
        if not np.isfinite(values).all():
            raise ValueError("Incomplete SPEDIA scores")
        np.save(stage/"scores.npy", values, allow_pickle=False)
        if not first and seed == 42 and arm in ("ordinary","standard-r"):
            old = BASE/("r_off" if arm == "ordinary" else "r_on")
            np.testing.assert_array_equal(values, np.load(old/"test-scores.npy"))
            info["m1_test_exact"] = True
        info.update(score_sha256=sha256(stage/"scores.npy"), checkpoint_sha256=sha256(stage/"checkpoint.pt"),
                    contract_sha256=sha256(output/"contract.json"))
        dump(stage/"fit.json", info)
    if len({f["initialization_sha256"] for f in fits.values()}) != 1:
        raise ValueError("Mismatched initialization")
    schedules = {tuple((t["targets"], t["ordinary"], t["optimizer_steps"]) for t in f["trace"])
                 for f in fits.values()}
    if len(schedules) != 1:
        raise ValueError("Mismatched SPEDIA targets or optimizer schedule")
    if first and {"standard-r", "anchored-r-interaction"} <= fits.keys():
        if any(a["cross"] != b["cross"] for a, b in
               zip(fits["standard-r"]["trace"], fits["anchored-r-interaction"]["trace"], strict=True)):
            raise ValueError("Mismatched SPEDIA R targets")
    pending = output/".freeze.json"
    dump(pending, {arm: {k: v[k] for k in ("score_sha256","checkpoint_sha256","contract_sha256")}
                                for arm,v in fits.items()})
    pending.replace(output/"freeze.json")
    print("All SPEDIA checkpoints and test score vectors frozen.", flush=True)


def checked_freeze(output):
    require_run_path(output)
    frozen = read(output/"freeze.json")
    cfg = read(output/"contract.json")
    if set(frozen) != set(cfg["arms"]) or sha256(SOURCE) != cfg["source_sha256"]:
        raise ValueError("Changed SPEDIA freeze or population")
    for arm, hashes in frozen.items():
        folder = output/arm
        if any(sha256(p) != hashes[k] for k,p in (("score_sha256",folder/"scores.npy"),
            ("checkpoint_sha256",folder/"checkpoint.pt"),("contract_sha256",output/"contract.json"))):
            raise ValueError("Changed SPEDIA artifact")
    return cfg, frozen


def evaluate(output):
    _, frozen = checked_freeze(output)
    frame, _, _ = spedia.load_observations(SOURCE)
    test = frame.iloc[spedia.VAL_STOP:]
    labels = spedia.labels_for(SOURCE, test.id)
    seen = test.pc.isin(frame.pc.iloc[:spedia.FIT_STOP]).to_numpy()
    relation = test.relation.to_numpy()
    days = test.time.to_numpy()//DAY
    result = {}
    for arm in frozen:
        scores = np.load(output/arm/"scores.npy")
        selected = selected_queue(scores, days, test.id.to_numpy(), 50)
        def group(mask):
            y = labels[mask]
            q = selected[mask[selected]]
            return dict(events=len(y), positives=int(y.sum()), queue_rows=len(q), event_hits=int(labels[q].sum()),
                auroc=float(roc_auc_score(y,scores[mask])) if len(np.unique(y))==2 else None,
                average_precision=float(average_precision_score(y,scores[mask])) if y.sum() else None)
        result[arm] = dict(overall=group(np.ones(len(test),bool)), seen_agents=group(seen),
                          by_relation={name:group(relation == name) for name in np.unique(relation)})
    dump(output/"results.json", dict(freeze_sha256=sha256(output/"freeze.json"), days=len(np.unique(days)), models=result))


def verify(outputs, output):
    from review_m2_training_queues import ap, group_auc_terms

    require_run_path(output)
    groups = [(folder, *checked_freeze(folder)) for folder in outputs]
    frame, _, _ = spedia.load_observations(SOURCE)
    test = frame.iloc[spedia.VAL_STOP:].reset_index(drop=True)
    labels = spedia.labels_for(SOURCE, test.id)
    seen = test.pc.isin(frame.pc.iloc[:spedia.FIT_STOP]).to_numpy()
    table = pd.DataFrame(dict(day=test.time//DAY, identifier=test.id))
    masks = {"overall": np.ones(len(test), bool), "seen_agents": seen,
             **{r: test.relation.to_numpy() == r for r in test.relation.unique()}}
    contract_keys = ("source_sha256", "contrast_seed", "epochs", "training_rows", "validation_rows", "test_rows", "plan_sha256")
    if len({tuple(cfg[k] for k in contract_keys) for _, cfg, _ in groups}) != 1:
        raise ValueError("Unmatched SPEDIA populations or contrast plans")
    result = {}
    for folder, cfg, frozen in groups:
        metrics = read(folder/"results.json")
        if metrics["freeze_sha256"] != sha256(folder/"freeze.json"):
            raise ValueError("Stale SPEDIA evaluation")
        cell = result.setdefault(str(cfg["seed"]), {})
        for arm, hashes in frozen.items():
            if arm in cell:
                raise ValueError("Duplicate SPEDIA checkpoint for this seed and arm")
            stage = folder/arm
            scores, fit = np.load(stage/"scores.npy", allow_pickle=False), read(stage/"fit.json")
            if any(fit[k] != v for k,v in hashes.items()) or fit["selected_epoch"] != cfg["epochs"]:
                raise ValueError("Inconsistent SPEDIA fit record")
            ordered = table.assign(score=scores).sort_values(["day","score","identifier"], ascending=[True,False,True])
            queue = ordered.index[ordered.groupby("day").cumcount() < 50].to_numpy()
            saved = metrics["models"][arm]
            for name, mask in masks.items():
                m = saved[name] if name in ("overall","seen_agents") else saved["by_relation"][name]
                y, s = labels[mask], scores[mask]
                hits = int(y.sum())
                q = queue[mask[queue]]
                if (len(y),hits,len(q),int(labels[q].sum())) != (m["events"],m["positives"],m["queue_rows"],m["event_hits"]):
                    raise ValueError(f"SPEDIA queue disagreement at {stage}/{name}")
                for actual, expected in ((ap(s,y), m["average_precision"]),
                       ((rankdata(s)[y.astype(bool)].sum()-hits*(hits+1)/2)/(hits*(len(y)-hits))
                        if 0<hits<len(y) else None, m["auroc"])):
                    if actual is None or expected is None:
                        if actual is not expected:
                            raise ValueError("Undefined SPEDIA metric differs")
                    else:
                        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
            trace = fit["trace"][-1]
            terms = group_auc_terms(scores,labels.astype(bool),np.where(seen,"seen","new"))
            np.testing.assert_allclose(terms["overall"], saved["overall"]["auroc"], atol=1e-12, rtol=0)
            cell[arm] = dict(seen_agent_auc_terms=terms, path=str(stage), initialization=fit["initialization_sha256"], **hashes,
                ordinary_loss=trace["ordinary_loss_sum"]/trace["ordinary"],
                ordinary_accuracy=trace["ordinary_ordered"]/trace["ordinary"],
                r_loss=trace["cross_loss_sum"]/trace["cross"] if trace["cross"] else None,
                r_accuracy=trace["cross_ordered"]/trace["cross"] if trace["cross"] else None,
                training_seconds=fit["training_seconds"], **saved)
    if any(len({v["initialization"] for v in cell.values()}) != 1 for cell in result.values()):
        raise ValueError("SPEDIA initialization mismatch")
    output.parent.mkdir(parents=True, exist_ok=True)
    dump(output, dict(seeds=result, population={k:groups[0][1][k] for k in contract_keys}))


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="command",required=True)
    train=sub.add_parser("fit")
    train.add_argument("--arms",choices=ARMS,nargs="+",required=True)
    train.add_argument("--seed",type=int,default=42)
    for command in (train,sub.add_parser("evaluate")):
        command.add_argument("--output",type=Path,required=True)
    ver=sub.add_parser("verify")
    ver.add_argument("--output",type=Path,required=True)
    ver.add_argument("--outputs",type=Path,nargs="+",required=True)
    args=vars(cli.parse_args())
    command=args.pop("command")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        {"fit":fit, "evaluate":evaluate, "verify":verify}[command](**args)
