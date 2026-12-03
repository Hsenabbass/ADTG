"""Run locked validators on eight complete weeks before the first fixed M1 warmup."""

import argparse
from collections import defaultdict
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from evaluate_three_relation import metric_slice
from file_context import DAY, sha256
from file_context_baselines import dump, selected_queue
from m2_preprocessing import FAMILIES, Settings, TypedPreprocessing
from m2_validator_directory import DIRECTORY, department, rank_all
from m2_validator_finalists import score as score_finalists
from m2_validator_graph_ablation import mark_codes
from m2_validator_graph_review import review
from m2_validator_longitudinal import DATA as CERT, STUDY
from m2_validator_replication import fit_upstream
from m2_validator_review import calibrated
from m2_validator_transitions import conditional, predecessor, study as profile_scores
from prepare_m1_splits import PAIRS, SOURCE_HASHES, intervals, read_answers, read_observations
from run_m1_baselines import midas
from run_m1_tgn import prepare_adtg_observations
from run_m2_preprocessing import FEATURE_BATCH, ROOT, cert_marks, focal_marks, require_run_path


def contract(period="early56"):
    windows = intervals()
    if period == "early56":
        end = min(v["warmup"][0] for v in windows.values())
        weeks = 8
        selection = "Eight complete weeks ending at the origin of the earliest standard M1 warmup"
    else:
        end = windows[period]["validation"][0]//DAY*DAY - 21*DAY
        weeks = 2
        selection = "Two complete weeks immediately before the start of each previous 21-day replication"
    start = end - 7*weeks*DAY
    fit_end = start - 7*DAY
    fit_start = fit_end - 42*DAY
    if end > json.loads((STUDY / "manifest.json").read_text())["cutoffs"][1]:
        raise ValueError("Development interval extends beyond original training")
    return {"bounds": [fit_start-7*DAY, fit_start, fit_end, start, end], "source_sha256": SOURCE_HASHES,
            "directory_sha256": sha256(DIRECTORY), "profiles": 8, "seed": 42, "budget": 50,
            "review_slots": 10, "neighbors": 32, "weeks": weeks, "fit_days": 4, "calibration_days": 3,
            "selection": selection, "period": period, "endpoint_seeds": [] if period=="early56" else [42,43,44],
            "methods_sha256": {name: sha256(Path(__file__).with_name(name)) for name in
                (Path(__file__).name, "m2_validator_finalists.py", "m2_validator_transitions.py",
                 "m2_validator_directory.py", "m2_preprocessing.py", "m2_validator_graph_ablation.py",
                 "matched_r_training.py", "three_relation_study.py", "m2_validator_endpoint_review.py")}}


def marked_lane(block):
    r, t, cut, s = block["relation"], block["time"], block["cut"], block["split"]
    word, width = mark_codes(block["X"], block["names"], r, cut)
    result = np.zeros(len(t)-s)
    for key in ("source", "target"):
        previous, age = predecessor(t, block[key], word)
        value, _, _ = conditional(cut, r, word, previous, age, width, len(block["relations"]))
        result += .5 * calibrated(value[cut:s], value[s:], r[cut:s], r[s:])
    return result


def reuse_checkpoints(obs, times, first, ref, parent, additional_cuts=()):
    import matched_r_training as model
    import three_relation_study as upstream
    from file_context_order import ACTIONS

    prior = json.loads((parent / "contract.json").read_text())
    old_end = int(np.searchsorted(times, prior["bounds"][-1]))
    index, events, query, fields, order = prepare_adtg_observations(obs, times)
    examples = upstream.examples(index, query, fields)
    shape = (index.users + index.hosts, len(index.names), model.HIDDEN)
    network = model.RelationTGN(examples, len(ACTIONS)).requires_grad_(False).eval()
    target = np.where(events[-1] >= ref, events[-1], -1)
    if any(i < old_end or i > len(times) for i in additional_cuts):
        raise ValueError("Additional replay boundaries must follow the original freeze")
    cuts = sorted({0, first, ref, old_end, *additional_cuts, len(times)})
    tape = model.tape((*events[:-1], target), cuts, *shape[:2], len(ACTIONS), first, None)
    export = np.argsort(order[ref:])
    logits = {}
    for name in ("r_tgn", "plain_tgn"):
        source = parent / name
        fit = json.loads((source / "fit.json").read_text())
        if (sha256(source / "checkpoint.pt") != fit["checkpoint_sha256"]
                or sha256(source / "reference-and-review.npy") != fit["score_sha256"]):
            raise ValueError("Parent TGN checkpoint or canonical replay changed")
        network.load_state_dict(torch.load(source / "checkpoint.pt", weights_only=True, map_location="cpu")["model"])
        state = torch.zeros(shape)
        for warmup in tape[:2]:
            model.replay_path(network, state, warmup)
        chunks = [model.replay_path(network, state, blocks, examples, lo, hi)
                  for blocks,lo,hi in zip(tape[2:], cuts[2:-1], cuts[3:], strict=True)]
        logits[name] = np.concatenate(chunks)[export]
        np.testing.assert_array_equal(logits[name][:old_end-ref], np.load(source / "reference-and-review.npy"))
    return logits


def gated_reserves(neighbor, source, target, time, tie):
    """At most ten nominations by mean role priority, conditional on empirical endpoint tails."""
    from m2_validator_queue import daily_rank

    methods = {}
    counts = {}
    for day in np.unique(time // DAY):
        rows = np.flatnonzero(time // DAY == day)
        base = daily_rank(neighbor[rows], tie[rows])
        mean = (source[rows] + target[rows])/2
        order = np.lexsort((tie[rows], -mean))
        cutoff = np.log(max(1, len(rows)/10))
        both = np.minimum(source[rows], target[rows]) >= cutoff
        either = np.maximum(source[rows], target[rows]) >= cutoff + np.log(2)
        gates = {"both": both, "either": either}
        counts[int(day)] = {}
        for name, eligible in gates.items():
            nominations = order[eligible[order]][:10]
            counts[int(day)][name] = len(nominations)
            for key, selected in ((name, nominations), (name+"-count-control", order[:len(nominations)])):
                reserved = np.zeros(len(rows), bool)
                reserved[selected] = True
                rank = np.argsort(np.lexsort((base, ~reserved))) + 1
                methods.setdefault(key, np.empty(len(time), np.int32))[rows] = -rank
    return methods, counts


def temporal_context(prep, events, query, fields, order, lo, hi):
    pieces = []
    for i in range(lo, hi, FEATURE_BATCH):
        part = slice(i, min(i+FEATURE_BATCH, hi))
        schema, arrays = prep.summarize(query.take(part), events[1][part], focal_marks(fields[part]))
        pieces.append(np.column_stack([v for f, v in zip(FAMILIES, arrays, strict=True) if f in ("context", "temporal")]))
    names = [f"{f}:{n}" for f, cols in zip(FAMILIES, schema, strict=True) if f in ("context", "temporal") for n in cols]
    positions = np.argsort(order[lo:hi])
    np.testing.assert_array_equal(order[lo:hi][positions], np.arange(lo, hi))
    return np.concatenate(pieces)[positions], names


def prepare(out, spec=None):
    if spec is None:
        spec = contract()
    dump(out / "contract.json", spec)
    origin, train, fit_end, start, end = spec["bounds"]
    obs = read_observations(CERT / "r5.2", origin, end)
    t = obs.timestamp.to_numpy()
    first, ref, test = np.searchsorted(t, [train, fit_end, start])
    begin = perf_counter()
    parent = spec.get("checkpoint_parent")
    if parent and sha256(ROOT/parent/"contract.json") != spec["parent_contract_sha256"]:
        raise ValueError("The registered upstream training interval changed")
    if parent and any(sha256(ROOT/parent/name/"checkpoint.pt") != expected
                      for name,expected in spec.get("checkpoints_sha256",{}).items()):
        raise ValueError("A registered upstream checkpoint changed")
    logits = reuse_checkpoints(obs, t, first, ref, ROOT/parent) if parent else fit_upstream(obs, t, first, ref, out)
    print("TGN controls frozen", round(perf_counter()-begin, 1), flush=True)
    counter, _ = midas(obs, t, ref)
    directory = pd.read_csv(DIRECTORY, usecols=["user_id", "department"], dtype=str).set_index("user_id").department
    dept = department(obs, directory)
    tie = (obs.relation + ":" + obs.id).to_numpy()
    index, events, query, fields, order = prepare_adtg_observations(obs, t)
    prep = TypedPreprocessing(index, events, Settings(origin), cert_marks(index, events, fields))

    evidence = partial(temporal_context, prep, events, query, fields, order)

    recorded, timings = defaultdict(list), {}
    earlier, names = evidence(int(np.searchsorted(t, start-7*DAY)), test)
    for week in range(spec["weeks"]):
        epoch = start + 7*week*DAY
        a, cut, s, b = np.searchsorted(t, [epoch-7*DAY, epoch-3*DAY, epoch, epoch+7*DAY])
        began = perf_counter()
        upcoming, schema = evidence(s, b)
        if names != schema:
            raise ValueError("Weekly feature schema changed")
        pos = np.argsort(order[a:b]) + a
        block = {"time": t[a:b], "relation": events[1][pos], "source": query.user[pos], "target": query.computer[pos],
                 "tgn": logits["r_tgn"][a-ref:b-ref], "X": np.concatenate((earlier, upcoming)),
                 "names": names, "relations": index.names, "cut": int(cut-a), "split": int(s-a), "tie": tie[s:b]}
        np.testing.assert_array_equal(np.asarray(index.names)[block["relation"]], obs.relation.iloc[a:b].to_numpy())
        evidence_seconds = perf_counter()-began
        scores, costs = score_finalists(block)
        began = perf_counter()
        graph, _ = profile_scores(block, spec["profiles"], spec["seed"])
        np.testing.assert_array_equal(graph["neighbor"], scores["neighbor"])
        both = .5 * (graph["source"] + graph["target"])
        value = rank_all({"neighbor": scores["neighbor"], "department": dept[s:b]}, both, t[s:b]//DAY, tie[s:b])
        lane, _ = review(scores["neighbor"], {"marginal": graph["profile_frequency"], "marks": marked_lane(block)}, t[s:b], tie[s:b])
        value.update({"neighbor_marginal": lane["marginal-10"], "neighbor_marks": lane["marks-10"],
                      "midas": counter[s-ref:b-ref], "r_off": logits["plain_tgn"][s-ref:b-ref]})
        for key in ("tgn", "relation_tgn", "context", "temporal", "context_temporal"):
            value[key] = scores[key]
        if parent:
            gates, gate_counts = gated_reserves(scores["neighbor"], graph["source"], graph["target"], t[s:b], tie[s:b])
            value.update(gates)
            costs["nominations"] = gate_counts
        if spec["endpoint_seeds"]:
            from m2_validator_endpoint_review import study as endpoint_review
            for seed in spec["endpoint_seeds"]:
                ranks, _ = endpoint_review(block, seed, scores["neighbor"])
                if seed == spec["seed"]:
                    np.testing.assert_array_equal(ranks["any-10"], value["neighbor_graph"])
                    np.testing.assert_array_equal(ranks["marginal-10"], value["neighbor_marginal"])
                for head in ("any-10", "same-10", "cross-10", "future-10", "marginal-10"):
                    value[f"{head}-seed{seed}"] = ranks[head]
        for key, values in value.items():
            recorded[key].append(values)
        earlier = upcoming
        timings[str(week)] = {"evidence_seconds": evidence_seconds, "graph_and_review_seconds": perf_counter()-began, **costs}
        print("week", week+1, "frozen", b-s, "rows", flush=True)
    packed = {k: np.concatenate(v) for k, v in recorded.items()}
    if any(len(v) != len(t)-test or not np.isfinite(v).all() for v in packed.values()):
        raise ValueError("Incomplete frozen scores")
    np.savez_compressed(out / "scores.npz", **packed)
    dump(out / "freeze.json", {"contract_sha256": sha256(out / "contract.json"), "scores_sha256": sha256(out / "scores.npz"),
         "rows": len(t)-int(test), "cut_rows": [0, int(first), int(ref), int(test), len(t)], "week_cost": timings})


def evaluate(out):
    spec = json.loads((out / "contract.json").read_text())
    freeze = json.loads((out / "freeze.json").read_text())
    if sha256(out / "scores.npz") != freeze["scores_sha256"] or sha256(out / "contract.json") != freeze["contract_sha256"]:
        raise ValueError("Frozen earlier-period evidence changed")
    start, end = spec["bounds"][-2:]
    obs = read_observations(CERT / "r5.2", start, end)
    if len(obs) != freeze["rows"]:
        raise ValueError("Rebuilt scoring rows differ")
    answers = read_answers(CERT / "answers", start, end, obs)
    keys = obs.reset_index(names="row").set_index(["relation", "id"])
    joined = answers.join(keys[["row"]], on=["relation", "id"], validate="many_to_one")
    members = defaultdict(set)
    for row, case in joined[["row", "case_id"]].itertuples(index=False, name=None):
        members[row].add(case)
    y = np.zeros(len(obs), bool)
    y[joined.row.to_numpy()] = True
    days, tie = obs.timestamp.to_numpy()//DAY, (obs.relation+":"+obs.id).to_numpy()
    rel = obs.relation.to_numpy()
    results = {}
    with np.load(out / "scores.npz") as arms:
        for name, values in arms.items():
            chosen = selected_queue(values, days, tie, spec["budget"])
            if len(chosen) != spec["weeks"]*7*spec["budget"]:
                raise ValueError("Daily workload changed")
            def measure(mask):
                return metric_slice(mask, values, y, members, chosen)
            results[name] = {"overall": measure(np.ones(len(y), bool)), "by_relation": {r: measure(rel==r) for r in np.unique(rel)},
                             "weeks": [measure((days-start//DAY)//7 == i) for i in range(spec["weeks"])]}
    dump(out / "results.json", results)
    for name, scores in results.items():
        v = scores["overall"]
        print(name, v["case_hits"], v["event_hits"], round(v["average_precision"], 4), flush=True)


def confirmation(out, action):
    registered = out / "suite.json"
    if action.endswith("-freeze"):
        specs = {pair: contract(pair) for pair in PAIRS}
        previous = [tuple(v["validation"]) for v in intervals().values()]
        previous += [(v["validation"][0]//DAY*DAY-21*DAY, v["validation"][0]//DAY*DAY) for v in intervals().values()]
        previous.append(tuple(contract()["bounds"][-2:]))
        if action == "reserve-freeze":
            previous.extend(s["bounds"][-2:] for s in specs.values())
            sources = [ROOT/"runs/m2-validator-earlier-period-v1",
                       ROOT/"runs/m2-validator-endpoint-confirmation-v1/august",
                       ROOT/"runs/m2-validator-endpoint-confirmation-v1/october"]
            for pair, source in zip(PAIRS, sources, strict=True):
                spec = specs[pair]
                old = json.loads((source/"contract.json").read_text())
                end = spec["bounds"][-2]
                checkpoints = {name:sha256(source/name/"checkpoint.pt") for name in ("r_tgn","plain_tgn")}
                spec.update(bounds=[*old["bounds"][:3], end-14*DAY, end], endpoint_seeds=[],
                    checkpoint_parent=str(source.relative_to(ROOT)), parent_contract_sha256=sha256(source/"contract.json"),
                    checkpoints_sha256=checkpoints,
                    selection="Two complete weeks before each prior locked 14-day period",
                    reservations={"maximum":10,"both":"both endpoint tails at most 10/N",
                                  "either":"at least one endpoint tail at most 5/N","N":"eligible rows on the source date",
                                  "control":"ungated graph with the same number of daily nominations"})
        periods = [(s["bounds"][-2], s["bounds"][-1]) for s in specs.values()]
        if any(a < d and c < b for a,b in periods for c,d in previous):
            raise ValueError("Confirmation dates overlap an earlier scored period")
        if registered.exists() and json.loads(registered.read_text()) != specs:
            raise ValueError("Registered confirmation has changed")
        dump(registered, specs)
        for pair, spec in specs.items():
            dest = out / pair
            if dest.exists():
                prior = json.loads((dest/"freeze.json").read_text())
                if sha256(dest/"scores.npz") != prior["scores_sha256"]:
                    raise ValueError("Previously frozen confirmation fold changed")
                continue
            with TemporaryDirectory(dir=out) as scratch:
                stage = Path(scratch) / "frozen"
                stage.mkdir()
                prepare(stage, spec)
                stage.rename(dest)
            print(pair, "confirmation frozen", flush=True)
        dump(out/"freeze.json", {"suite_sha256":sha256(registered),
             "folds":{p:sha256(out/p/"freeze.json") for p in PAIRS}})
    else:
        frozen = json.loads((out/"freeze.json").read_text())
        if sha256(registered) != frozen["suite_sha256"] or any(
                sha256(out/p/"freeze.json") != digest for p,digest in frozen["folds"].items()):
            raise ValueError("Global confirmation freeze changed")
        for pair in PAIRS:
            evaluate(out/pair)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["freeze", "evaluate", "confirm-freeze", "confirm-evaluate", "reserve-freeze", "reserve-evaluate"])
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    require_run_path(args.output)
    if args.action.startswith(("confirm-", "reserve-")):
        args.output.mkdir(parents=True, exist_ok=True)
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        with threadpool_limits(1):
            confirmation(args.output, args.action)
    elif args.action == "freeze":
        if args.output.exists():
            raise FileExistsError(args.output)
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        with threadpool_limits(1), TemporaryDirectory(dir=args.output.parent) as temp:
            stage = Path(temp) / "frozen"
            stage.mkdir()
            prepare(stage)
            stage.rename(args.output)
    else:
        evaluate(args.output)
