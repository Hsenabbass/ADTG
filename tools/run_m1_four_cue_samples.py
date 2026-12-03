"""Fit the matched four-cue validator on a frozen native development sample."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits

import matched_r_training as tgn
import three_relation_study as study
from file_context import DAY, sha256
from file_context_baselines import dump, selected_queue
from file_context_order import ACTIONS
from m2_tscr_graph import MIN_ROWS, RelationValidator, core_inputs
from prepare_m1_splits import timestamp
from run_m2_tscr import CompatibilityTGN, field_index
from typed_evidence import Query

from m1_fixed_preprocessing import BATCH, adapter, fixed_features
from m1_native_samples import (
    CERT, SPEDIA, columns_digest, native_contract, new_sample, original_plan, read, require_sample, tapes,
)
from m2_study_inputs import require_run_path
import run_m1_spedia as spedia


def splits(sample):
    time = sample.events[0]
    if sample.dataset == "cert":
        start = timestamp(read(CERT / "manifest.json")["pairs"]["october"]["validation"]["start_inclusive"])
        fit, graph, calibration = np.searchsorted(time, start - DAY * np.array([7, 4, 2]))
    elif sample.dataset == "spedia":
        graph = sample.stop
        fit = np.searchsorted(time, time[graph - 12_000])
        calibration = np.searchsorted(time, time[(graph + sample.test) // 2])
    else:
        fit, graph, calibration = [np.searchsorted(time, time[sample.test - n])
                                   for n in (35_000, 20_000, 10_000)]
    assert sample.first < fit < graph < calibration < sample.test < sample.end
    for k in (fit, graph, calibration, sample.test):
        assert time[k - 1] < time[k]
    return tuple(map(int, (fit, graph, calibration)))


def recency_matched(sample, plan):
    n = len(sample.index.names)
    counts = np.zeros((n, n), dtype=np.int64)
    possible = np.zeros_like(counts)
    for r, name in enumerate(sample.index.names):
        offsets = np.flatnonzero(plan.r_relation == r)
        if not len(offsets):
            continue
        rows = sample.first + offsets
        anchor = sample.query.take(rows)
        borrowed = plan.r_endpoints[offsets]
        donor = Query(anchor.time, borrowed[:, 0], borrowed[:, 1] - sample.index.users)
        layer = sample.index.relations[name]
        age = field_index(sample.index, name, "elapsed")
        known = field_index(sample.index, name, "known")
        a, b = layer.summarize(anchor).values, layer.summarize(donor).values
        same_age = np.floor(a[:, age] / np.log(2)) == np.floor(b[:, age] / np.log(2))
        keep = (a[:, known] > 0) & (b[:, known] > 0) & same_age
        relation = sample.events[1][rows]
        possible[:, r] = np.bincount(relation, minlength=n)
        counts[:, r] = np.bincount(relation[keep], minlength=n)
        plan.r_relation[offsets[~keep]] = -1
    assert int(counts.sum()) == int((plan.r_relation >= 0).sum())
    assert np.all(counts.diagonal() == 0)
    return counts, possible


def checked_boundaries(sample, contract):
    stages = splits(sample)
    if [sample.first, *stages, sample.test, sample.end] != contract["fit_boundaries"]:
        raise ValueError(f"{sample.dataset} native sample stage boundaries changed")
    return stages


def checked_training_pairs(sample, plan, contract):
    counts, possible = recency_matched(sample, plan)
    if counts.tolist() != contract["accepted_r_by_relation"]:
        raise ValueError(f"{sample.dataset} matched R training population changed")
    return counts, possible


def check_columns(columns, contract):
    if columns_digest(columns) != contract["columns_sha256"]:
        raise ValueError("Fixed preprocessing columns changed")


def mark_mapping(sample):
    if sample.dataset == "cert":
        return 4, [sample.index.names.index(name) for name, _ in ACTIONS]
    if sample.dataset == "spedia":
        _, actions, _ = spedia.load_observations(SPEDIA)
        return 4, [sample.index.names.index(name) for name, _ in actions]
    return 2, list(range(sample.actions))


class FixedCompatibilityTGN(CompatibilityTGN):
    def __init__(self, genuine, sample, features, counts):
        tgn.RelationTGN.__init__(self, genuine, sample.actions)
        self.mark_first, relations = mark_mapping(sample)
        self.mark_last = sample.fields.shape[1]
        assert len(relations) == sample.actions
        mark_width = self.mark_last - self.mark_first
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(mark_width + 2*tgn.HIDDEN + h.shape[1], 24), nn.ReLU(), nn.Linear(24, 1))
            for h in genuine.histories
        ])
        self.known = [2 * features[str(name)].index(f"{name}/pair/log_last_age") + 1
                      for name in sample.index.names]
        self.register_buffer("action_relations", torch.tensor(relations))
        self.register_buffer("trained_pairs", torch.from_numpy(counts >= MIN_ROWS))
        self.read_r = False
        reference = sample.fields[:, self.mark_first:self.mark_first + len(relations)]
        np.testing.assert_array_equal(np.asarray(relations)[np.argmax(reference, axis=1)], sample.events[1])

    def head(self, focal, history, relation):
        return self.heads[relation](torch.cat((focal[:, self.mark_first:self.mark_last], history), dim=1)).squeeze(1)

    def availability(self, focal, histories):
        marks = focal[:, self.mark_first:self.mark_first + len(self.action_relations)]
        relation = self.action_relations[marks.argmax(dim=1)]
        prior = torch.stack([block[:, col] > 0 for block, col in zip(histories, self.known, strict=True)], dim=1)
        return self.trained_pairs[relation] & prior


def train_arm(name, model, work, sample, stage):
    stage.mkdir()
    raw, fit = study.fit_tgn("r_tgn" if name == "on" else "plain_tgn", stage, work,
                            n_actions=sample.actions, network=model)
    dump(stage / "fit.json", fit)
    print(sample.dataset, name, "TGN finished", flush=True)
    return raw, fit


def relation_cue(model, work, start, end):
    genuine, _, _, scoring, shape, _ = work
    model.read_r = True
    model.eval()
    state = torch.zeros(shape)
    for prefix in scoring[:2]:
        tgn.replay_path(model, state, prefix)
    result = tgn.replay_path(model, state, scoring[2], genuine, start, end)
    for lo in range(start, end, BATCH):
        hi = min(lo + BATCH, end)
        availability = model.availability(*genuine.read(np.arange(lo, hi))).any(dim=1).numpy()
        result[lo-start:hi-start][~availability] = np.nan
    model.read_r = False
    return result


def run_graph(sample, settings, r_scores, output):
    fit, graph_start, calibration = settings
    time, kinds = sample.events[:2]
    prep, mark_values = adapter(sample)
    timing = {i: [] for i in range(len(sample.index.names))}
    blocks = []
    for start in range(fit, sample.end, BATCH):
        section = slice(start, min(sample.end, start+BATCH))
        q = sample.query.take(section)
        per_relation, s, c = core_inputs(prep, q, kinds[section], mark_values(sample.fields[section], q))
        for i, batch in per_relation.items():
            timing[i].append(batch)
        blocks.append(np.column_stack((s, c)))
    fixed = np.concatenate(blocks)
    model_input = np.column_stack((fixed, r_scores))
    rel = kinds[fit:]
    count = sample.end - sample.test
    core = np.zeros(count)
    combined = np.zeros(count)
    independent = np.zeros(count)
    off_models, on_models, summary = {}, {}, {}
    applied = np.zeros(count, dtype=bool)
    for i, name in enumerate(sample.index.names):
        chosen = kinds[sample.test:] == i
        which = rel == i
        clocks = time[fit:][which]
        cuts = clocks.searchsorted(time[[graph_start, calibration, sample.test]])
        rows = np.diff(np.r_[0, cuts])
        info = {"reference_rows": rows.tolist(), "evaluation_rows": int(chosen.sum()),
                "raw_r_available": int(np.isfinite(r_scores[sample.test-fit:][chosen]).sum()),
                "r_priority_applied": 0, "parent": None, "core_edges": []}
        if np.min(rows) >= MIN_ROWS:
            vectors = np.concatenate(timing[i])
            off = RelationValidator(vectors, fixed[which], clocks, *cuts)
            on = RelationValidator(vectors, model_input[which], clocks, *cuts)
            after = slice(int(cuts[-1]), None)
            core[chosen], _, _ = off.score(vectors[after], fixed[which][after], clocks[after])
            same_core, combined[chosen], independent[chosen] = on.score(
                vectors[after], model_input[which][after], clocks[after])
            np.testing.assert_array_equal(core[chosen], same_core)
            assert off.graph.edges == on.graph.edges
            _, extra, _, mask = on.graph.statistics(on.cues(vectors[after], model_input[which][after]))
            applied[chosen] = np.isfinite(extra) & np.isin(mask, list(on.graph.extended_refs))
            info.update(r_priority_applied=int(applied[chosen].sum()), parent=on.graph.parent,
                        core_edges=off.graph.edges)
            off_models[str(name)], on_models[str(name)] = off, on
        summary[str(name)] = info
    np.testing.assert_array_equal(core[~applied], combined[~applied])
    np.testing.assert_array_equal(core[~applied], independent[~applied])
    joblib.dump(off_models, output / "off/validator.joblib")
    joblib.dump(on_models, output / "on/validator.joblib")
    return core, combined, independent, applied, summary


def export(sample, scores):
    out = np.empty_like(scores)
    out[sample.order[sample.test:] - sample.test] = scores
    return out


def metrics(sample, scores):
    result = sample.gold(scores)
    if sample.dataset == "spedia":
        frame, _, _ = spedia.load_observations(SPEDIA)
        test = frame.iloc[sample.test:]
        flags = spedia.labels_for(SPEDIA, test.id)
        queue = selected_queue(scores, test.time.to_numpy() // DAY, test.id.to_numpy(), 50)
        result.update(event_hits=int(flags[queue].sum()), alerts=len(queue))
    return result


def run(name, output):
    started = perf_counter()
    sample = new_sample(name)
    contract = native_contract(name)
    frozen = contract["sample"]
    require_sample(sample, frozen)
    fit, graph, cal = checked_boundaries(sample, contract)
    shortened = replace(sample, stop=fit, test=fit)
    print(name, "warmup/TGN fit/timing bank/graph/calibration/evaluation",
          [sample.first, fit-sample.first, graph-fit, cal-graph, sample.test-cal, sample.end-sample.test],
          flush=True)
    plan = original_plan(shortened)
    counts, possible = checked_training_pairs(shortened, plan, contract)
    print(name, "accepted", int(counts.sum()), "of", int(possible.sum()), "volume-matched proposals", flush=True)
    plan.ordinary.histories = ()
    plan.r_fields = ()
    sample.index.relations.clear()
    genuine, plan = fixed_features(shortened, plan, output)
    columns = read(output / "features.json")["columns"]
    check_columns(columns, contract)
    training, scores = tapes(shortened, plan)
    work = genuine, plan, training, scores[:2] + [scores[3]], sample.shape, (sample.first, fit, sample.end)
    torch.manual_seed(tgn.SEED)
    off = FixedCompatibilityTGN(genuine, sample, columns, counts)
    on = deepcopy(off)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {arm: pool.submit(train_arm, arm, net, work, sample, output / arm)
                for arm, net in (("off", off), ("on", on))}
        fits = {arm: job.result() for arm, job in jobs.items()}
    assert fits["off"][1]["initialization_sha256"] == fits["on"][1]["initialization_sha256"]
    for a, b in zip(fits["off"][1]["trace"], fits["on"][1]["trace"], strict=True):
        assert all(a[k] == b[k] for k in ("targets", "ordinary", "optimizer_steps"))
        assert a["cross"] == 0 and b["cross"] == int(counts.sum())
    r_scores = relation_cue(on, work, fit, sample.end)
    saved = torch.load(output / "on/checkpoint.pt", weights_only=True, map_location="cpu")["model"]
    on.load_state_dict(saved)
    np.testing.assert_array_equal(r_scores, relation_cue(on, work, fit, sample.end))
    del genuine, plan, training, scores, work
    core, priority, independent, applied, support = run_graph(sample, (fit, graph, cal), r_scores, output)
    indices = slice(sample.test - fit, None)
    candidates = {
        "four_cue_off": core, "four_cue_on": priority, "independent_r": independent,
        "matched_tgn_off": fits["off"][0][indices], "matched_tgn_on": fits["on"][0][indices],
    }
    for key, array in candidates.items():
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite final ranking for {key}")
    np.savez_compressed(output / "scores.npz", **{key: export(sample, score) for key, score in candidates.items()},
                         r_cue=export(sample, r_scores[indices]), r_applied=export(sample, applied))
    info = {"sample": frozen, "initialization_sha256": fits["off"][1]["initialization_sha256"],
            "fit_boundaries": (sample.first, fit, graph, cal, sample.test, sample.end),
            "phase_rows": (sample.first, fit-sample.first, graph-fit, cal-graph, sample.test-cal, sample.end-sample.test),
            "accepted_r_by_relation": counts.tolist(), "volume_matched_r_by_relation": possible.tolist(),
            "relation_order": list(sample.index.names),
            "raw_r_available_evaluation": int(np.isfinite(r_scores[indices]).sum()),
            "r_priority_applied_evaluation": int(applied.sum()),
            "relations": support, "seconds": perf_counter() - started,
            "scores_sha256": sha256(output / "scores.npz"),
            "checkpoints": {arm: sha256(output / arm / "checkpoint.pt") for arm in ("off", "on")}}
    dump(output / "contract.json", info)
    with np.load(output / "scores.npz", allow_pickle=False) as data:
        results = {key: metrics(sample, data[key]) for key in candidates}
    dump(output / "results.json", results)
    print(name, "all scores and metrics saved", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("cert", "spedia", "theia", "atlas"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    output = args.output
    require_run_path(output)
    output.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(1):
        run(args.dataset, output)
