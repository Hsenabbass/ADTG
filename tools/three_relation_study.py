#!/usr/bin/env python3
"""Fit one Isolation Forest and a matched R-off/R-on TGN on every CERT target type."""

import argparse
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import multiprocessing
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from threadpoolctl import threadpool_limits
import torch
from torch import nn

import file_context as replay
from file_context_baselines import dump
from file_context_order import ACTIONS
import file_context_tgn as tgn
from file_context_matched_r import digest
import matched_r_training as model_code
from continue_r_on import save_training_state
from structural_negatives import most_recent_different, compare_to_oracle
from typed_evidence import EvidenceIndex, Query, SCOPES


EPOCHS = 10
DEFAULT_DAILY_BUDGET = 50
TREES_PER_STAGE = 32
TREE_SAMPLE = 2048
SEED = model_code.SEED
BATCH = 16_384
R_WEIGHTS = {"plain_tgn": 0.0, "r_tgn": model_code.R_WEIGHT}
METHODS = ("isolation_forest", *R_WEIGHTS)
WORK = None


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def date(stamp):
    return datetime.fromtimestamp(int(stamp), timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def split(logs):
    times = np.sort(np.concatenate([x["time"].to_numpy() for x in logs.values()]))
    first = int(times[0] // replay.DAY + 7) * replay.DAY
    warmup = int(np.searchsorted(times, first))
    remaining = len(times) - warmup
    train_stop = int(times[warmup + (70 * remaining + 99) // 100 - 1]) + 1
    val_stop = int(times[warmup + (85 * remaining + 99) // 100 - 1]) + 1
    a, b = map(int, np.searchsorted(times, [train_stop, val_stop]))
    if not 0 < warmup < a < b < len(times):
        raise ValueError("Expected nonempty warmup, fit, validation and held-back periods")
    return (first, train_stop, val_stop), (warmup, a, b), len(times)


def focal_fields(index, events):
    time, relation, action, _, _, _ = events
    clock = time % replay.DAY
    marks = np.zeros((len(time), len(ACTIONS) + 2), dtype=np.float32)
    marks[np.arange(len(time)), action] = 1
    frame = index.logs["file"]
    file_rows = relation == index.names.index("file")
    for col, key in enumerate(("to_removable_media", "from_removable_media"), len(ACTIONS)):
        if not frame[key].isin(("True", "False")).all():
            raise ValueError(f"Unexpected media flag {key}")
        marks[file_rows, col] = frame[key].eq("True").to_numpy()
    fields = np.column_stack((np.sin(clock / replay.DAY * 2 * np.pi),
                              np.cos(clock / replay.DAY * 2 * np.pi),
                              (time // replay.DAY + 3) % 7 >= 5,
                              (clock < 8 * replay.HOUR) | (clock >= 18 * replay.HOUR)))
    return np.column_stack((fields.astype(np.float32), marks))


def examples(index, query, focal):
    histories = []
    for relation in index.relations.values():
        values = np.empty((len(query.time), len(relation.fields)), dtype=np.float32)
        for lo in range(0, len(values), BATCH):
            rows = slice(lo, lo + BATCH)
            values[rows] = relation.summarize(query.take(rows)).values
        histories.append(torch.from_numpy(values))
    return model_code.Examples(torch.from_numpy(focal), tuple(histories),
                               model_code.endpoint_matrix(index, query))


def mark_alternative(layer, query, marks, current, rng):
    """Find the first differing mark among 16 strictly earlier draws."""
    stop = np.searchsorted(layer.time, query.time, side="left")
    draws = (rng.random((len(stop), model_code.CONTEXT_ATTEMPTS)) * stop[:, None]).astype(np.int64)
    differs = (stop[:, None] > 0) & np.any(marks[draws] != current[:, None, :], axis=2)
    valid, chosen = model_code.first_valid(differs)
    selected = draws[np.arange(len(stop)), chosen]
    return np.where(valid, selected, -1)


def cross_alternative(index, source, query, eligible, rng, *, observe_matches=None, target_rows=None,
                      r_enabled=True):
    """Keep one admitted other-relation change, or advance only the shared random stream."""
    layer = index.relations[index.names[source]]
    choices = np.array([r for r in range(len(index.names)) if r != source])
    requested = rng.choice(choices, size=len(query.time))
    found = np.full(len(query.time), -1, dtype=np.int64)
    donor_user, donor_host = query.user.copy(), query.computer.copy()
    trials = model_code.CONTEXT_ATTEMPTS
    prefix_draws = rng.random((len(query.time), trials))
    alternate_first = rng.integers(0, 2, len(query.time)).astype(bool)[:, None]
    # Preserve the ordinary sampler's next draw when R is disabled.
    if not r_enabled:
        return found, donor_user, donor_host, requested
    stop = np.searchsorted(layer.time, query.time, side="left")
    prefix = (prefix_draws * stop[:, None]).astype(np.int64)
    prefix[stop == 0] = -1
    recent = [layer.recent(query, scope, trials // 2) for scope in SCOPES[:2]]
    candidates = np.column_stack((np.where(alternate_first, *recent),
                                  np.where(alternate_first, *reversed(recent)), prefix))
    safe = np.maximum(candidates, 0)
    users, hosts = layer.user[safe], layer.computer[safe]
    distinct = (candidates >= 0) & ((users != query.user[:, None]) | (hosts != query.computer[:, None]))
    node_types = getattr(index, 'node_types', None)
    if node_types is not None:
        distinct &= ((node_types[users] == node_types[query.user[:, None]]) &
                     (node_types[hosts] == node_types[query.computer[:, None]]))
    for other in choices:
        layer_r = index.relations[index.names[other]]
        rows = np.flatnonzero(eligible & (requested == other))
        if not len(rows):
            continue
        anchor = query.take(rows)
        volume = layer_r.activity(anchor)
        row, col = np.nonzero(distinct[rows] & (volume.sum(axis=1) > 0)[:, None])
        donors = Query(anchor.time[row], users[rows[row], col], hosts[rows[row], col])
        altered_volume = layer_r.activity(donors)
        matched = (np.floor(np.log2(1 + altered_volume)) == np.floor(np.log2(1 + volume[row]))).all(axis=1)
        matched_options = np.flatnonzero(matched)
        _, keep = np.unique(row[matched_options], return_index=True)
        first_options = matched_options[keep]
        if not len(first_options):
            continue
        positions = rows[row[first_options]]
        previous = donors.take(first_options)
        genuine_values = layer_r.summarize(query.take(positions)).values
        changes = np.any(genuine_values != layer_r.summarize(previous).values, axis=1)
        positions = positions[changes]
        found[positions] = other
        donor_user[positions], donor_host[positions] = previous.user[changes], previous.computer[changes]
        if observe_matches is not None and len(positions):
            pool = matched_options[np.isin(row[matched_options], row[first_options][changes])]
            observe_matches(source, other, target_rows[rows[row[pool]]], col[pool], donors.take(pool))
    return found, donor_user, donor_host, requested


def make_plan(index, events, query, fields, first, stop, *, observe_matches=None, r_enabled=True):
    rng = np.random.default_rng(SEED)
    fit = query.take(slice(first, stop))
    source_ids = events[1][first:stop]
    marks = fields[:, 4:]
    alt_fields = fields[first:stop].copy()
    user, host = fit.user.copy(), fit.computer.copy()
    donor_u, donor_h = user.copy(), host.copy()
    cross = np.full(len(user), -1, dtype=np.int64)
    valid = np.zeros(len(user), dtype=bool)
    audit = {}
    for source, (name, layer) in enumerate(index.relations.items()):
        rows = np.flatnonzero(source_ids == source)
        q = fit.take(rows)
        source_marks = marks[events[1] == source]
        current = marks[first + rows]
        if not np.array_equal(layer.time, events[0][events[1] == source]):
            raise ValueError(f"Mark order differs from the observed source order for {name}")
        donor = [most_recent_different(layer, q, side) for side in (0, 1)]
        checks = compare_to_oracle(layer, q, donor, SEED, max_queries=16)
        choose_other_anchor = (donor[0] < 0) | ((donor[1] >= 0) & (rng.integers(0, 2, len(rows)) == 1))
        structural = np.where(choose_other_anchor, donor[1], donor[0])
        # A differing mark is feasible if a different signature was observed before the cutoff.
        signatures, codes = np.unique(source_marks, axis=0, return_inverse=True)
        first_signature = np.full(len(signatures), np.iinfo(np.int64).max, dtype=np.int64)
        np.minimum.at(first_signature, codes, np.arange(len(codes)))
        by_first = np.argsort(first_signature)
        first_different = np.where(np.all(current == signatures[by_first[0]], axis=1),
                                   first_signature[by_first[1]] if len(by_first) > 1 else -1,
                                   first_signature[by_first[0]])
        safe = np.maximum(first_different, 0)
        exact_mark = (first_different >= 0) & (layer.time[safe] < q.time)
        prefer_structural = rng.integers(0, 2, len(rows)).astype(bool)
        use_s = (structural >= 0) & (prefer_structural | ~exact_mark)
        use_c = exact_mark & ~use_s
        user[rows[use_s]] = layer.user[structural[use_s]]
        host[rows[use_s]] = layer.computer[structural[use_s]]
        valid[rows] = use_s | use_c
        assigned = np.zeros(len(index.names), dtype=np.int64)
        for lo in range(0, len(rows), BATCH):
            k = slice(lo, lo + BATCH)
            these = rows[k]
            alternative = mark_alternative(layer, q.take(k), source_marks, current[k], rng)
            selected = np.where(alternative >= 0, alternative, first_different[k])
            alt_fields[these[use_c[k]], 4:] = source_marks[selected[use_c[k]]]
            relation, u, v, requested = cross_alternative(
                index, source, q.take(k), valid[these], rng,
                observe_matches=observe_matches, target_rows=these, r_enabled=r_enabled,
            )
            cross[these], donor_u[these], donor_h[these] = relation, u, v
            if r_enabled:
                assigned += np.bincount(requested, minlength=len(index.names))
        if (np.any(q.time[use_s] <= layer.time[structural[use_s]])
                or not np.all((user[rows[use_s]] != q.user[use_s])
                              ^ (host[rows[use_s]] != q.computer[use_s]))):
            raise ValueError(f"Invalid structural contrast for {name}")
        audit[name] = {
            "targets": len(rows), "structural": int(use_s.sum()), "marks": int(use_c.sum()),
            "unavailable": int((~(use_s | use_c)).sum()), "oracle_checks": checks,
            "r_assigned": dict(zip(index.names, map(int, assigned), strict=True)),
            "r_accepted": {n: int((cross[rows] == j).sum()) for j, n in enumerate(index.names)},
        }
        print(f"Prepared contrasts for {name}: {len(rows):,} focal events", flush=True)

    if np.any((cross == source_ids) | ((cross >= 0) & ~valid)):
        raise ValueError("R must modify only a non-focal relation on an ordinary target")
    ordinary = examples(index, Query(fit.time, user, host), alt_fields)
    if not r_enabled:
        return model_code.TrainingPlan(ordinary, valid, model_code.endpoint_matrix(index, fit),
                                       cross, (), audit)
    donor = Query(fit.time, donor_u, donor_h)
    replacement = []
    for r, layer in enumerate(index.relations.values()):
        here = np.flatnonzero(cross == r)
        features = np.zeros((len(fit.time), len(layer.fields)), dtype=np.float32)
        for lo in range(0, len(here), BATCH):
            rows = here[lo:lo + BATCH]
            features[rows] = layer.summarize(donor.take(rows)).values
        replacement.append(torch.from_numpy(features))
    return model_code.TrainingPlan(ordinary, valid, model_code.endpoint_matrix(index, donor),
                                   cross, tuple(replacement), audit)


def fit_forest(output):
    genuine, _, _, _, _, (first, fit_stop, val_stop) = WORK
    started = time.perf_counter()
    forest = IsolationForest(n_estimators=TREES_PER_STAGE, max_samples=TREE_SAMPLE,
                             random_state=SEED, warm_start=True, n_jobs=1)
    column_blocks = (genuine.clock_marks, *genuine.histories)
    training = np.column_stack([x[first:fit_stop].numpy() for x in column_blocks])
    trace = []
    for stage in range(1, EPOCHS + 1):
        begin = time.perf_counter()
        forest.set_params(n_estimators=stage * TREES_PER_STAGE)
        forest.fit(training)
        trace.append({"stage": stage, "trees": forest.n_estimators, "seconds": time.perf_counter() - begin})
        dump(output / "trace.json", trace)
        print(f"isolation_forest stage {stage}/{EPOCHS} completed in {trace[-1]['seconds']:.1f}s", flush=True)
    del training
    fit_seconds = time.perf_counter() - started
    begin = time.perf_counter()
    checkpoint = output / "forest.joblib"
    joblib.dump(forest, checkpoint)
    validation = np.column_stack([x[fit_stop:val_stop].numpy() for x in column_blocks])
    scores = -forest.score_samples(validation)
    np.testing.assert_array_equal(scores, -joblib.load(checkpoint).score_samples(validation))
    return scores, {"trace": trace, "training_seconds": fit_seconds,
                    "score_replay_seconds": time.perf_counter() - begin, "checkpoint": checkpoint.name}


def fit_tgn(method, output, work=None, *, n_actions=len(ACTIONS), validation_metric=None, network=None,
            ordinary_penalty=model_code.penalty, cross_penalty=model_code.penalty):
    genuine, plan, training, scoring, shape, (first, fit_stop, val_stop) = WORK if work is None else work
    weight = R_WEIGHTS[method]
    if network is None:
        torch.manual_seed(SEED)
        network = model_code.RelationTGN(genuine, n_actions)
    model = network
    initial = digest(*(v.detach().numpy() for v in model.state_dict().values()))
    optimizer = torch.optim.Adam(model.parameters(), lr=tgn.LEARNING_RATE)
    trace = []
    selected_epoch = EPOCHS
    best_metric = -np.inf
    selected_scores = None

    def validation_scores(network):
        network.eval()
        state = torch.zeros(shape)
        for prefix in scoring[:2]:
            model_code.replay_path(network, state, prefix)
        return model_code.replay_path(network, state, scoring[2], genuine, fit_stop, val_stop)

    started = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        begin = time.perf_counter()
        model.train()
        state = torch.zeros(shape)
        model_code.replay_path(model, state, training[0])
        targets = ordinary_n = r_n = steps = ordinary_ordered = cross_ordered = 0
        ordinary_loss = r_loss = 0.0
        for block in training[1]:
            update, logits, ordinary, cross = model.process(block, state, genuine, first, plan, weight)
            a, n, ordered = ordinary_penalty(ordinary)
            b, m, aligned = cross_penalty(cross)
            if a is None and b is not None:
                raise ValueError("R changed optimizer-step eligibility")
            if a is not None:
                optimizer.zero_grad(set_to_none=True)
                loss = a if b is None else a + weight * b
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                steps += 1
                ordinary_loss += float(a.detach()) * n
            if b is not None:
                r_loss += float(b.detach()) * m
            with torch.no_grad():
                state.index_copy_(0, block.nodes, update)
            targets += sum(len(ids) for ids, _ in logits)
            ordinary_n += n
            r_n += m
            ordinary_ordered += ordered
            cross_ordered += aligned
        if (targets != fit_stop - first or ordinary_n != int(plan.ordinary_valid.sum())
                or r_n != (int((plan.r_relation >= 0).sum()) if weight else 0)):
            raise ValueError("An epoch used a different population from the frozen training plan")
        trace.append({"epoch": epoch, "targets": targets, "ordinary": ordinary_n, "cross": r_n,
                      "optimizer_steps": steps, "ordinary_ordered": ordinary_ordered,
                      "cross_ordered": cross_ordered, "ordinary_loss_sum": ordinary_loss,
                      "cross_loss_sum": r_loss, "seconds": time.perf_counter() - begin})
        if validation_metric is None:
            save_training_state(output / "checkpoint.pt", model, optimizer, epoch, trace)
        else:
            scores = validation_scores(model)
            value = float(validation_metric(scores))
            if not np.isfinite(value):
                raise ValueError("The validation checkpoint metric must be finite")
            trace[-1]["selection_metric"] = value
            if value > best_metric:
                best_metric, selected_epoch, selected_scores = value, epoch, scores
                save_training_state(output / "checkpoint.pt", model, optimizer, epoch, trace)
        dump(output / "trace.json", trace)
        print(f"{method} epoch {epoch}/{EPOCHS} completed in {trace[-1]['seconds']:.1f}s", flush=True)

    fit_seconds = time.perf_counter() - started
    begin = time.perf_counter()
    scores = validation_scores(model) if selected_scores is None else selected_scores
    restored = deepcopy(model) if type(model) is not model_code.RelationTGN else model_code.RelationTGN(genuine, n_actions)
    checkpoint = output / "checkpoint.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["epoch"] != selected_epoch or len(saved["trace"]) != selected_epoch:
        raise ValueError("Wrong epoch in the restored checkpoint")
    restored.load_state_dict(saved["model"])
    np.testing.assert_array_equal(scores, validation_scores(restored))
    return scores, {"trace": trace, "training_seconds": fit_seconds,
                    "score_replay_seconds": time.perf_counter() - begin, "checkpoint": checkpoint.name,
                    "initialization_sha256": initial, "r_weight": weight, "selected_epoch": selected_epoch}


def fit_method(method, output):
    output.mkdir()
    if method == "isolation_forest":
        scores, metrics = fit_forest(output)
    else:
        scores, metrics = fit_tgn(method, output)
    if not np.isfinite(scores).all():
        raise ValueError(f"Nonfinite scores in {method}")
    np.save(output / "scores.npy", scores, allow_pickle=False)
    metrics["score_sha256"] = hash_file(output / "scores.npy")
    metrics["checkpoint_sha256"] = hash_file(output / metrics["checkpoint"])
    metrics["score_reload_exact"] = True
    dump(output / "fit.json", metrics)
    return metrics


def prepare(data, output):
    began = time.perf_counter()
    source_root = data / "r5.2"
    logs = replay.load_sources(source_root)
    cutoffs, periods, total = split(logs)
    first, fit_stop, val_stop = periods
    admitted = {name: frame.loc[frame["time"] < cutoffs[-1]] for name, frame in logs.items()}
    del logs
    index = EvidenceIndex(admitted, ACTIONS)
    initial = model_code.observed_edges(index, ACTIONS, cutoffs[-1])
    events = (*initial[:-1], np.arange(val_stop, dtype=np.int64))
    times, relation, actions, users, nodes, rows = events
    if len(times) != val_stop:
        raise ValueError("All event types must contribute to the target population")
    query = Query(times, users, nodes - index.users)
    fields = focal_fields(index, events)
    counts = {}
    for name, (lo, hi) in {"warmup": (0, first), "fit": (first, fit_stop),
                           "validation": (fit_stop, val_stop)}.items():
        counts[name] = {"rows": hi - lo, "first_observation": date(times[lo]),
                        "last_observation": date(times[hi - 1]),
                        "by_relation": {n: int((relation[lo:hi] == j).sum())
                                        for j, n in enumerate(index.names)},
                        "by_action": {action: int((actions[lo:hi] == j).sum())
                                      for j, (_, action) in enumerate(ACTIONS)}}
        if min(counts[name]["by_action"].values()) == 0:
            raise ValueError(f"Missing observed action in the {name} period")
    counts["held_back"] = {"rows": total - val_stop, "starts_at_inclusive": date(cutoffs[-1])}
    print(f"Chronological split: {first:,} warmup, {fit_stop - first:,} fit, "
          f"{val_stop - fit_stop:,} validation, {total - val_stop:,} held back", flush=True)

    source_rows = np.empty_like(rows)
    raw_ids = np.empty(val_stop - fit_stop, dtype="<U64")
    for r, name in enumerate(index.names):
        mask = relation == r
        source_rows[mask] = np.arange(mask.sum())
        val = relation[fit_stop:] == r
        raw_ids[val] = index.relations[name].id[source_rows[fit_stop:][val]]
    if len(set(zip(relation[fit_stop:], raw_ids, strict=True))) != len(raw_ids):
        raise ValueError("Validation keys must be unique within each relation")
    np.savez_compressed(output / "validation-targets.npz", time=times[fit_stop:],
                        relation=relation[fit_stop:], action=actions[fit_stop:],
                        source_row=source_rows[fit_stop:], raw_id=raw_ids)

    genuine = examples(index, query, fields)
    print("Materialized genuine typed histories for all targets", flush=True)
    plan = make_plan(index, events, query, fields, first, fit_stop)
    shape = (index.users + index.hosts, len(index.names), model_code.HIDDEN)
    fit_rows = np.where(rows < first, -1, rows)
    validation_rows = np.where(rows < fit_stop, -1, rows)
    tape_args = (shape[0], shape[1], len(ACTIONS), first)
    training = model_code.tape((*events[:-1], fit_rows), (0, first, fit_stop), *tape_args, plan)
    print("Prepared causal training waves for both TGN arms", flush=True)
    scoring = model_code.tape((*events[:-1], validation_rows), (0, first, fit_stop, val_stop), *tape_args, None)
    sources = {name: hash_file(source_root / f"{name}.csv") for name in index.names}
    manifest = {
        "seed": SEED, "epochs": EPOCHS, "relations": list(index.names), "actions": ACTIONS,
        "cutoffs": cutoffs, "periods": counts, "training_uses_annotations": False,
        "daily_budget": DEFAULT_DAILY_BUDGET, "source_sha256": sources,
        "code_sha256": {Path(module.__file__).name: hash_file(Path(module.__file__))
                        for module in (replay, tgn, model_code)},
        "entry_point_sha256": hash_file(Path(__file__)),
        "validation_targets_sha256": hash_file(output / "validation-targets.npz"),
        "ordinary_sha256": digest(plan.ordinary.endpoints, plan.ordinary_valid, plan.ordinary.clock_marks.numpy()),
        "r_sha256": digest(plan.r_endpoints, plan.r_relation), "contrasts": plan.audit,
        "preparation_seconds": time.perf_counter() - began,
    }
    dump(output / "manifest.json", manifest)
    return (genuine, plan, training, scoring, shape, periods), manifest


def run(data, output):
    global WORK
    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        WORK, manifest = prepare(data, output)
        with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("fork")) as pool:
            futures = {method: pool.submit(fit_method, method, output / method) for method in METHODS}
            fits = {method: future.result() for method, future in futures.items()}

    plain, full = (fits[method] for method in R_WEIGHTS)
    if plain["initialization_sha256"] != full["initialization_sha256"]:
        raise ValueError("The two TGN arms started with different parameters")
    for a, b in zip(plain["trace"], full["trace"], strict=True):
        if any(a[k] != b[k] for k in ("targets", "ordinary", "optimizer_steps")):
            raise ValueError("The R objective changed the matched training schedule")
    dump(output / "fit.json", {"fits": fits, "manifest_sha256": hash_file(output / "manifest.json"),
                              "total_seconds": time.perf_counter() - started})
    print(f"All 3 fits and checkpoint reload checks complete in {time.perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
