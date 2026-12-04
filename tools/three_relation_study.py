"""Shared typed evidence, matched TGN training and Isolation Forest fitting."""

from copy import deepcopy
import time

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
import torch
from torch import nn

import file_context as replay
from file_context_baselines import dump
from file_context import ACTIONS, digest
import matched_r_training as model_code
from structural_negatives import most_recent_different, compare_to_oracle
from typed_evidence import EvidenceIndex, Query, SCOPES


EPOCHS = 10
TREES_PER_STAGE = 32
TREE_SAMPLE = 2048
SEED = model_code.SEED
BATCH = 16_384
R_WEIGHTS = {"plain_tgn": 0.0, "r_tgn": model_code.R_WEIGHT}
WORK = None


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


def save_training_state(file, model, optimizer, epoch, progress):
    staging = file.with_suffix(".tmp")
    torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "trace": progress}, staging)
    staging.replace(file)


def fit_tgn(method, output, work=None, *, n_actions=len(ACTIONS), validation_metric=None, network=None,
            ordinary_penalty=model_code.penalty, cross_penalty=model_code.penalty):
    genuine, plan, training, scoring, shape, (first, fit_stop, val_stop) = WORK if work is None else work
    weight = R_WEIGHTS[method]
    if network is None:
        torch.manual_seed(SEED)
        network = model_code.RelationTGN(genuine, n_actions)
    model = network
    initial = digest(*(v.detach().numpy() for v in model.state_dict().values()))
    optimizer = torch.optim.Adam(model.parameters(), lr=model_code.LEARNING_RATE)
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
