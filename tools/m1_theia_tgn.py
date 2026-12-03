"""Run the ADTG relation-memory model on a shared node namespace."""

from types import SimpleNamespace
from time import perf_counter

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch import nn

from file_context_matched_r import digest
from file_context_tgn import BLOCK_EDGES, LEARNING_RATE
from matched_r_training import Examples, HIDDEN, R_WEIGHT, RelationTGN, TrainingPlan, make_block, penalty
from m1_theia_evidence import BATCH, MILLISECONDS, evidence_arrays, focal, query_at, relation_history
from run_m1_theia import SEED, THEIA_SPLIT
from three_relation_study import cross_alternative
from typed_evidence import Query


class GenuineExamples:
    def __init__(self, data, location, first):
        self.first = first
        self.clock_marks = torch.from_numpy(focal(data.time[first:], data.relation[first:], len(data.relation_names)))
        self.histories = tuple(torch.from_numpy(m) for m in evidence_arrays(location, len(data.relation_names)))

    def read(self, rows):
        local = rows - self.first
        return self.clock_marks[local], tuple(h[local] for h in self.histories)


def typed_structural(layer, query, types, anchor_side):
    """Find the most recent different partner with the original partner's type."""
    endpoints = layer.user, layer.computer
    anchor, partner = endpoints[anchor_side], endpoints[1 - anchor_side]
    q_ends = query.user, query.computer
    q_anchor, q_partner = q_ends[anchor_side], q_ends[1 - anchor_side]
    width = int(types.max()) + 1
    groups = anchor * width + types[partner]
    order = np.argsort(groups, kind='stable')
    groups, partner = groups[order], partner[order]
    stride = len(order) + 1
    keys = groups * stride + order
    q_groups = (q_anchor.astype(np.int64) * width + types[q_partner]) * stride
    first = np.searchsorted(keys, q_groups)
    cut = np.searchsorted(layer.time, query.time)
    position = np.searchsorted(keys, q_groups + cut) - 1
    run_start = np.r_[True, (groups[1:] != groups[:-1]) | (partner[1:] != partner[:-1])]
    previous = np.maximum.accumulate(np.where(run_start, np.arange(len(order)), 0)) - 1
    safe = np.maximum(position, 0)
    candidate = np.where(partner[safe] == q_partner, previous[safe], position)
    return np.where(candidate >= first, order[np.maximum(candidate, 0)], -1)


def prepare_plan(data, genuine, split):
    FIT, VALIDATION, _, _ = split.boundaries
    rng = np.random.default_rng(SEED)
    n = len(data.relation_names)
    layers = {name: relation_history(data, rel, VALIDATION) for rel, name in enumerate(data.relation_names)}
    index = SimpleNamespace(names=data.relation_names, relations=layers, node_types=data.node_types)
    query = query_at(data, FIT, VALIDATION)
    relations = data.relation[FIT:VALIDATION]
    ordinary_ends = np.column_stack((query.user, query.computer))
    r_ends = ordinary_ends.copy()
    r_relation = np.full(len(relations), -1, dtype=np.int8)
    valid = np.zeros(len(relations), dtype=bool)
    audit = {}
    for rel, (name, layer) in enumerate(layers.items()):
        rows = np.flatnonzero(relations == rel)
        q = query.take(rows)
        first, second = [typed_structural(layer, q, data.node_types, side) for side in (0, 1)]
        other = (first < 0) | ((second >= 0) & (rng.integers(0, 2, len(rows)) == 1))
        prior = np.where(other, second, first)
        admitted = prior >= 0
        selected = rows[admitted]
        ordinary_ends[selected] = np.column_stack((layer.user[prior[admitted]], layer.computer[prior[admitted]]))
        valid[selected] = True
        assigned = np.zeros(n, dtype=np.int64)
        for lo in range(0, len(rows), 4096):
            subset = rows[lo:lo + 4096]
            replacement, source, dest, requested = cross_alternative(index, rel, query.take(subset), valid[subset], rng)
            r_relation[subset] = replacement
            r_ends[subset] = np.column_stack((source, dest))
            assigned += np.bincount(requested, minlength=n)
        audit[name] = {'targets': len(rows), 'ordinary': int(admitted.sum()),
                       'requested': dict(zip(data.relation_names, map(int, assigned), strict=True)),
                       'accepted': {name: int((r_relation[rows] == i).sum()) for i, name in enumerate(layers)}}
        print(f'ADTG TGN plan: operation {name}, {len(rows):,} targets, '
              f'{valid[rows].sum():,} ordinary and {(r_relation[rows] >= 0).sum():,} R contrasts', flush=True)
    if not np.all((r_relation < 0) | (valid & (r_relation != relations))):
        raise ValueError('R selected a focal block or a row without an ordinary contrast')
    altered = Query(query.time, ordinary_ends[:, 0], ordinary_ends[:, 1])
    donor = Query(query.time, r_ends[:, 0], r_ends[:, 1])
    ordinary_values, r_values = [], []
    for rel, layer in enumerate(layers.values()):
        block = genuine.histories[rel][:(VALIDATION - FIT)].numpy().copy()
        for ids in np.array_split(np.flatnonzero(valid), len(valid) // BATCH + 1):
            if len(ids):
                block[ids] = layer.summarize(altered.take(ids)).values
        ordinary_values.append(torch.from_numpy(block))
        replacement = np.zeros_like(block)
        rows = np.flatnonzero(r_relation == rel)
        if len(rows):
            replacement[rows] = layer.summarize(donor.take(rows)).values
        r_values.append(torch.from_numpy(replacement))
    ordinary = Examples(genuine.clock_marks[:VALIDATION - FIT], tuple(ordinary_values), ordinary_ends)
    return TrainingPlan(ordinary, valid, r_ends, r_relation, tuple(r_values), audit)


def blocks(data, start, stop, first_target, last, plan=None):
    n = len(data.relation_names)
    lo = start
    while lo < stop:
        hi = min(lo + BLOCK_EDGES, stop)
        if hi < stop:
            hi = min(stop, int(np.searchsorted(data.time, data.time[hi - 1], side='right')))
        section = slice(lo, hi)
        rows = np.arange(lo, hi)
        rows[rows < first_target] = -1
        ev = (data.time[section], data.relation[section], data.relation[section],
              data.source[section], data.target[section], rows)
        yield make_block(ev, data.nodes, n, n, last, first_target, plan, time_scale=MILLISECONDS), hi
        lo = hi


@torch.no_grad()
def replay(model, data, state, last, start, stop, genuine=None):
    scores = np.full(stop - start, np.nan, dtype=np.float32) if genuine is not None else None
    previous = 0
    for b, hi in blocks(data, start, stop, start if genuine is not None else stop, last):
        updated, values, _, _ = model.process(b, state, genuine)
        state.index_copy_(0, b.nodes, updated)
        for rows, logits in values:
            scores[rows.numpy() - start] = -logits.numpy()
        if (hi - start) // 800_000 > previous:
            previous = (hi - start) // 800_000
            print(f'  ADTG TGN replay: {hi - start:,}/{stop - start:,}', flush=True)
    if scores is not None and not np.isfinite(scores).all():
        raise ValueError('Incomplete ADTG TGN score array')
    return scores


def fit_tgn(data, labels, arm, output, *, split=THEIA_SPLIT, evidence=None,
            network_factory=None, cross_penalty=penalty):
    FIT, VALIDATION, TEST, END = split.boundaries
    if labels is None and len(split.checkpoints) != 1:
        raise ValueError('Unlabeled validation requires a single fixed checkpoint')
    if network_factory is None:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    n = len(data.relation_names)
    shape = data.nodes, n, HIDDEN
    genuine = GenuineExamples(data, evidence if evidence is not None else output.parent / 'evidence', FIT)
    weight = R_WEIGHT if arm.endswith('-on') else 0.0
    plan = prepare_plan(data, genuine, split)
    swaps = int((plan.r_relation >= 0).sum())
    accepted = swaps if weight else 0
    total_ordinary = int(plan.ordinary_valid.sum())
    print(f'{arm}: {accepted:,} accepted R swaps, preparing fitting waves', flush=True)
    last = np.full(data.nodes * n, -1, dtype=np.int64)
    for a, b in zip((data.source[:FIT], data.target[:FIT]), (data.relation[:FIT],) * 2, strict=True):
        np.maximum.at(last, a * n + b, data.time[:FIT])
    training = [b for b, _ in blocks(data, FIT, VALIDATION, FIT, last, plan)]
    del last
    model = RelationTGN(genuine, n) if network_factory is None else network_factory(genuine, n)
    initial = digest(*(w.detach().numpy() for w in model.state_dict().values()))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    state = torch.zeros(shape)
    baseline_last = np.full(data.nodes * n, -1, dtype=np.int64)
    trace = []
    for epoch in range(1, split.epochs + 1):
        started = perf_counter()
        model.train()
        state.zero_()
        baseline_last.fill(-1)
        print(f'{arm}: epoch {epoch} warming up on {FIT:,} events', flush=True)
        replay(model, data, state, baseline_last, 0, FIT)
        count = ordinary_count = cross_count = steps = 0
        ordinary_loss = cross_loss = 0.0
        ordinary_ordered = cross_ordered = 0
        for b in training:
            updated, logits, ordinary, cross = model.process(b, state, genuine, FIT, plan, weight)
            loss, o, ordered = penalty(ordinary)
            extra, r, aligned = cross_penalty(cross)
            if network_factory is not None:
                ordinary_loss += float(loss.detach()) * o if loss is not None else 0.0
                cross_loss += float(extra.detach()) * r if extra is not None else 0.0
                ordinary_ordered += ordered
                cross_ordered += aligned
            if extra is not None:
                if loss is None:
                    raise ValueError('R changed the optimizer step eligibility')
                loss = loss + weight * extra
            if loss is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                steps += 1
            with torch.no_grad():
                state.index_copy_(0, b.nodes, updated)
            count += sum(len(rows) for rows, _ in logits)
            ordinary_count += o
            cross_count += r
        if (count, ordinary_count, cross_count) != (VALIDATION - FIT, total_ordinary, accepted):
            raise ValueError('Fit target counts differ from the frozen ADTG TGN plan')
        trace.append({'epoch': epoch, 'targets': count, 'ordinary': ordinary_count, 'r_swaps': cross_count,
                      'optimizer_steps': steps, 'fit_seconds': perf_counter() - started})
        if network_factory is not None:
            trace[-1].update(ordinary_loss_sum=ordinary_loss, cross_loss_sum=cross_loss,
                             ordinary_ordered=ordinary_ordered, cross_ordered=cross_ordered)
        print(f'{arm}: epoch {epoch} fit in {trace[-1]["fit_seconds"]:.1f}s', flush=True)
        if epoch in split.checkpoints:
            torch.save(model.state_dict(), output / f'epoch-{epoch}.pt')
    audit = plan.audit
    extra_info = {}
    if network_factory is not None:
        extra_info['plan_sha256'] = digest(plan.ordinary_valid, plan.ordinary.endpoints, plan.r_relation, plan.r_endpoints)
    del training, plan
    if network_factory is not None and labels is None:
        epoch, = split.checkpoints
        model.load_state_dict(torch.load(output / f'epoch-{epoch}.pt', weights_only=True))
        model.eval()
        state.zero_()
        baseline_last.fill(-1)
        replay(model, data, state, baseline_last, 0, VALIDATION)
        val_scores = replay(model, data, state, baseline_last, VALIDATION, TEST, genuine)
        test_scores = replay(model, data, state, baseline_last, TEST, END, genuine)
        return val_scores, test_scores, {
            'initialization_sha256': initial, 'selected_epoch': epoch, 'r_swaps': swaps if weight else None,
            'r_weight': weight, 'swap_by_relation': audit if weight else None, 'trace': trace, **extra_info,
        }
    best = -np.inf
    for epoch in split.checkpoints:
        print(f'{arm}: scoring full validation for epoch {epoch}', flush=True)
        model.load_state_dict(torch.load(output / f'epoch-{epoch}.pt', weights_only=True))
        model.eval()
        state.zero_()
        baseline_last.fill(-1)
        replay(model, data, state, baseline_last, 0, VALIDATION)
        scores = replay(model, data, state, baseline_last, VALIDATION, TEST, genuine)
        if labels is not None:
            value = float(roc_auc_score(labels, scores))
            trace[epoch - 1]['validation_auroc'] = value
            if value <= best:
                continue
            best = value
        selected_epoch, selected_scores = epoch, scores
        torch.save(state, output / 'test-boundary-state.pt')
        np.save(output / 'test-boundary-last.npy', baseline_last)
    del state
    state = torch.load(output / 'test-boundary-state.pt', weights_only=True, mmap=True)
    baseline_last = np.load(output / 'test-boundary-last.npy', allow_pickle=False)
    model.load_state_dict(torch.load(output / f'epoch-{selected_epoch}.pt', weights_only=True))
    print(f'{arm}: scoring full test with epoch {selected_epoch}', flush=True)
    test_scores = replay(model, data, state, baseline_last, TEST, END, genuine)
    (output / 'test-boundary-state.pt').unlink()
    (output / 'test-boundary-last.npy').unlink()
    return selected_scores, test_scores, {'initialization_sha256': initial, 'selected_epoch': selected_epoch,
                                         'r_swaps': swaps if weight else None, 'r_weight': weight,
                                         'swap_by_relation': audit if weight else None, 'trace': trace}
