"""Matched relation-separated TGN training on genuine causal evidence."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import file_context as replay
import file_context_tgn as tgn
from typed_evidence import FOCAL_NAMES, Query, SCOPES

SEED = tgn.SEED
R_WEIGHT = 0.5
CONTEXT_ATTEMPTS = 16
HIDDEN = tgn.MEMORY_SIZE
PAIR_CHUNK = 8_192


@dataclass
class Examples:
    clock_marks: torch.Tensor
    histories: tuple[torch.Tensor, ...]
    endpoints: np.ndarray

    def read(self, rows):
        return self.clock_marks[rows], tuple(values[rows] for values in self.histories)


@dataclass
class TrainingPlan:
    ordinary: Examples
    ordinary_valid: np.ndarray
    r_endpoints: np.ndarray
    r_relation: np.ndarray
    r_fields: tuple[torch.Tensor, ...]
    audit: dict


def endpoint_matrix(index, query):
    return np.column_stack((query.user, index.users + query.computer))


def materialize(index, query, focal):
    evidence = index.summarize(query)
    return Examples(torch.from_numpy(focal.copy()),
                    tuple(torch.from_numpy(block.values.copy()) for block in evidence.values()),
                    endpoint_matrix(index, query))


def select_predecessors(index, query, purpose, rng):
    """Sample genuine strictly earlier observed pairs from the endpoint or stream prefix."""
    reference = index.relations["file"]
    stop = np.searchsorted(reference.time, query.time, side="left")
    # Prefix donors keep the alternative useful for endpoints with a single known partner.
    random_rows = (rng.random((len(stop), CONTEXT_ATTEMPTS)) * stop[:, None]).astype(np.int64)
    random_rows[stop == 0] = -1
    if purpose == "mark":
        return random_rows
    both = [reference.recent(query, scope, CONTEXT_ATTEMPTS // 2) for scope in SCOPES[:2]]
    user_first = rng.integers(0, 2, len(stop)).astype(bool)
    local = [np.where(user_first[:, None], *both),
             np.where(user_first[:, None], *reversed(both))]
    return np.column_stack((*local, random_rows))


def first_valid(mask):
    return mask.any(axis=1), mask.argmax(axis=1)


def plan_training(index, query, genuine, start, stop, rng):
    """Create both contrast plans once, before either arm updates its weights."""
    fit = query.take(slice(start, stop))
    file = index.relations["file"]
    current = genuine.clock_marks.numpy()
    mark_columns = [FOCAL_NAMES.index(name)
                    for name in ("file_open", "to_removable_media", "from_removable_media")]
    base = current[start:stop].copy()
    ordinary_u, ordinary_v = fit.user.copy(), fit.computer.copy()
    ordinary_valid = np.zeros(len(fit.time), dtype=bool)
    use_structure = rng.integers(0, 2, len(fit.time)).astype(bool)
    r_relation = np.full(len(fit.time), -1, dtype=np.int64)
    chosen_user, chosen_host = fit.user.copy(), fit.computer.copy()
    r_choices = [n for n, source in enumerate(index.names) if source != "file"]
    if not r_choices:
        raise ValueError("R training requires another relation")
    r_kind = rng.choice(r_choices, len(fit.time))
    audit = {"ordinary_context": 0, "ordinary_structure": 0, "ordinary_unavailable": 0,
             "candidate_draws_per_scope": CONTEXT_ATTEMPTS // 2,
             "cross": {index.names[n]: {"assigned": int((r_kind == n).sum()),
                                        "supported": 0, "volume_matched": 0, "accepted": 0}
                       for n in r_choices}}
    for lo in range(0, len(fit.time), PAIR_CHUNK):
        hi = min(lo + PAIR_CHUNK, len(fit.time))
        ids = np.arange(lo, hi)
        f = fit.take(ids)
        alternatives = select_predecessors(index, f, "pair", rng)
        rows = np.maximum(alternatives, 0)
        options_u, options_v = file.user[rows], file.computer[rows]
        other_pair = (options_u != f.user[:, None]) | (options_v != f.computer[:, None])
        # A structural alternative changes exactly one endpoint and keeps the event type and clock.
        structural = (alternatives >= 0) & ((options_u != f.user[:, None]) ^ (options_v != f.computer[:, None]))
        valid_s, first_s = first_valid(structural)
        nr = np.arange(len(ids))
        mark_rows = np.maximum(select_predecessors(index, f, "mark", rng), 0)
        mark_changed = np.any(current[mark_rows][:, :, mark_columns]
                              != base[ids][:, None, mark_columns], axis=2)
        prior_marks = file.time[mark_rows] < f.time[:, None]
        valid_c, first_c = first_valid(mark_changed & prior_marks)
        use_s = valid_s & (use_structure[ids] | ~valid_c)
        use_c = valid_c & ~use_s
        ordinary_valid[ids] = use_s | use_c
        ordinary_u[ids[use_s]] = options_u[nr, first_s][use_s]
        ordinary_v[ids[use_s]] = options_v[nr, first_s][use_s]
        base[np.ix_(ids[use_c], mark_columns)] = current[mark_rows[nr, first_c][use_c]][:, mark_columns]
        audit["ordinary_context"] += int(use_c.sum())
        audit["ordinary_structure"] += int(use_s.sum())
        audit["ordinary_unavailable"] += int((~(use_c | use_s)).sum())

        for rel in r_choices:
            local = np.flatnonzero(r_kind[ids] == rel)
            if not len(local):
                continue
            relation = index.relations[index.names[rel]]
            focal = f.take(local)
            original = relation.activity(focal)
            supported = original.sum(axis=1) > 0
            item = audit["cross"][relation.relation]
            item["supported"] += int(supported.sum())
            available = supported & ordinary_valid[ids[local]]
            eligible = (alternatives[local] >= 0) & other_pair[local] & available[:, None]
            test_row, test_col = np.nonzero(eligible)
            q = Query(focal.time[test_row], options_u[local[test_row], test_col],
                      options_v[local[test_row], test_col])
            observed = relation.activity(q)
            match = (np.floor(np.log2(observed + 1)) == np.floor(np.log2(original[test_row] + 1))).all(axis=1)
            # The relation block must visibly change beyond the coarse matched prefix support.
            choices = test_row[match]
            _, chosen = np.unique(choices, return_index=True)
            chosen = np.flatnonzero(match)[chosen]
            item["volume_matched"] += int(len(chosen))
            if not len(chosen):
                continue
            base_rows = ids[local[test_row[chosen]]]
            donor_query = q.take(chosen)
            replacement = relation.summarize(donor_query).values
            genuine_fields = genuine.histories[rel][start + base_rows].numpy()
            visible = np.any(replacement != genuine_fields, axis=1)
            r_relation[base_rows[visible]] = rel
            chosen_user[base_rows[visible]] = donor_query.user[visible]
            chosen_host[base_rows[visible]] = donor_query.computer[visible]
            item["accepted"] += int(visible.sum())

    ordinary_query = Query(fit.time, ordinary_u, ordinary_v)
    ordinary = materialize(index, ordinary_query, base)
    donor = Query(fit.time, chosen_user, chosen_host)
    swaps = []
    for rel, relation in enumerate(index.relations.values()):
        original = genuine.histories[rel][start:stop].clone()
        selected = np.flatnonzero(r_relation == rel)
        if len(selected):
            original[selected] = torch.from_numpy(relation.summarize(donor.take(selected)).values.copy())
        swaps.append(original)
    return TrainingPlan(ordinary, ordinary_valid, endpoint_matrix(index, donor),
                        r_relation, tuple(swaps), audit)


@dataclass(frozen=True)
class TapeWave:
    virtual: torch.Tensor
    recipients: torch.Tensor
    inverse: torch.Tensor
    counts: torch.Tensor
    age: torch.Tensor
    action: torch.Tensor
    targets: torch.Tensor
    endpoints: torch.Tensor
    ordinary: torch.Tensor | None
    donors: torch.Tensor | None


@dataclass(frozen=True)
class TapeBlock:
    nodes: torch.Tensor
    waves: list[TapeWave]


def observed_edges(index, actions, stop_time):
    time, relation, code, user, host, file = [], [], [], [], [], []
    for source, history in index.relations.items():
        stop = int(np.searchsorted(history.time, stop_time))
        time.append(history.time[:stop])
        relation.append(np.full(stop, index.names.index(source), dtype=np.int64))
        mapping = {action: i for i, (kind, action) in enumerate(actions) if kind == source}
        code.append(index.logs[source]["activity"].iloc[:stop].map(mapping).to_numpy(dtype=np.int64))
        user.append(history.user[:stop])
        host.append(index.users + history.computer[:stop])
        file.append(np.arange(stop) if source == "file" else np.full(stop, -1, dtype=np.int64))
    timeline = np.concatenate(time)
    order = np.argsort(timeline, kind="stable")
    return (timeline[order],
            *(np.concatenate(values)[order] for values in (relation, code, user, host, file)))


def make_block(events, n_nodes, n_relations, n_actions, last, fit, plan, *, time_scale=1,
               alternate_r_endpoints=None, alternate_ordinary_endpoints=None):
    time, relation, action, source, host, target = events
    edges = np.column_stack((source, host))
    virtual = edges * n_relations + relation[:, None]
    all_nodes = edges.ravel()
    ordinary = donors = None
    if plan is not None:
        rows = target[target >= 0] - fit
        ordinary, donors = plan.ordinary.endpoints[rows], plan.r_endpoints[rows]
        alternate = (alternate_ordinary_endpoints, alternate_r_endpoints)
        # Include both arms' contrast reads in a shared wave schedule.
        dependencies = np.column_stack((ordinary, donors, *(endpoints[rows] for endpoints in alternate
                                                             if endpoints is not None)))
        all_nodes = np.r_[all_nodes, dependencies.ravel()]
    nodes = np.unique(all_nodes).astype(np.int64, copy=False)
    local = np.searchsorted(nodes, edges)
    if ordinary is not None:
        extra = np.zeros((len(time), dependencies.shape[1]), dtype=np.int64)
        extra[target >= 0] = np.searchsorted(nodes, dependencies)
    groups = np.r_[0, np.flatnonzero(np.diff(time)) + 1, len(time)]
    waves = np.empty(len(time), dtype=np.int64)
    elapsed = np.empty((len(time), 2), dtype=np.float32)
    levels = np.zeros(len(nodes), dtype=np.int64)
    for lo, hi in zip(groups[:-1], groups[1:], strict=True):
        touched = local[lo:hi].ravel()
        if plan is not None:
            touched = np.r_[touched, extra[lo:hi][target[lo:hi] >= 0].ravel()]
        level = int(levels[touched].max()) + 1
        waves[lo:hi] = level
        levels[touched] = level
        v = virtual[lo:hi]
        elapsed[lo:hi] = np.where(last[v] >= 0, (time[lo] - last[v]) / (replay.HOUR * time_scale), 0)
        last[v] = time[lo]

    virtual = local * n_relations + relation[:, None]
    order = np.argsort(waves, kind="stable")
    bounds = np.r_[0, np.flatnonzero(np.diff(waves[order])) + 1, len(order)]
    result = []
    action = np.eye(n_actions, dtype=np.float32)[action]
    for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
        ix = order[lo:hi]
        v = virtual[ix]
        recipients, inverse, count = np.unique(v.T.ravel(), return_inverse=True, return_counts=True)
        rows = target[ix]
        scoring = rows >= 0
        ordinary = donors = None
        if plan is not None:
            local_rows = rows[scoring] - fit
            ordinary = torch.from_numpy(np.searchsorted(nodes, plan.ordinary.endpoints[local_rows]))
            donors = torch.from_numpy(np.searchsorted(nodes, plan.r_endpoints[local_rows]))
        result.append(TapeWave(
            torch.from_numpy(v), torch.from_numpy(recipients), torch.from_numpy(inverse),
            torch.from_numpy(count.astype(np.float32)[:, None]), torch.from_numpy(elapsed[ix].T.ravel()[:, None]),
            torch.from_numpy(action[ix]), torch.from_numpy(rows[scoring]),
            torch.from_numpy(local[ix][scoring]), ordinary, donors,
        ))
    return TapeBlock(torch.from_numpy(nodes), result)


def tape(events, cuts, n_nodes, n_relations, n_actions, fit, plan, block_size=tgn.BLOCK_EDGES, *,
         alternate_r_endpoints=None, alternate_ordinary_endpoints=None):
    """Use independent timestamp waves and include synthetic read dependencies in the fit tape."""
    time = events[0]
    last = np.full(n_nodes * n_relations, -1, dtype=np.int64)
    periods = []
    for period, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:], strict=True)):
        blocks = []
        while lo < hi:
            stop = min(lo + block_size, hi)
            if stop < hi:
                stop = int(np.searchsorted(time, time[stop - 1], side="right"))
            blocks.append(make_block(
                tuple(v[lo:stop] for v in events), n_nodes, n_relations, n_actions, last, fit,
                plan if period == 1 else None,
                alternate_r_endpoints=alternate_r_endpoints if period == 1 else None,
                alternate_ordinary_endpoints=alternate_ordinary_endpoints if period == 1 else None,
            ))
            lo = stop
        periods.append(blocks)
    return periods


class RelationTGN(nn.Module):
    """Persistent 16-dimensional state per node and relation, with shared update weights."""

    def __init__(self, examples, n_actions):
        super().__init__()
        self.relations = len(examples.histories)
        self.clock = nn.Linear(1, tgn.TIME_SIZE)
        with torch.no_grad():
            self.clock.weight[:, 0] = torch.logspace(0, -4, tgn.TIME_SIZE)
            self.clock.bias.zero_()
        self.update = nn.GRUCell(2 * HIDDEN + tgn.TIME_SIZE + n_actions, HIDDEN)
        self.readout = nn.Sequential(nn.Linear(examples.clock_marks.shape[1] +
                                                sum(2 * HIDDEN + b.shape[1] for b in examples.histories), 24),
                                     nn.ReLU(), nn.Linear(24, 1))

    def relation_blocks(self, memory, endpoints, evidence):
        paired = memory.reshape(-1, self.relations, HIDDEN)[endpoints]
        return tuple(torch.cat((paired[:, :, r].flatten(start_dim=1), fields), dim=1)
                     for r, fields in enumerate(evidence))

    def compatibility(self, focal, blocks):
        return self.readout(torch.cat((focal, *blocks), dim=1)).squeeze(1)

    def ordinary_training_pair(self, positive, real_blocks, selected, altered, altered_blocks, wave):
        """Score the original ordinary contrast on its eligible rows."""
        return positive[selected], self.compatibility(altered, altered_blocks)

    def r_training_pair(self, focal, swapped, relation, original, positive):
        """Return the two training logits for one nonfocal replacement."""
        return positive, self.compatibility(focal, swapped)

    def process(self, block, state, genuine=None, fit=None, plan=None, weight=0.0):
        memory = state[block.nodes].reshape(-1, HIDDEN)
        logits, ordinary, cross = [], [], []
        for wave in block.waves:
            rows = wave.targets
            if genuine is not None and len(rows):
                focal, fields = genuine.read(rows)
                blocks = self.relation_blocks(memory, wave.endpoints, fields)
                value = self.compatibility(focal, blocks)
                logits.append((rows, value))
                if plan is not None:
                    relative = rows.numpy() - fit
                    ok = np.flatnonzero(plan.ordinary_valid[relative])
                    if len(ok):
                        altered, fields = plan.ordinary.read(relative[ok])
                        negative_blocks = self.relation_blocks(memory, wave.ordinary[ok], fields)
                        ordinary.append(self.ordinary_training_pair(value, blocks, ok, altered, negative_blocks, wave))
                    if weight:
                        for rel, replacement in enumerate(plan.r_fields):
                            match = np.flatnonzero(plan.r_relation[relative] == rel)
                            if len(match):
                                records = [b[match] for b in blocks]
                                alternate = memory.reshape(-1, self.relations, HIDDEN)[wave.donors[match], rel]
                                original = records[rel]
                                records[rel] = torch.cat((alternate.flatten(start_dim=1),
                                                          replacement[relative[match]]), dim=1)
                                cross.append(self.r_training_pair(focal[match], records, rel, original, value[match]))
            source, dest = memory[wave.virtual[:, 0]], memory[wave.virtual[:, 1]]
            msg = torch.cat((torch.cat((source, dest)), torch.cat((dest, source)),
                             self.clock(wave.age).cos(), wave.action.repeat(2, 1)), dim=1)
            aggregated = msg.new_zeros((len(wave.recipients), msg.shape[1]))
            averaged = aggregated.index_add(0, wave.inverse, msg) / wave.counts
            updated = self.update(averaged, memory[wave.recipients])
            memory = memory.index_copy(0, wave.recipients, updated)
        return memory.reshape(-1, self.relations, HIDDEN), logits, ordinary, cross


def penalty(pairs):
    if not pairs:
        return None, 0, 0
    pos, neg = (torch.cat(x) for x in zip(*pairs, strict=True))
    return (F.softplus(-pos) + F.softplus(neg)).mean(), len(pos), int((pos > neg).sum())


@torch.no_grad()
def replay_path(model, state, blocks, genuine=None, first=0, stop=0):
    scores = np.full(stop - first, np.nan, dtype=np.float64)
    for block in blocks:
        state_new, logits, _, _ = model.process(block, state, genuine)
        for rows, value in logits:
            offset = rows.numpy() - first
            if (np.any(offset < 0) or np.any(offset >= len(scores)) or np.any(np.isfinite(scores[offset]))):
                raise ValueError("Scoring rows differ from the declared period")
            scores[offset] = -value.numpy()
        state.index_copy_(0, block.nodes, state_new)
    if not np.isfinite(scores).all():
        raise ValueError("Some declared targets did not receive a score")
    return scores


def fit_arm(weight, shape, train_tape, score_tape, genuine, plan, fit, tune, val, stop,
            epochs, n_actions, on_epoch=None):
    torch.manual_seed(SEED)
    model = RelationTGN(genuine, n_actions)
    initial = {key: tensor.detach().clone() for key, tensor in model.state_dict().items()}
    optimizer = torch.optim.Adam(model.parameters(), lr=tgn.LEARNING_RATE)
    trace = []
    best = -np.inf
    for epoch in range(1, epochs + 1):
        started = perf_counter()
        model.train()
        state = torch.zeros(shape)
        replay_path(model, state, train_tape[0])
        totals = dict(targets=0, ordinary=0, cross=0, ordinary_ordered=0, cross_ordered=0,
                      ordinary_loss_sum=0.0, cross_loss_sum=0.0, optimizer_steps=0)
        for block in train_tape[1]:
            updated, logits, ordinary, cross = model.process(block, state, genuine, fit, plan, weight)
            a, n, order = penalty(ordinary)
            b, m, alignment = penalty(cross)
            loss = a if b is None else weight * b if a is None else a + weight * b
            if loss is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                totals["optimizer_steps"] += 1
            with torch.no_grad():
                state.index_copy_(0, block.nodes, updated)
            totals["targets"] += sum(len(rows) for rows, _ in logits)
            totals["ordinary"] += n
            totals["cross"] += m
            totals["ordinary_ordered"] += order
            totals["cross_ordered"] += alignment
            totals["ordinary_loss_sum"] += float(a.detach()) * n if n else 0.0
            totals["cross_loss_sum"] += float(b.detach()) * m if m else 0.0
        if totals["targets"] != tune - fit:
            raise ValueError("Training target coverage changed")
        model.eval()
        state = torch.zeros(shape)
        replay_path(model, state, score_tape[0])
        replay_path(model, state, score_tape[1])
        # Epochs are fixed for both arms. Any later checkpoint selection is evaluator-owned.
        tuning_scores = replay_path(model, state, score_tape[2], genuine, tune, val)
        totals["seconds"] = perf_counter() - started
        trace.append(totals)
        if on_epoch:
            on_epoch(epoch, totals)
    validation = replay_path(model, state, score_tape[3], genuine, val, stop)
    return initial, model, trace, tuning_scores, validation
