"""Fit a CERT TGN and its T/S/C core with one switch for auxiliary training and the R leaf."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits

import matched_r_training as tgn
import three_relation_study as study
from file_context import DAY, sha256
from file_context_baselines import dump
from file_context_order import ACTIONS
from m2_preprocessing import Settings, TypedPreprocessing
from m2_anchored_neighbor_graph import fit_anchored_validators
from m2_tscr_graph import MIN_ROWS, RelationValidator, core_inputs
from m2_shared_neighbor_graph import fit_shared_validators
from prepare_m1_splits import PAIRS, timestamp
from run_m1_baselines import load_fold
from run_m1_tgn import prepare_adtg_observations
from typed_evidence import SCOPES
from m2_study_inputs import FEATURE_BATCH, ROOT, cert_marks, focal_marks, read_manifest, require_run_path


class CompatibilityTGN(tgn.RelationTGN):
    """Ordinary shared readout plus a mark-to-history readout for each candidate donor relation."""

    def __init__(self, genuine, index, counts):
        super().__init__(genuine, len(ACTIONS))
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(genuine.clock_marks.shape[1] - 4 + 2*tgn.HIDDEN + h.shape[1], 24),
                          nn.ReLU(), nn.Linear(24, 1)) for h in genuine.histories
        ])
        self.known = [field_index(index, name, "known") for name in index.names]
        self.register_buffer("action_relations", torch.tensor([index.names.index(r) for r, _ in ACTIONS]))
        self.register_buffer("trained_pairs", torch.from_numpy(counts >= MIN_ROWS))
        self.read_r = False

    def head(self, focal, history, relation):
        return self.heads[relation](torch.cat((focal[:, 4:], history), dim=1)).squeeze(1)

    def r_training_pair(self, focal, swapped, relation, original, positive):
        return self.head(focal, original, relation), self.head(focal, swapped[relation], relation)

    def availability(self, focal, histories):
        relation = self.action_relations[focal[:, 4:4+len(ACTIONS)].argmax(dim=1)]
        prior = torch.stack([block[:, col] > 0 for block, col in zip(histories, self.known, strict=True)], dim=1)
        return self.trained_pairs[relation] & prior

    def compatibility(self, focal, blocks):
        if not self.read_r:
            return super().compatibility(focal, blocks)
        eligible = self.availability(focal, [b[:, 2*tgn.HIDDEN:] for b in blocks])
        logits = torch.stack([self.head(focal, block, i) for i, block in enumerate(blocks)], dim=1)
        lowest = logits.masked_fill(~eligible, torch.inf).amin(dim=1)
        return torch.where(eligible.any(dim=1), lowest, 0.)


def field_index(index, name, field):
    fields = index.relations[name].fields
    pair_scope = SCOPES[2]
    return next(i for i, item in enumerate(fields) if item.name == f"{name}/{pair_scope}/{field}")


def match_recency(plan, genuine, index, first, focal_types):
    """Require genuine pair history and the same log2 age bin in the already volume-matched donor."""
    counts = np.zeros((len(index.names), len(index.names)), dtype=int)
    for r, name in enumerate(index.names):
        rows = np.flatnonzero(plan.r_relation == r)
        elapsed = field_index(index, name, "elapsed")
        known = field_index(index, name, "known")
        original = genuine.histories[r][first + rows]
        donor = plan.r_fields[r][rows]
        same_age = (original[:, elapsed] / np.log(2)).floor() == (donor[:, elapsed] / np.log(2)).floor()
        keep = ((original[:, known] > 0) & (donor[:, known] > 0) & same_age).numpy()
        plan.r_relation[rows[~keep]] = -1
        counts[:, r] = np.bincount(focal_types[rows[keep]], minlength=len(index.names))
    return counts


def original_validators(prep, query, events, fields, times, boundaries, r_scores):
    fit_end, graph_start, calibration, validation = boundaries
    use_r = r_scores is not None
    timing = {i: [] for i in range(len(prep.names))}
    other = []
    for begin in range(fit_end, len(times), FEATURE_BATCH):
        sl = slice(begin, begin + FEATURE_BATCH)
        vectors, s, c = core_inputs(prep, query.take(sl), events[1][sl], focal_marks(fields[sl]))
        for i, matrix in vectors.items():
            timing[i].append(matrix)
        other.append(np.column_stack((s, c)))
    other = np.concatenate(other)
    if use_r:
        other = np.column_stack((other, r_scores))
    rel = events[1][fit_end:]
    priorities = np.zeros((len(times)-validation, 3))
    models = {}
    for i, name in enumerate(prep.names):
        which = rel == i
        t = times[fit_end:][which]
        cuts = t.searchsorted(times[[graph_start, calibration, validation]])
        if min(np.diff(np.r_[0, cuts])) < MIN_ROWS:
            continue
        vectors = np.concatenate(timing[i])
        model = RelationValidator(vectors, other[which], t, *cuts)
        models[name] = model
        after = slice(cuts[-1], None)
        arms = model.score(vectors[after], other[which][after], t[after])
        priorities[events[1][validation:] == i] = np.column_stack(arms)

    arrays = dict(core=priorities[:, 0], priority=priorities[:, 1])
    if use_r:
        arrays["independent_r"] = priorities[:, 2]
        arrays["r_cue"] = r_scores[validation-fit_end:]
    return models, arrays


def run(stage, pair, use_r, *, shared_neighbors=False, anchored=False):
    data = ROOT / "local_data/m1-development-v1"
    records, manifest_hash = read_manifest(data)
    record = records[pair]
    observed, times, first, validation = load_fold(data, record)
    start = timestamp(record["validation"]["start_inclusive"])
    fit_end, graph_start, calibration = times.searchsorted(start - DAY * np.array([7, 4, 2]))
    if not 0 < first < fit_end < graph_start < calibration < validation < len(times):
        raise ValueError("Fold cannot supply the training, reference and scoring periods")

    index, events, query, fields, order = prepare_adtg_observations(observed, times)
    genuine = study.examples(index, query, fields)
    plan = study.make_plan(index, events, query, fields, first, fit_end)
    counts = match_recency(plan, genuine, index, first, events[1][first:fit_end])
    shape = index.users + index.hosts, len(index.names), tgn.HIDDEN
    args = (*shape[:2], len(ACTIONS), first)
    rows = events[-1]
    train = tgn.tape((*events[:-1], np.where(rows >= first, rows, -1)), (0, first, fit_end), *args, plan)
    scoring = tgn.tape((*events[:-1], np.where(rows >= fit_end, rows, -1)),
                       (0, first, fit_end, len(rows)), *args, None)
    work = genuine, plan, train, scoring, shape, (first, fit_end, len(rows))
    torch.manual_seed(study.SEED)
    network = CompatibilityTGN(genuine, index, counts)
    ordinary, fit = study.fit_tgn("r_tgn" if use_r else "plain_tgn", stage, work, network=network)
    r_scores = None
    if use_r:
        network.read_r = True
        state = torch.zeros(shape)
        for prefix in scoring[:2]:
            tgn.replay_path(network, state, prefix)
        r_scores = tgn.replay_path(network, state, scoring[2], genuine, fit_end, len(rows))
        supported = network.availability(*genuine.read(slice(fit_end, None))).any(dim=1).numpy()
        r_scores[~supported] = np.nan

    prep = TypedPreprocessing(index, events, Settings(timestamp(record["warmup"]["start_inclusive"])),
                              cert_marks(index, events, fields))
    boundaries = (fit_end, graph_start, calibration, validation)
    if shared_neighbors or anchored:
        fit_validator = fit_anchored_validators if anchored else fit_shared_validators
        models, arrays = fit_validator(
            prep, query, events[1], fields, lambda batch, q: focal_marks(batch), boundaries, use_r, r_scores)
    else:
        models, arrays = original_validators(prep, query, events, fields, times, boundaries, r_scores)
    permutation = np.argsort(order[validation:])
    arrays = {key: values[permutation] for key, values in arrays.items()}
    arrays["ordinary"] = ordinary[validation-fit_end:][permutation]
    joblib.dump(models, stage / "validator.joblib")
    np.savez_compressed(stage / "scores.npz", **arrays)
    candidate = "tscr-shared32-v1" if shared_neighbors else "tscr-v1"
    graph_details = models.contract(index.names) if anchored else {
        "core_edges": {n: m.graph.edges for n, m in models.items()},
        "r_parent": {n: m.graph.parent for n, m in models.items()},
        "trained_relations": list(models),
    }
    dump(stage / "contract.json", {"candidate": "anchored32-v1" if anchored else candidate, "use_r": use_r, "pair": pair,
         "manifest_sha256": manifest_hash, "relation_order": list(index.names), "accepted_swap_counts": counts.tolist(),
         "row_boundaries": list(map(int, (first, fit_end, graph_start, calibration, validation, len(times)))),
         "r_weight": fit["r_weight"], "initialization_sha256": fit["initialization_sha256"],
         **graph_details,
         "source_sha256": {f: sha256(Path(__file__).with_name(f)) for f in
                           ("run_m2_tscr.py", "m2_tscr_graph.py", "m2_shared_neighbor_graph.py", "m2_preprocessing.py", "m2_validator_arrival.py",
                            "m2_anchored_neighbor_graph.py", "matched_r_training.py", "three_relation_study.py", "typed_evidence.py")},
         "files": {f: sha256(stage / f) for f in
         ("scores.npz", "validator.joblib", "checkpoint.pt")}})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pair", required=True, choices=PAIRS)
    cli.add_argument("--use-r", action=argparse.BooleanOptionalAction, required=True)
    validators = cli.add_mutually_exclusive_group()
    validators.add_argument("--shared-neighbors", action="store_true", help="Use one joint T/C bank for every cue")
    validators.add_argument("--anchored", action="store_true", help="Export N-only, N-R and N-R-S together")
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    require_run_path(args.output)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with TemporaryDirectory(dir=args.output.parent) as temp, threadpool_limits(1):
        stage = Path(temp) / "candidate"
        stage.mkdir()
        run(stage, args.pair, args.use_r, shared_neighbors=args.shared_neighbors, anchored=args.anchored)
        stage.rename(args.output)
