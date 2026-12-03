"""Trace a bounded training prefix from observed CERT events into the recorded TGN."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from file_context import sha256
from file_context_baselines import dump
from file_context_order import ACTIONS
import matched_r_training as tgn
from m2_preprocessing import FAMILIES, Settings, TypedPreprocessing
from m2_tgn_forest_head import prepare_observations
from prepare_m1_splits import timestamp
from run_m1_baselines import load_fold
from run_m2_preprocessing import ROOT, cert_marks, focal_marks, read_manifest, require_run_path
import three_relation_study as study


def trace(output):
    require_run_path(output)
    output.mkdir(parents=True, exist_ok=False)
    data = ROOT / "local_data/m1-development-v1"
    records, manifest = read_manifest(data)
    fold = records["december"]
    observed, times, first, full_stop = load_fold(data, fold)
    stop = int(np.searchsorted(times, times[first + 6000 - 1], side="right"))
    end = int(np.searchsorted(times, times[stop + 2000 - 1], side="right"))
    index, events, query, fields, shape, _ = prepare_observations(observed.iloc[:end], times[:end], first, stop)
    genuine = study.examples(index, query, fields)
    plan = study.make_plan(index, events, query, fields, first, stop)
    role_change = genuine.endpoints[first:stop] != plan.ordinary.endpoints
    kinds = np.select([role_change[:, 0], role_change[:, 1]], ["source", "target"], default="mark")
    pipeline = TypedPreprocessing(index, events, Settings(timestamp(fold["warmup"]["start_inclusive"])),
                                 cert_marks(index, events, fields))
    chosen = []
    for r in range(len(index.names)):
        for kind in ("mark", "source", "target"):
            eligible = np.flatnonzero((events[1][first:stop] == r) & (kinds == kind)
                                      & (plan.r_relation >= 0) & plan.ordinary_valid)
            if len(eligible):
                chosen.append(first + eligible[len(eligible) // 2])
    rows = np.sort(chosen)
    schema, blocks = pipeline.summarize(query.take(rows), events[1][rows], focal_marks(fields[rows]))
    all_fields = {k: dict(zip(names, values.T, strict=True))
                  for k, names, values in zip(FAMILIES, schema, blocks, strict=True)}
    targets = np.where(np.isin(events[-1], rows), events[-1], -1)
    warm, fitting = tgn.tape((*events[:-1], targets), (0, first, stop), *shape[:2], len(ACTIONS), first, plan)
    checkpoint = ROOT / "runs/m1-tgn-v1/adtg-tgn-on/december/checkpoint.pt"
    model = tgn.RelationTGN(genuine, len(ACTIONS)).eval()
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu")["model"])
    state = torch.zeros(shape)
    traces = []
    with torch.no_grad():
        tgn.replay_path(model, state, warm)
        for block in fitting:
            for wave in block.waves:
                captured = []
                hook = model.readout.register_forward_pre_hook(lambda _model, args: captured.append(args[0]))
                try:
                    update, logits, ordinary, cross = model.process(
                        tgn.TapeBlock(block.nodes, [wave]), state, genuine, first, plan, 0.5)
                finally:
                    hook.remove()
                state.index_copy_(0, block.nodes, update)
                if not logits:
                    continue
                target, positive = logits[0]
                relative = target.numpy() - first
                negative_by_relation = iter(zip(captured[2:], cross, strict=True))
                for r, name in enumerate(index.names):
                    local = np.flatnonzero(plan.r_relation[relative] == r)
                    if not len(local):
                        continue
                    negative_input, (_, negative) = next(negative_by_relation)
                    widths = [2 * tgn.HIDDEN + history.shape[1] for history in genuine.histories]
                    offset = fields.shape[1] + sum(widths[:r])
                    for j, item in enumerate(local):
                        row = int(target[item])
                        i = int(np.searchsorted(rows, row))
                        layer = index.relations[name]
                        now = query.take([row])
                        prefix = layer.activity(now)[0]
                        strict = layer.time < now.time[0]
                        roles = (layer.user == now.user[0], layer.computer == now.computer[0])
                        manual = [int((strict & mask).sum()) for mask in (*roles, roles[0] & roles[1])]
                        np.testing.assert_array_equal(prefix, manual)
                        a, b = captured[0][item], negative_input[j]
                        np.testing.assert_array_equal(a[:fields.shape[1]], fields[row])
                        np.testing.assert_array_equal(a[offset+2*tgn.HIDDEN:offset+widths[r]],
                                                      layer.summarize(now).values[0])
                        assert torch.equal(a[:offset], b[:offset]) and torch.equal(a[offset+widths[r]:], b[offset+widths[r]:])
                        assert not torch.equal(a[offset:offset+widths[r]], b[offset:offset+widths[r]])
                        def feature(family, key):
                            x = all_fields[family][key][i]
                            return float(x) if np.isfinite(x) else None
                        focal_name = index.names[events[1][row]]
                        traces.append(dict(fit_offset=int(row-first), focal=focal_name,
                            action=ACTIONS[events[2][row]][1], ordinary=kinds[row-first], replaced=name,
                            strict_prefix_counts=manual, input_width=len(a),
                            changed_input_columns=int((a != b).sum()), r_memory_norm=float(a[offset:offset+2*tgn.HIDDEN].norm()),
                            raw_anomaly_score=-float(positive[item]), ordinary_anomaly_score=-float(ordinary[0][1][item]),
                            swapped_anomaly_score=-float(negative[j]),
                            prior_pair_log_age=feature("temporal", f"previous/{name}/pair/age"),
                            pair_action_surprisal=feature("context", f"{focal_name}/activity/pair/surprisal"),
                            same_component=feature("graph", "same_component"),
                            available_by_family={family: int(np.isfinite(values[i]).sum())
                                                 for family, values in zip(FAMILIES, blocks, strict=True)}))
    if sorted(x["fit_offset"] for x in traces) != (rows - first).tolist():
        raise ValueError("Trace missed a requested row")
    dump(output / "traces.json", dict(manifest_sha256=manifest, checkpoint_sha256=sha256(checkpoint),
         fit_rows=stop-first, full_fit_rows=full_stop-first, family_widths=list(map(len, schema)), records=traces))
    print(f"Verified {len(traces)} observed, ordinary and R readouts.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        trace(args.output)
