"""Compare frozen synthetic margins on labeled and unlabeled held-later events in matched strata."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from file_context import DAY, sha256
from file_context_baselines import dump
from run_m1_baselines import read_export
from run_m2_preprocessing import read_manifest, require_run_path
from run_m2_training_objectives import DATA, read


def audit(probes, output):
    require_run_path(output)
    records, manifest = read_manifest(DATA)
    verified = []
    for path in probes:
        require_run_path(path)
        probe = read(path)
        arrays = path.with_suffix(".npz")
        if probe["manifest_sha256"] != manifest or probe.get("margin_sha256") != sha256(arrays):
            raise ValueError("Expected frozen full validation margin arrays")
        verified.append((probe, arrays))
    results = []
    for probe, arrays in verified:
        info = records[probe["fold"]]["validation"]
        observed = read_export(DATA, info["observations"], dtype={"id": str})
        answers = read_export(DATA, info["labels"], dtype=str)
        ids = ["relation", "id"]
        labels = observed.set_index(ids).index.isin(answers.set_index(ids).index)
        if len(observed) != probe["sample_rows"] or labels.sum() != info["labeled_events"]:
            raise ValueError("Held-later population differs from the recorded evaluation")
        days = observed.timestamp.to_numpy()//DAY
        relation = observed.relation.to_numpy()
        groups = {}
        with np.load(arrays, allow_pickle=False) as values:
            for name, column, kind in (("ordinary", "ordinary", "kind"), ("R", "r_margin", "donor"),
                                       ("R-conditional", "conditional_r", "donor")):
                margin = values[column]
                present = np.isfinite(margin)
                types = values[kind]
                # A small native stratum can have no unannotated comparators. Keep its coverage explicit.
                percentiles = np.full(len(margin), np.nan)
                table = pd.DataFrame(dict(day=days, relation=relation, kind=types))
                for indices in table.groupby(["day","relation","kind"], sort=False).indices.values():
                    pool = np.sort(margin[indices[present[indices] & ~labels[indices]]])
                    pos = indices[present[indices] & labels[indices]]
                    if len(pool) and len(pos):
                        lower = np.searchsorted(pool, margin[pos], side="left")
                        upper = np.searchsorted(pool, margin[pos], side="right")
                        percentiles[pos] = (lower+upper)/(2*len(pool))
                summary = groups[name] = {}
                for r in [*sorted(set(relation)), "overall"]:
                    use = np.ones(len(relation), dtype=bool) if r=="overall" else relation==r
                    ranks = percentiles[use & np.isfinite(percentiles)]
                    summary[r] = dict(labeled=int((use & labels).sum()), unannotated=int((use & ~labels).sum()),
                        labeled_eligible=int((use & labels & present).sum()),
                        unannotated_eligible=int((use & ~labels & present).sum()), matched=len(ranks),
                        mean_percentile=float(ranks.mean()) if len(ranks) else None,
                        median_percentile=float(np.median(ranks)) if len(ranks) else None)
        results.append(dict(fold=probe["fold"], arm=probe["arm"], score_sha256=probe["score_sha256"],
                            margin_sha256=probe["margin_sha256"], groups=groups))
    output.parent.mkdir(parents=True, exist_ok=True)
    dump(output, dict(results=results))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--probes", nargs="+", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    audit(**vars(p.parse_args()))
