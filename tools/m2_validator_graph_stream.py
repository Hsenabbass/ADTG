"""Replay the graph review head with only the evidence available at each arrival."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from file_context import DAY, sha256
from file_context_baselines import dump
from m2_validator_graph_review import load_long, load_short
from m2_validator_neighbors import fit_coordinates, transform_coordinates
from m2_validator_periods import fixed_periods, later_periods
from m2_validator_transitions import fit_profile
from run_m2_preprocessing import ROOT, require_run_path


class RoleHistory:
    """Keep the current and preceding timestamp groups for each endpoint in one role."""

    def __init__(self):
        self.state = {}

    def observe(self, times, endpoints, profiles):
        previous = np.empty(len(times), dtype=int)
        age = np.empty(len(times), dtype=np.int64)
        for row, (timestamp, key, profile) in enumerate(zip(times, endpoints, profiles, strict=True)):
            time, key, profile = int(timestamp), int(key), int(profile)
            last = self.state.get(key)
            if last is None:
                before, earlier_time = -1, time
            elif time == last[0]:
                before, earlier_time = last[2:]
                if profile != last[1]:
                    profile = -2
            else:
                earlier_time, before = last[:2]
            self.state[key] = time, profile, before, earlier_time
            previous[row] = before
            age[row] = 0 if before == -1 else time - earlier_time
        return previous, age


class ProfileGraph:
    """A weekly frozen model with separate chronological state for each endpoint role."""

    def __init__(self, block, components=8, seed=42, encoding="mixture"):
        self.components = components
        if encoding not in ("mixture","centroid"):
            raise ValueError("Choose mixture or centroid profiles")
        self.encoding = encoding
        self.groups = len(block["relations"])
        if components < 1 or self.groups < 1:
            raise ValueError("Declare at least one relation and profile")
        self.columns = [i for i, n in enumerate(block["names"])
                        if n.partition(":")[0] in ("context", "temporal")]
        cut, split = block["cut"], int(block["split"])
        r, t = block["relation"][:split].astype(int), block["time"][:split]
        if not 0 < cut < split or np.any(np.diff(t) < 0) or t[cut-1] >= t[cut]:
            raise ValueError("Fit and calibration need ordered, disjoint reference intervals")
        x = block["X"][:split, self.columns]
        self.models = {}
        pooled = None
        for group in range(self.groups):
            fitting = x[:cut][r[:cut] == group]
            if len(fitting) < 128:
                if pooled is None:
                    pooled = self._fit(x[:cut], seed)
                self.models[group] = pooled
            else:
                self.models[group] = self._fit(fitting, seed)
        state = self._profiles(x, r)
        self.roles = [RoleHistory(), RoleHistory()]
        self.table = []
        self.calibration = []
        self.calibration_end = t[-1]
        self.last_time = t[-1]
        word = state % components
        counts = np.bincount(r[:cut]*components+word[:cut], minlength=self.groups*components)
        counts = counts.reshape(self.groups, components)
        self.occupied_profiles = np.count_nonzero(counts, axis=1)
        self.marginal = (counts + .5) / (counts.sum(axis=1, keepdims=True) + .5*components)
        for role, col in zip(self.roles, ("source", "target"), strict=True):
            p, age = role.observe(t, block[col][:split], state)
            address = self._address(r, p, age)
            contexts = self.groups * (self.groups*components+2) * 4
            table = np.bincount(address[:cut]*components+word[:cut], minlength=contexts*components)
            table = table.reshape(contexts, components)
            totals = table.sum(axis=1)
            self.table.append((table, totals))
            raw = self._surprise(table, totals, r[cut:], address[cut:], word[cut:])
            by_relation = {g: np.sort(raw[r[cut:] == g]) for g in np.unique(r[cut:])
                           if (r[cut:] == g).sum() >= 30}
            self.calibration.append((by_relation, np.sort(raw)))

    def _fit(self, x, seed):
        columns = fit_coordinates(x)
        coordinates = transform_coordinates(x, columns)
        # A single unsupported or constant reference profile carries no transition discrimination.
        distinct = set()
        for row in coordinates:
            distinct.add(row.tobytes())
            if len(distinct) == self.components:
                break
        components = len(distinct)
        model = None
        if components > 1:
            if self.encoding == "centroid":
                from sklearn.cluster import KMeans
                model = KMeans(n_clusters=components,n_init=1,random_state=seed).fit(coordinates)
            else:
                model = fit_profile(coordinates, components, seed)
        return columns, model

    def score_for_review(self, values, relation, time, source, target):
        """Return arrival priorities and where the fit observed competing profiles for this relation."""
        roles = self.score(values, relation, time, source, target)
        return roles.mean(axis=0), self.occupied_profiles[np.asarray(relation, dtype=np.intp)] >= 2

    def _profiles(self, x, r):
        state = np.empty(len(r), dtype=int)
        for group in np.unique(r):
            mask = r == group
            transform, model = self.models[group]
            points = transform_coordinates(x[mask], transform)
            state[mask] = group*self.components if model is None else group*self.components + model.predict(points)
        return state

    def _address(self, r, previous, age):
        gap = np.searchsorted([300, 3600, DAY], age, side="right")
        return (r*(self.groups*self.components+2)+previous+2)*4+gap

    def _surprise(self, table, totals, r, address, word):
        p = (table[address, word] + 32*self.marginal[r, word]) / (totals[address] + 32)
        return -np.log(p)

    def score(self, values, relation, time, source, target):
        if not len(time):
            return np.empty((2, 0))
        if (np.any(time[1:] < time[:-1]) or time[0] <= self.calibration_end or time[0] < self.last_time or
                not (len(values) == len(relation) == len(time) == len(source) == len(target))):
            raise ValueError("Graph arrivals must be aligned and chronological")
        if np.any((relation < 0) | (relation >= self.groups)):
            raise ValueError("Use the declared relation vocabulary")
        r = relation.astype(int, copy=False)
        state = self._profiles(values[:, self.columns], r)
        scores = np.empty((2, len(r)))
        for i, (role, keys) in enumerate(zip(self.roles, (source, target), strict=True)):
            previous, age = role.observe(time, keys, state)
            address = self._address(r, previous, age)
            raw = self._surprise(*self.table[i], r, address, state % self.components)
            references, pooled = self.calibration[i]
            for g in np.unique(r):
                mask = r == g
                ref = references.get(g, pooled)
                exceed = len(ref) - np.searchsorted(ref, raw[mask], side="left")
                scores[i, mask] = np.log1p(len(ref)) - np.log1p(exceed)
        self.last_time = time[-1]
        return scores


def replay(dataset, width, output, encoding="mixture"):
    root = ROOT / "runs"
    graph = root / f"m2-validator-transitions-{dataset}-v1"
    cache = root / "m2-validator-archive-cache-v1"
    names = ("source", "target")
    if dataset == "archive" and encoding=="mixture":
        full = load_long(graph, cache, names)
    control = root/f"m2-validator-profile-controls-{dataset}-v1"
    if dataset=="archive" and encoding=="centroid":
        ranks = load_long(control,cache,("original","centroid-10"))
    offset = 0
    results = {}
    periods = fixed_periods() if dataset == "short" else later_periods(cache)
    for key, block, info in periods:
        split = int(block["split"])
        size = len(block["time"]) - split
        begin = perf_counter()
        model = ProfileGraph(block,encoding=encoding)
        fit_seconds = perf_counter() - begin
        if encoding=="mixture":
            expected = (load_short(graph, key, info["sha256"], names) if dataset == "short"
                        else {k: v[offset:offset+size] for k, v in full.items()})
        else:
            from m2_validator_graph_review import available_review
            from m2_validator_review import calibrated
            from m2_validator_transitions import conditional, predecessor
            r,t,cut = block["relation"],block["time"],block["cut"]
            state = model._profiles(block["X"][:,model.columns],r)
            expected = {}
            for role in names:
                previous,age = predecessor(t,block[role],state)
                raw,_,_ = conditional(cut,r,state,previous,age,model.components,model.groups)
                expected[role] = calibrated(raw[cut:split],raw[split:],r[cut:split],r[split:])
            check = (load_short(control,key,info["sha256"],("original","centroid-10")) if dataset=="short"
                     else {k:v[offset:offset+size] for k,v in ranks.items()})
            eligible = model.occupied_profiles[r[split:]]>=2
            reviewed = available_review(check["original"],.5*(expected["source"]+expected["target"]),eligible,t[split:]//DAY,block["tie"])
            np.testing.assert_array_equal(reviewed,check["centroid-10"])
        measured = []
        differences = np.zeros(2, dtype=int)
        maximum = np.zeros(2)
        for start in range(split, split+size, width):
            part = slice(start, min(start+width, split+size))
            rows = slice(start-split, part.stop-split)
            begin = perf_counter()
            values = model.score(*(block[k][part] for k in ("X", "relation", "time", "source", "target")))
            measured.append(perf_counter()-begin)
            delta = np.abs(values - np.stack([expected[k][rows] for k in names]))
            differences += (delta != 0).sum(axis=1)
            maximum = np.maximum(maximum, delta.max(axis=1))
        seconds = sum(measured)
        results[key] = {"rows": size, "fit_and_calibration_seconds": fit_seconds, "service_seconds": seconds,
                        "rows_per_second": size/seconds, "call_ms_p50_p95_p99_max":
                        (1000*np.quantile(measured, [.5,.95,.99,1])).tolist(),
                        "source_target_differences": differences.tolist(), "max_absolute_delta": maximum.tolist()}
        dump(output / "verification.json", {"code_sha256": sha256(Path(__file__)), "encoding":encoding, "batch_rows": width, "blocks": results})
        print(key, size, "rows", differences.tolist(), "differences", round(seconds, 1), "seconds", flush=True)
        if differences.any():
            raise ValueError("Streaming graph and frozen retrospective readout differ")
        offset += size
    if dataset=="archive":
        expected_rows = len(full["source"]) if encoding=="mixture" else len(ranks["original"])
        if offset!=expected_rows:
            raise ValueError("Incomplete archive")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--encoding", choices=("mixture","centroid"), default="mixture")
    cli.add_argument("dataset", choices=("short", "archive"))
    cli.add_argument("--batch-rows", type=int, required=True)
    cli.add_argument("--output", type=Path, required=True)
    opts = cli.parse_args()
    if opts.batch_rows < 1:
        cli.error("Need at least one row per call")
    require_run_path(opts.output)
    opts.output.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(1):
        replay(opts.dataset, opts.batch_rows, opts.output, opts.encoding)
