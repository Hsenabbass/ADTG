"""Assess what frozen scores learned on later synthetic contrasts without incident annotations."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from file_context import DAY, sha256
from file_context_baselines import dump
from file_context_matched_r import digest
from file_context_order import ACTIONS
import matched_r_training as tgn
from m2_tgn_forest_head import prepare_observations
from m2_relation_examples import previous_clock_plan, previous_relation_plan
from m2_training_objectives import Objective, ObjectiveTGN
from m2_preprocessing import PRIOR_STRENGTH, Settings, TypedPreprocessing
from m2_training_confidence import mark_confidence
from prepare_m1_splits import timestamp
from run_m1_baselines import load_fold
from run_m2_preprocessing import ROOT, cert_marks, focal_marks, read_manifest, require_run_path
from run_m2_training_objectives import read
import three_relation_study as study


@torch.no_grad()
def observation_memory(model, tape, shape, genuine, times, stop):
    """Retain canonical computed states keyed by node, relation and observation timestamp."""
    state = torch.zeros(shape)
    for prefix in tape[:2]:
        tgn.replay_path(model, state, prefix)
    start = int(times[stop])
    span = int(times[-1])-start+3
    keys = [np.arange(shape[0]*shape[1], dtype=np.int64) * span]
    values = [state.reshape(-1, tgn.HIDDEN).clone()]
    scores = np.full(len(times)-stop, np.nan)
    for block in tape[2]:
        for wave in block.waves:
            update, result, _, _ = model.process(tgn.TapeBlock(block.nodes, [wave]), state, genuine)
            rows, logit = result[0]
            scores[rows.numpy()-stop] = -logit.numpy()
            virtual = wave.recipients.numpy()
            slot = block.nodes.numpy()[virtual//shape[1]]*shape[1] + virtual%shape[1]
            stamps = np.tile(times[rows.numpy()], 2)
            # A canonical wave can contain independent times; each updated slot has one timestamp.
            lower = np.full(len(slot), np.iinfo(np.int64).max)
            upper = np.full(len(slot), -1, dtype=np.int64)
            np.minimum.at(lower, wave.inverse.numpy(), stamps)
            np.maximum.at(upper, wave.inverse.numpy(), stamps)
            np.testing.assert_array_equal(lower, upper)
            keys.append(slot*span + lower-start+1)
            values.append(update.reshape(-1, tgn.HIDDEN)[wave.recipients])
            state.index_copy_(0, block.nodes, update)
    keys = np.concatenate(keys)
    order = np.argsort(keys)
    keys = keys[order]
    if np.any(keys[1:] == keys[:-1]):
        raise ValueError("Duplicate update to a slot at one source timestamp")
    values = torch.cat(values)[order]

    def before(endpoints, time):
        slots = endpoints[:, :, None]*shape[1] + np.arange(shape[1])
        cuts = slots*span + (time-start+1)[:, None, None]
        indices = np.searchsorted(keys, cuts, side="left")-1
        np.testing.assert_array_equal(keys[indices]//span, slots)
        return values[indices]
    return scores, before


def blocks_at(memory, histories, rows):
    return [torch.cat((memory[:, :, r].flatten(1), field[rows]), dim=1) for r, field in enumerate(histories)]


@torch.no_grad()
def assess(model, before, genuine, plan, sample, start, times):
    raw = np.full((len(times)-start, 3), np.nan)
    adjusted = raw.copy()
    contribution = np.full((len(times)-start, 2), np.nan)
    for group in range(0, len(sample), 2048):
        ix = sample[group:group+2048]
        rows = start+ix
        time = times[rows]
        endpoints = genuine.endpoints[rows]
        real = blocks_at(before(endpoints, time), genuine.histories, rows)
        focal = genuine.clock_marks[rows]
        positive = model.compatibility(focal, real)
        raw[ix, 0] = adjusted[ix, 0] = -positive.numpy()
        ok = np.flatnonzero(plan.ordinary_valid[ix])
        if len(ok):
            alt = plan.ordinary.endpoints[ix]
            negative = blocks_at(before(alt[ok], time[ok]), plan.ordinary.histories, ix[ok])
            alt_focal = plan.ordinary.clock_marks[ix[ok]]
            raw[ix[ok], 1] = (positive[ok]-model.compatibility(alt_focal, negative)).numpy()
            wave = SimpleNamespace(endpoints=torch.from_numpy(endpoints), ordinary=torch.from_numpy(alt))
            a, b = model.ordinary_training_pair(positive, real, ok, alt_focal, negative, wave)
            adjusted[ix[ok], 1] = (a-b).numpy()
        for r, hist in enumerate(plan.r_fields):
            keep = np.flatnonzero(plan.r_relation[ix] == r)
            if not len(keep):
                continue
            selected = ix[keep]
            alternate = before(plan.r_endpoints[selected], time[keep])[:, :, r].flatten(1)
            swapped = [b[keep] for b in real]
            original = swapped[r]
            swapped[r] = torch.cat((alternate, hist[selected]), dim=1)
            both = model.compatibility(focal[keep], swapped)
            raw[selected, 2] = (positive[keep]-both).numpy()
            split = 2*tgn.HIDDEN
            memory_only = swapped.copy()
            memory_only[r] = torch.cat((alternate, original[:, split:]), dim=1)
            fields_only = swapped.copy()
            fields_only[r] = torch.cat((original[:, :split], hist[selected]), dim=1)
            memory_logit = model.compatibility(focal[keep], memory_only)
            fields_logit = model.compatibility(focal[keep], fields_only)
            contribution[selected, 0] = .5*((positive[keep]-memory_logit)+(fields_logit-both)).numpy()
            contribution[selected, 1] = .5*((positive[keep]-fields_logit)+(memory_logit-both)).numpy()
            a, b = model.r_training_pair(focal[keep], swapped, r, original, positive[keep])
            adjusted[selected, 2] = (a-b).numpy()
    np.testing.assert_allclose(contribution.sum(axis=1), raw[:, 2], rtol=1e-5, atol=1e-5)
    return raw, adjusted, contribution


def summarize(margin):
    if not len(margin):
        return {"pairs": 0}
    return dict(pairs=len(margin), strict_wins=int((margin > 0).sum()), ties=int((margin == 0).sum()),
                paired_accuracy=float(((margin > 0)+.5*(margin == 0)).mean()),
                mean_margin=float(margin.mean()), median_margin=float(np.median(margin)))


@torch.no_grad()
def signature_margins(model, before, genuine, alternative, relative, stop, time, *, neutral=False):
    margins = np.empty(len(relative))
    for first in range(0, len(relative), 2048):
        chunk = slice(first, first+2048)
        positions = relative[chunk]
        rows = positions + stop
        histories = ([ref.expand(len(rows), -1) for ref in model.references] if neutral else
                     blocks_at(before(genuine.endpoints[rows], time[rows]), genuine.histories, rows))
        positive = model.compatibility(genuine.clock_marks[rows], histories)
        negative = model.compatibility(alternative.ordinary.clock_marks[positions], histories)
        margins[chunk] = (positive-negative).numpy()
    return margins


def calendar_reference(index, events, query, stop):
    pre = TypedPreprocessing(index,events,Settings(int(events[0][0])),())
    q = query.take(slice(stop,None))
    rel = events[1][stop:]
    prob = np.zeros(len(rel))
    support = np.zeros(len(rel),bool)
    for i,name in enumerate(index.names):
        take = rel == i
        now = q.take(take)
        key = pre.keys(now)[2]
        layer = pre.layers[name]
        hour_key = key*24+layer.hour(now.time)
        index_by_hour = layer.hours[2]
        count = index_by_hour.before(hour_key,now.time,index_by_hour.first(hour_key))
        _,total = layer.events[2].counts(key,now.time)
        support[take] = total>0
        prob[take] = (count+PRIOR_STRENGTH/24)/(total+PRIOR_STRENGTH)
    return prob,support


def input_class_counts(genuine, before, stop, time, calendar):
    phase = genuine.clock_marks[stop:].numpy()
    hist = np.column_stack([phase,*(x[stop:].numpy() for x in genuine.histories)])
    memory = np.concatenate([before(genuine.endpoints[i:i+2048],time[i:i+2048]).flatten(1).numpy()
                             for i in range(stop,len(time),2048)])
    probability, support = calendar
    result = {}
    for name, fields in (("focal",phase),("focal_and_typed",hist),("full_readout",np.column_stack((hist,memory)))):
        # Compare actual float32 inputs byte for byte. Signs of zero stay distinct.
        raw = np.ascontiguousarray(fields).view(np.dtype((np.void, fields.shape[1]*fields.dtype.itemsize))).ravel()
        _, group, n = np.unique(raw,return_inverse=True,return_counts=True)
        lo = np.full(len(n), np.inf)
        hi = np.full(len(n), -np.inf)
        np.minimum.at(lo,group[support],probability[support])
        np.maximum.at(hi,group[support],probability[support])
        ns = np.bincount(group[support],minlength=len(n))
        different_support = (ns>0)&(ns<n)
        different_probability = (ns>=2)&(hi>lo)
        result[name] = dict(fields=fields.shape[1], rows=len(raw), unique_inputs=len(n),
            repeated_groups=int((n>=2).sum()), repeated_rows=int(n[n>=2].sum()), largest_group=int(n.max()),
            rows_with_different_hour_probability=int(n[different_probability].sum()),
            rows_with_different_hour_support=int(n[different_support].sum()))
    return result


def mark_evidence_order(margin, weights, strata):
    """Compare margins on otherwise matched events where past pair marks favor opposite sides."""
    usable = np.flatnonzero(np.isfinite(margin) & (weights != 1))
    ordered = usable[np.argsort(strata[usable], kind="stable")]
    groups = np.split(ordered, 1 + np.flatnonzero(np.diff(strata[ordered])))
    wins = 0.
    comparisons = included = informative = 0
    for rows in groups:
        high = margin[rows[weights[rows] > 1]]
        low = np.sort(margin[rows[weights[rows] < 1]])
        if not len(high) or not len(low):
            continue
        left = np.searchsorted(low, high, side="left")
        right = np.searchsorted(low, high, side="right")
        wins += float((left+right).sum()) / 2
        comparisons += len(high) * len(low)
        included += len(rows)
        informative += 1
    return dict(nonunit_events=len(usable), matched_events=included, matched_strata=informative,
                comparisons=comparisons, ordering=wins/comparisons if comparisons else None)


def mark_evidence(index, events, query, fields, genuine, plan, stop, origin):
    pipeline = TypedPreprocessing(index, events, Settings(origin), cert_marks(index, events, fields))
    real = genuine.clock_marks[stop:].numpy()
    foil = plan.ordinary.clock_marks.numpy()
    mark_targets = plan.ordinary_valid & np.all(genuine.endpoints[stop:] == plan.ordinary.endpoints, axis=1)
    weights, _, _ = mark_confidence(pipeline, query.take(slice(stop, None)), events[1][stop:],
                                    focal_marks(real), focal_marks(foil), mark_targets)
    # Compare the same focal relation and actual/altered mark signatures, within day or within exact pair.
    signature = np.column_stack((events[1][stop:], real[:,4:], foil[:,4:]))
    strata = {name: np.unique(np.column_stack((signature, key)), axis=0, return_inverse=True)[1]
              for name, key in (("same_day", events[0][stop:]//DAY), ("same_pair", genuine.endpoints[stop:]))}
    return weights, strata


def run(fold, models, output, all_rows=False, clock=False, input_classes=False, before_training=False, mark_alignment=False):
    require_run_path(output)
    output.mkdir(parents=True, exist_ok=True)
    data = ROOT / "local_data/m1-development-v1"
    records, manifest = read_manifest(data)
    observed, time, first, stop = load_fold(data, records[fold])
    index, events, query, fields, shape, order = prepare_observations(observed, time, first, stop)
    genuine = study.examples(index, query, fields)
    plan = study.make_plan(index, events, query, fields, stop, len(time))
    if mark_alignment:
        weights, strata = mark_evidence(index, events, query, fields, genuine, plan, stop,
                                        timestamp(records[fold]["warmup"]["start_inclusive"]))
    relation_plan, _ = previous_relation_plan(genuine, plan, time, events[1], stop, len(time), index.names, 4)
    alternatives = {"prior-relation": relation_plan}
    if clock:
        alternatives["prior-clock"], _ = previous_clock_plan(genuine, plan, time, events[1], stop, len(time), index.names, DAY,
                                                             seed=37021)
    calendar = calendar_reference(index,events,query,stop) if input_classes else None
    size = len(time)-stop
    rng = np.random.default_rng(5103)
    sample = np.arange(size) if all_rows else np.sort(rng.choice(size, min(12000, size), replace=False))
    sample_mask = np.zeros(size, dtype=bool)
    sample_mask[sample] = True
    targets = np.where(events[-1] >= stop, events[-1], -1)
    tape = tgn.tape((*events[:-1], targets), (0, first, stop, len(time)), *shape[:2], len(ACTIONS), first, None)
    scopes = tuple(tuple(f.scope for f in layer.fields) for layer in index.relations.values())
    roles = genuine.endpoints[stop:] != plan.ordinary.endpoints
    kinds = np.select([roles[:, 0], roles[:, 1]], ["source", "target"], default="mark")
    relation = events[1][stop:]
    for folder in models:
        require_run_path(folder)
        fit = read(folder / "fit.json")
        contract = read(folder.parent / "contract.json")
        if (fit["contract_sha256"] != sha256(folder.parent / "contract.json")
                or contract["manifest_sha256"] != manifest or contract["fold"] != fold or contract["smoke"]
                or fit["checkpoint_sha256"] != sha256(folder / "checkpoint.pt")
                or fit["score_sha256"] != sha256(folder / "scores.npy")):
            raise ValueError(f"Invalid frozen checkpoint or split for {folder}")
        stem = folder.name + "-" + fit["score_sha256"][:12] + ("-all" if all_rows else "")
        if before_training:
            stem = "initial-" + str(contract["initialization_seed"]) + "-" + stem
        if clock:
            stem += "-clock"
        if input_classes:
            stem += "-classes"
        if mark_alignment:
            stem += "-mark-alignment"
        result = output / (stem + ".json")
        if result.exists() and read(result).get("probe_version") == 3 and read(result)["checkpoint_sha256"] == fit["checkpoint_sha256"]:
            continue
        torch.manual_seed(contract["initialization_seed"])
        model = ObjectiveTGN(genuine, len(ACTIONS), Objective(True, r_mode="interaction", endpoint_mode="interaction"),
                             first, history_scopes=scopes).eval()
        if before_training:
            if digest(*(v.detach().numpy() for v in model.state_dict().values())) != fit["initialization_sha256"]:
                raise ValueError("Initialization disagrees with the trained reference")
        else:
            checkpoint = torch.load(folder / "checkpoint.pt", weights_only=True, map_location="cpu")["model"]
            model.load_state_dict(checkpoint)
        reserve = contract.get("reserved_reference_rows",0)
        fit_stop = stop-reserve
        replay = tape
        if reserve:
            ids = np.where(events[-1] >= fit_stop, events[-1], -1)
            replay = tgn.tape((*events[:-1],ids),(0,first,fit_stop,len(time)),*shape[:2],len(ACTIONS),first,None)
        full, before = observation_memory(model,replay,shape,genuine,time,fit_stop)
        canonical = full[reserve:]
        score_hash = fit["score_sha256"]
        if before_training:
            state = torch.zeros(shape)
            for period in replay[:2]:
                tgn.replay_path(model,state,period)
            direct = tgn.replay_path(model,state,replay[2],genuine,fit_stop,len(time))
            np.testing.assert_array_equal(direct,full)
            saved = direct[reserve:]
            array_path = output / (stem + "-scores.npy")
            np.save(array_path,saved[np.argsort(order[stop:])],allow_pickle=False)
            score_hash = sha256(array_path)
        else:
            saved = np.load(folder/"scores.npy",allow_pickle=False)[order[stop:]-stop]
            if reserve:
                np.testing.assert_array_equal(full[:reserve][np.argsort(order[fit_stop:stop])],
                                              np.load(folder/"reference.npy",allow_pickle=False))
        np.testing.assert_array_equal(canonical,saved)
        measured, adjusted, contribution = assess(model, before, genuine, plan, sample, stop, time)
        for metric in (measured, adjusted):
            np.testing.assert_array_equal(np.isfinite(metric[:, 0]), sample_mask)
            np.testing.assert_array_equal(np.isfinite(metric[:, 1]), sample_mask & plan.ordinary_valid)
            np.testing.assert_array_equal(np.isfinite(metric[:, 2]), sample_mask & (plan.r_relation >= 0))
        delta = np.abs(measured[sample, 0]-saved[sample])
        np.testing.assert_allclose(measured[sample, 0], saved[sample], rtol=1e-5, atol=1e-5)
        groups = {}
        def add(name, rows, col):
            ok = sample_mask & rows & np.isfinite(measured[:, col])
            original, conditional = measured[ok, col], adjusted[ok, col]
            groups[name] = dict(full=summarize(original), conditional=summarize(conditional),
                                reference=summarize(original-conditional))
            if col == 2:
                groups[name]["memory_contribution"] = summarize(contribution[ok, 0])
                groups[name]["typed_field_contribution"] = summarize(contribution[ok, 1])
        add("all/ordinary", plan.ordinary_valid, 1)
        add("all/R", plan.r_relation >= 0, 2)
        for i, name in enumerate(index.names):
            for kind in ("mark", "source", "target"):
                add(f"{name}/{kind}", (relation == i) & (kinds == kind), 1)
            for j, other in enumerate(index.names):
                if i != j:
                    add(f"{name}/R-{other}", (relation == i) & (plan.r_relation == j), 2)
        for kind, alternate in alternatives.items():
            changed = torch.any(alternate.ordinary.clock_marks != plan.ordinary.clock_marks, dim=1).numpy()
            ix = sample[changed[sample]]
            margins = signature_margins(model, before, genuine, alternate, ix, stop, time)
            marginal = (signature_margins(model, before, genuine, alternate, ix, stop, time, neutral=True)
                        if kind == "prior-clock" else None)
            for i, name in enumerate((*index.names, "all")):
                rows = np.ones(len(ix), dtype=bool) if name == "all" else relation[ix] == i
                report = dict(full=summarize(margins[rows]), standard_on_same_targets=summarize(measured[ix[rows], 1]))
                if marginal is not None:
                    report["reference"] = summarize(marginal[rows])
                    report["conditional"] = summarize((margins-marginal)[rows])
                groups[f"{name}/{kind}"] = report
        classes = input_class_counts(genuine,before,stop,time,calendar) if input_classes else None
        arrays_hash = None
        if all_rows:
            arrays = output / (stem + ".npz")
            to_export = np.argsort(order[stop:])
            np.savez_compressed(arrays, ordinary=measured[to_export, 1], r_margin=measured[to_export, 2],
                conditional_r=adjusted[to_export, 2], kind=kinds[to_export], donor=plan.r_relation[to_export])
            arrays_hash = sha256(arrays)
        alignment = None
        if mark_alignment:
            masks = {name: sample_mask & (relation == i) for i, name in enumerate(index.names)}
            masks["all"] = sample_mask
            alignment = {}
            for name, use in masks.items():
                alignment[name] = {policy: mark_evidence_order(measured[use, 1], weights[use], code[use])
                                   for policy, code in strata.items()}
        dump(result, dict(input_classes=classes, mark_evidence_order=alignment, margin_sha256=arrays_hash, probe_version=3, fold=fold, arm="initialization" if before_training else folder.name, initialization_seed=contract["initialization_seed"],
             model=str(folder), manifest_sha256=manifest, checkpoint_sha256=fit["checkpoint_sha256"],
             parameter_source="initialization" if before_training else "checkpoint",
             initialization_sha256=fit["initialization_sha256"], score_sha256=score_hash, sample_seed=5103, sample_rows=len(sample),
             max_abs_probe_score_difference=float(delta.max()), groups=groups))
        print(f"{fold} {folder.name}: verified {len(sample)} later probes", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fold", required=True)
    p.add_argument("--models", nargs="+", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--all-rows", action="store_true")
    p.add_argument("--before-training", action="store_true",help="Probe the matched initial weights on the same comparisons")
    p.add_argument("--input-classes", action="store_true",help="Count exact TGN inputs and M2.1 hour differences")
    p.add_argument("--clock", action="store_true", help="Probe matched historical clocks as well")
    p.add_argument("--mark-alignment", action="store_true", help="Probe agreement with strictly earlier pair mark evidence")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        run(**vars(p.parse_args()))
