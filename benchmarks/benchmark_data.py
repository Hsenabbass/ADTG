"""Load M3 inputs and evaluate frozen event rankings at their declared units."""
import json
from types import SimpleNamespace

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from file_context import sha256
from file_context_baselines import selected_queue
from prepare_m3_benchmark import LOCAL, MANIFEST, SIZES
from typed_evidence import Query


def load(name):
    manifest = json.loads(MANIFEST.read_text())
    record = manifest["datasets"][name]
    arrays = {}
    for key in ("observations", "evaluation"):
        path = LOCAL / name / (key + ".npz")
        if sha256(path) != record["files"][path.name]:
            raise ValueError(f"{name}: changed {path.name}")
        with np.load(path, allow_pickle=False) as data:
            arrays[key] = dict(data)
    o, e = arrays.values()
    time, src, dst, rel, action = (o[k] for k in ("time", "source", "target", "relation", "action"))
    first, train, test, end = record["boundaries"]
    if first or tuple(np.diff(record["boundaries"])) != SIZES[name] or end != len(time):
        raise ValueError(f"{name}: wrong split")
    if np.any(np.diff(time) < 0) or any(time[k-1] >= time[k] for k in (train, test)):
        raise ValueError(f"{name}: invalid chronological boundary")
    n_nodes = int(max(src.max(), dst.max())) + 1
    names, actions = record["relations"], record["actions"]
    if src.min() < 1 or dst.min() < 1 or rel.min() < 0 or rel.max() >= len(names):
        raise ValueError(f"{name}: invalid graph indices")
    if action.min() < 0 or action.max() >= len(actions) or len(e["tie_key"]) != end:
        raise ValueError(f"{name}: invalid action or event identity")
    shared = name == "atlas"
    if len(e["label"]) != (n_nodes if shared else end):
        raise ValueError(f"{name}: labels do not match the ranking unit")
    if shared and len(o["node_type"]) != n_nodes:
        raise ValueError("ATLAS node catalog differs")
    marks = np.eye(len(actions), dtype=np.float32)[action]
    if name == "cert":
        marks = np.column_stack((marks, o["to_removable_media"], o["from_removable_media"]))
    scale = record["ticks_per_second"]
    hour = time // scale % 86400
    calendar = [np.sin(hour * (2*np.pi/86400)), np.cos(hour * (2*np.pi/86400))]
    if not shared:
        calendar.extend([(time // 86400 + 3) % 7 >= 5, (hour < 28800) | (hour >= 64800)])
    else:
        phase = time % 86400000 * (2*np.pi/86400000)
        calendar = [np.sin(phase), np.cos(phase)]
    fields = np.column_stack([*calendar, marks]).astype(np.float32)
    return SimpleNamespace(dataset=name, time=time, src=src, dst=dst, rel=rel, actions=len(actions),
                           events=(time, rel, action, src, dst, np.arange(end)), fields=fields,
                           marks=np.vstack([np.zeros((1, marks.shape[1]), np.float32), marks]),
                           nodes=n_nodes, index=SimpleNamespace(names=tuple(names), users=0, hosts=n_nodes),
                           query=Query(time, src, dst), native=SimpleNamespace(node_types=o.get("node_type")),
                           first=0, stop=train, test=test, end=end, time_scale=scale,
                           evaluation=e, record=record)


def ranking(s, lo, hi, scores):
    scores = np.asarray(scores)
    if scores.shape != (hi-lo,) or not np.isfinite(scores).all():
        raise ValueError("Invalid event scores")
    if s.dataset != "atlas":
        return s.evaluation["label"][lo:hi], scores
    ids, inverse = np.unique(np.r_[s.src[lo:hi], s.dst[lo:hi]], return_inverse=True)
    values = np.full(len(ids), -np.inf)
    for ix in np.split(inverse, 2):
        np.maximum.at(values, ix, scores)
    return s.evaluation["label"][ids], values


def evaluate(s, scores):
    lo = s.test
    labels, values = ranking(s, lo, s.end, scores)
    e = s.evaluation
    queue = lo + selected_queue(scores, s.time[lo:] // (86400*s.time_scale), e["tie_key"][lo:], 100)
    result = dict(auroc=float(roc_auc_score(labels, values)), average_precision=float(average_precision_score(labels, values)),
                  units=len(labels), positives=int(labels.sum()), alerts=len(queue))
    if s.dataset == "atlas":
        hit = np.unique(np.r_[s.src[queue], s.dst[queue]])
        seen = np.unique(np.r_[s.src[lo:], s.dst[lo:]])
        result.update(process_hits=int(e["label"][hit].sum()),
                      scenarios_hit=len(np.unique(e["scenario"][np.isin(e["node"], hit)])),
                      scenarios=len(np.unique(e["scenario"][np.isin(e["node"], seen)])))
        hits = e["label"][s.src[queue]] | e["label"][s.dst[queue]]
    else:
        hits = e["label"][queue]
        if s.dataset == "cert":
            cases = np.unique(e["case"][e["event_row"] >= lo])
            found = np.unique(e["case"][np.isin(e["event_row"], queue)])
            result.update(case_hits=len(found), cases=len(cases), case_recall=len(found)/len(cases))
        result["event_recall"] = float(hits.sum()/labels.sum())
    result.update(alert_hits=int(hits.sum()), alert_precision=float(hits.mean()))
    return result
