"""Deterministic alert queues, aggregate metrics, and run records."""

import json

import numpy as np
from sklearn.metrics import average_precision_score


def metric_slice(mask, scores, labels, membership, chosen):
    found = chosen[mask[chosen]]
    hits = found[labels[found]]
    cases = {case for row in np.flatnonzero(mask & labels) for case in membership[row]}
    detected = {case for row in hits for case in membership[row]}
    positives = int((mask & labels).sum())
    return {
        "events": int(mask.sum()), "positives": positives, "cases": len(cases),
        "average_precision": float(average_precision_score(labels[mask], scores[mask])) if positives else None,
        "queue_rows": len(found), "event_hits": len(hits), "case_hits": len(detected),
        "queue_precision": len(hits) / len(found) if len(found) else None,
        "event_recall": len(hits) / positives if positives else None,
        "case_recall": len(detected) / len(cases) if cases else None,
        "detected_cases": sorted(detected),
    }


def selected_queue(scores, days, ids, budget):
    order = np.lexsort((ids, -scores, days))
    counts = np.unique(days, return_counts=True)[1]
    day_start = np.repeat(np.cumsum(counts) - counts, counts)
    return order[np.arange(len(order)) - day_start < budget]


def dump(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
