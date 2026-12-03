"""Focused regression fixtures for the optional M2 preprocessing evidence."""

import unittest

import numpy as np
import pandas as pd
import torch

import matched_r_training as tgn
from m2_preprocessing import FAMILIES, HISTORY_FAMILIES, Mark, Settings, TypedPreprocessing, WindowPartners
from run_m2_preprocessing import Correction
from typed_evidence import EvidenceIndex, Query


ACTIONS = (("file", "Open"), ("logon", "Logon"))


def evidence(extra=(), *, history_only=False):
    records = {
        "file": [(16, "first", "shared"), (16, "second", "shared"), (16, "new", "new")],
        "logon": [(8, "first", "shared"), (13, "second", "shared"), *extra],
    }
    logs = {}
    for (name, action), rows in zip(ACTIONS, records.values(), strict=True):
        frame = pd.DataFrame(rows, columns=["time", "user", "pc"])
        logs[name] = frame.assign(activity=action, id=[f"{name}-{i}" for i in range(len(frame))])
    index = EvidenceIndex(logs, ACTIONS)
    events = tgn.observed_edges(index, ACTIONS, max(event[0] for rows in records.values() for event in rows) + 1)
    settings = Settings(0, (1, 4, 8, 32), calendar=False)
    marks = (Mark("removable", "file", np.array([0, 1, 0]), (0, 1)),)
    index_new = TypedPreprocessing(index, events, settings, marks)
    queries = index.query(index.logs["file"])
    summarize = index_new.summarize_history if history_only else index_new.summarize
    names, matrices = summarize(queries, np.zeros(len(queries.time), dtype=int),
                                {"removable": np.array([0, 1, 0])})
    families = HISTORY_FAMILIES if history_only else FAMILIES
    return {family: dict(zip(columns, matrix.T, strict=True))
            for family, columns, matrix in zip(families, names, matrices, strict=True)}


class PreprocessingChecks(unittest.TestCase):
    def test_default_history_matches_the_shared_fields_of_the_group_experiment(self):
        history = evidence(history_only=True)
        experimental = evidence()
        self.assertEqual(tuple(history), ("structural", "temporal", "context"))
        for family, columns in history.items():
            self.assertEqual(tuple(columns), tuple(experimental[family]))
            for name, values in columns.items():
                np.testing.assert_array_equal(values, experimental[family][name])

    def test_distinct_window_partners_at_ties_and_expiry(self):
        events = Query(np.array([1, 1, 3, 4, 6, 10]),
                       np.array([0, 0, 0, 0, 1, 0]), np.array([0, 0, 0, 1, 1, 0]))
        times = np.arange(18)
        index = WindowPartners(events, 2, (2, 4), 0, 40)
        for width in (None, 2, 4):
            for side, keys in enumerate((events.user, events.computer)):
                partners = (events.computer, events.user)[side]
                expected = []
                for time in times:
                    keep = (keys == 0) & (events.time < time)
                    if width is not None:
                        keep &= events.time >= time - width
                    expected.append(len(np.unique(partners[keep])))
                np.testing.assert_array_equal(index.count(np.zeros_like(times), times, side, width), expected)

    def test_equal_counts_distinct_alignment_and_unsupported_groups(self):
        blocks = evidence()
        counts = blocks["structural"]["logon/pair/8/count"]
        np.testing.assert_array_equal(counts[:2], np.full(2, np.log(2), dtype=np.float32))
        ages = blocks["temporal"]["previous/logon/pair/age"]
        np.testing.assert_allclose(ages[:2], np.log1p([8, 3]), rtol=1e-6)
        self.assertTrue(np.isnan(ages[2]))
        self.assertTrue(np.isnan(blocks["graph"]["same_component"][2]))
        self.assertTrue(np.isnan(blocks["context"]["file/removable/pair/surprisal"]).all())

    def test_same_time_and_future_suffix_leave_evidence_unchanged(self):
        prefix = evidence()
        suffix = evidence(((16, "first", "shared"), (17, "future", "future")))
        self.assertEqual(tuple(prefix), tuple(suffix))
        for family, columns in prefix.items():
            self.assertEqual(tuple(columns), tuple(suffix[family]))
            for name, values in columns.items():
                np.testing.assert_array_equal(values, suffix[family][name], err_msg=f"{family}/{name}")

    def test_masked_correction_recovers_original_scores_after_weight_change(self):
        head = Correction((1, 1, 1, 1), 2).eval()
        with torch.no_grad():
            head.combiner[-1].weight.fill_(0.5)
            base = torch.tensor([-2.5, 3.25])
            relation = torch.eye(2)
            fields = tuple(torch.tensor([[0.5], [float("nan")]]) for _ in FAMILIES)
            masked = head(base, relation, fields, torch.zeros((2, len(FAMILIES)), dtype=torch.bool))
            enabled = head(base, relation, fields, torch.ones((2, len(FAMILIES)), dtype=torch.bool))
        self.assertTrue(torch.equal(masked, base))
        self.assertEqual(enabled[1], base[1])
        self.assertLessEqual(float((enabled - base).abs().max()), 1 + 1e-6)


if __name__ == "__main__":
    unittest.main()
