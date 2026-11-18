"""Check that preflight measures complete blocks with the normal training path."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.eval.gate_f_preflight import ReplayWindow, _block_at, _coverage, _profile_variant
from src.eval.reference_runs import RunLimits, RunResources
from src.models.history import HistoryReplay
from src.models.reference_training import ReferenceDetector, ReferenceSchedule
from tests.test_history_and_contrasts import donor_fixture, partitions, row


def test_block_selection_matches_greedy_timestamp_groups():
    # Group sizes 2, 2, 5, 1 produce blocks [4, 5, 1] with a target size of 4.
    rows = [row(0, 0, 0, 0, split="warmup")]
    rows += [row(time, user, 0, 0) for time, size in enumerate((2, 2, 5, 1), 1)
             for user in range(size)]
    _, train, _ = partitions(rows)
    assert [_block_at(train, 4, percent) for percent in (5, 40, 50, 95)] == [
        (0, 4), (4, 9), (4, 9), (9, 10),
    ]


def test_profile_reuses_normal_one_block_update_and_scores_all_targets(tmp_path):
    warmup, train, _ = partitions(donor_fixture())
    expected = ReferenceDetector(ReferenceSchedule(1, (1,)), variant="proposed")
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        expected.fit(train, warmup=warmup)
        replay = HistoryReplay(warmup, train)
        resources = RunResources(tmp_path, "cpu", RunLimits(30, 8192, 8192, 1))
        window = ReplayWindow(replay, len(warmup), len(warmup) + len(train), resources.check)
        with resources:
            actual = _profile_variant(replay, window, "cpu", "proposed", tmp_path, resources)
    finally:
        torch.set_num_threads(previous)

    for key in ("mean_event_loss", "mean_auxiliary_loss", "targets", "eligible_targets",
                "contrasts", "auxiliary_targets", "optimizer_steps"):
        assert actual["training"][key] == expected.epoch_stats[0][key]
    for key, digest in actual["matching"].items():
        assert digest == expected.training_audits[0].summary()[key]
    assert actual["score_targets"] == len(train)
    assert np.isfinite(actual["score_seconds"])
    assert not list(tmp_path.glob("*.pt"))


def test_coverage_counts_failed_and_empty_paths_separately(tmp_path):
    rows = [row(0, 0, 0, 0, split="warmup"), row(1, 0, 0, 2), row(1, 1, 1, 0)]
    warmup, train, _ = partitions(rows)
    replay = HistoryReplay(warmup, train)
    resources = RunResources(tmp_path, "cpu", RunLimits(30, 8192, 8192, 1))
    result = {}
    with resources:
        _coverage(replay, 1, resources, result, lambda: None)
    assert (result["warmup_targets"], result["examined"], result["reached_end"]) == (1, 2, True)
    paths = {tuple(entry["key"]): entry["count"] for entry in result["required_paths"]}
    assert paths[1, "positive", "examined"] == 1
    assert paths[1, "positive", "failed"] == 1
    assert paths[0, "positive", "examined"] == 1
    assert paths[0, "positive", "failed"] == 0


def test_coverage_keeps_the_last_complete_group_when_stopped():
    rows = [row(0, 0, 0, 0, split="warmup"), row(1, 0, 0, 2), row(2, 0, 0, 0)]
    warmup, train, _ = partitions(rows)
    replay = HistoryReplay(warmup, train)
    result = {}

    class StopAtSecondTarget:
        def check(self):
            if replay.committed == 2:
                raise TimeoutError

    with pytest.raises(TimeoutError):
        _coverage(replay, 3, StopAtSecondTarget(), result, lambda: None)
    assert result["examined"] == 1
    assert not result["reached_end"]
    assert {"key": (1, "positive", "examined"), "count": 1} in result["required_paths"]
