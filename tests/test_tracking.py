"""Tests for append-only experiment tracking."""

import pytest

from stationwatch.config import Config
from stationwatch.tracking import (
    RunTracker,
    create_run_record,
    get_git_commit,
)


def make_record(
    name,
    score,
    model_type="logistic",
    stage="sweep",
):
    return create_run_record(
        config=Config(),
        fingerprint="a" * 64,
        metrics={"average_precision": score},
        run_name=name,
        stage=stage,
        model_type=model_type,
    )


def test_log_records_run(tmp_path):
    tracker = RunTracker(tmp_path / "runs")

    record = make_record("first", 0.75)

    tracker.log_run(record)

    assert tracker.path.exists()
    assert tracker.read_runs() == [record]


def test_logging_is_append_only(tmp_path):
    tracker = RunTracker(tmp_path / "runs")

    first = make_record("first", 0.70)
    second = make_record("second", 0.80)

    tracker.log_run(first)
    tracker.log_run(second)

    assert tracker.read_runs() == [first, second]
    assert first["run_id"] != second["run_id"]


def test_tracker_finds_best_run(tmp_path):
    tracker = RunTracker(tmp_path / "runs")

    tracker.log_run(make_record("first", 0.70))
    tracker.log_run(make_record("best", 0.85))
    tracker.log_run(make_record("third", 0.80))

    best = tracker.best_run()

    assert best["run_name"] == "best"
    assert best["validation_metrics"]["average_precision"] == 0.85


def test_best_run_excludes_other_stages_and_baseline(tmp_path):
    tracker = RunTracker(tmp_path / "runs")

    tracker.log_run(
        make_record(
            "baseline",
            0.99,
            model_type="baseline",
        )
    )

    tracker.log_run(
        make_record(
            "seed-repeat",
            0.98,
            stage="stability",
        )
    )

    tracker.log_run(make_record("candidate", 0.80))

    assert tracker.best_run()["run_name"] == "candidate"


def test_empty_tracker(tmp_path):
    tracker = RunTracker(tmp_path / "runs")

    assert tracker.read_runs() == []

    with pytest.raises(ValueError, match="No eligible runs"):
        tracker.best_run()


def test_run_contains_required_metadata():
    record = make_record("example", 0.80)

    assert record["run_id"]
    assert record["timestamp"]
    assert record["settings"]["seed"] == 42
    assert record["data_fingerprint"] == "a" * 64
    assert record["git_commit"]
    assert record["selection_metric"] == "average_precision"
    assert record["validation_metrics"]["average_precision"] == 0.80
    assert "test_metrics" not in record


def test_git_commit_is_valid():
    commit = get_git_commit()

    assert commit == "unknown" or (
        len(commit) == 40
        and all(character in "0123456789abcdef" for character in commit)
    )
