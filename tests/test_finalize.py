"""Tests for finalization safeguards and experiment reproduction."""

import json

import pytest

from stationwatch.finalize import (
    FinalizationError,
    ensure_not_finalized,
    read_selection,
    verify_reproduction,
)
from stationwatch.registry import ModelRegistry


def test_matching_experiment_is_accepted():
    metrics = {
        "accuracy": 0.85,
        "average_precision": 0.78,
    }

    verify_reproduction(
        metrics,
        metrics,
        "a" * 64,
        "a" * 64,
    )


def test_mismatched_fingerprint_is_rejected():
    with pytest.raises(
        FinalizationError,
        match="fingerprint",
    ):
        verify_reproduction(
            {"accuracy": 0.85},
            {"accuracy": 0.85},
            "a" * 64,
            "b" * 64,
        )


def test_mismatched_metric_is_rejected():
    with pytest.raises(
        FinalizationError,
        match="Validation metric mismatch",
    ):
        verify_reproduction(
            {"accuracy": 0.80},
            {"accuracy": 0.85},
            "a" * 64,
            "a" * 64,
        )


def test_missing_metric_is_rejected():
    with pytest.raises(
        FinalizationError,
        match="Validation metric mismatch",
    ):
        verify_reproduction(
            {},
            {"accuracy": 0.85},
            "a" * 64,
            "a" * 64,
        )


def test_new_finalization_is_allowed(tmp_path):
    registry = ModelRegistry(tmp_path / "registry")

    reports = tmp_path / "reports"
    reports.mkdir()

    ensure_not_finalized(
        registry,
        reports,
    )


def test_repeated_finalization_is_rejected(tmp_path):
    registry = ModelRegistry(tmp_path / "registry")

    reports = tmp_path / "reports"
    reports.mkdir()

    (reports / "final.json").write_text(
        "{}",
        encoding="utf-8",
    )

    with pytest.raises(
        FinalizationError,
        match="already exists",
    ):
        ensure_not_finalized(
            registry,
            reports,
        )


def test_interrupted_finalization_is_rejected(tmp_path):
    registry = ModelRegistry(tmp_path / "registry")

    reports = tmp_path / "reports"
    reports.mkdir()

    (reports / "finalization.lock").write_text(
        "Started",
        encoding="utf-8",
    )

    with pytest.raises(
        FinalizationError,
        match="already started",
    ):
        ensure_not_finalized(
            registry,
            reports,
        )


@pytest.mark.parametrize(
    "version",
    ["v0001", "v0002"],
)
def test_existing_version_is_rejected(
    tmp_path,
    version,
):
    registry = ModelRegistry(tmp_path / "registry")

    reports = tmp_path / "reports"
    reports.mkdir()

    (registry.root / version).mkdir()

    with pytest.raises(
        FinalizationError,
        match="Target model versions already exist",
    ):
        ensure_not_finalized(
            registry,
            reports,
        )


def test_missing_selection_is_rejected(tmp_path):
    with pytest.raises(
        FinalizationError,
        match="selection.json is missing",
    ):
        read_selection(tmp_path)


def test_selection_can_be_loaded(tmp_path):
    expected = {"selected_run": {"run_name": "logistic_c_0.01"}}

    (tmp_path / "selection.json").write_text(
        json.dumps(expected),
        encoding="utf-8",
    )

    assert read_selection(tmp_path) == expected
