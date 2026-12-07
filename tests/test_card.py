"""Tests for metadata-driven model card generation."""

from copy import deepcopy

import pytest
from sklearn.dummy import DummyClassifier

from stationwatch.card import (
    generate_all_cards,
    generate_model_card,
    render_model_card,
)
from stationwatch.registry import (
    ModelRegistry,
    RegistryError,
)


@pytest.fixture
def metadata():
    return {
        "version": "v0002",
        "purpose": "Selected deployment model",
        "model_type": "logistic",
        "source_run_name": "logistic_c_0.01",
        "source_run_id": "example-run",
        "source_git_commit": "a" * 40,
        "git_commit": "b" * 40,
        "created_at": "2026-01-01T00:00:00+00:00",
        "model_sha256": "c" * 64,
        "data_fingerprint": "d" * 64,
        "selection_metric": "average_precision",
        "settings": {
            "seed": 42,
            "logistic_c": 0.01,
            "warning_threshold": 0.5,
            "forest_max_depth": 10,
            "forest_n_estimators": 100,
        },
        "library_versions": {
            "python": "3.12",
            "scikit-learn": "example",
        },
        "data_sizes": {
            "train": 3600,
            "validation": 1200,
            "test": 1200,
        },
        "baseline_validation_metrics": {
            "average_precision": 0.25,
            "roc_auc": 0.5,
            "accuracy": 0.75,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        },
        "validation_metrics": {
            "average_precision": 0.78,
            "roc_auc": 0.91,
            "accuracy": 0.85,
            "precision": 0.78,
            "recall": 0.56,
            "f1": 0.65,
            "tn": 852,
            "fp": 46,
            "fn": 133,
            "tp": 169,
        },
        "test_metrics": {
            "average_precision": 0.79,
            "roc_auc": 0.91,
            "accuracy": 0.85,
            "precision": 0.80,
            "recall": 0.51,
            "f1": 0.63,
            "tn": 860,
            "fp": 38,
            "fn": 147,
            "tp": 155,
        },
        "test_evaluated": True,
        "stability": {
            "seeds": [42, 123, 2026],
            "mean": 0.765,
            "minimum": 0.749,
            "maximum": 0.780,
            "range": 0.031,
        },
        "tied_candidates": [
            "logistic_c_0.01",
            "logistic_c_0.1",
        ],
        "tie_tolerance": 0.005,
        "tie_break_rule": "Prefer stronger regularization.",
    }


@pytest.fixture
def model():
    classifier = DummyClassifier(strategy="most_frequent")

    classifier.fit(
        [[0], [1], [2], [3]],
        [0, 0, 0, 1],
    )

    return classifier


def test_required_model_card_headings(metadata):
    card = render_model_card(metadata)

    headings = [
        "## Intended use",
        "## Model",
        "## Data",
        "## Results",
        "## Limits",
    ]

    positions = [card.index(heading) for heading in headings]

    assert positions == sorted(positions)


def test_model_card_contains_baseline(metadata):
    card = render_model_card(metadata)

    assert "majority-class baseline" in card
    assert "0.250000" in card
    assert "0.780000" in card
    assert "0.530000" in card


def test_selected_card_contains_test_results(metadata):
    card = render_model_card(metadata)

    assert "evaluated once" in card
    assert "Missed empty-station events: 147" in card
    assert "False alarms: 38" in card
    assert "0.790000" in card


def test_alternative_card_excludes_test_results(metadata):
    alternative = deepcopy(metadata)

    alternative["version"] = "v0001"
    alternative["model_type"] = "forest"
    alternative["test_evaluated"] = False
    alternative.pop("test_metrics")
    alternative.pop("stability")

    card = render_model_card(alternative)

    assert "Not evaluated" in card
    assert "validation-only candidate" in card
    assert "Missed empty-station events: 147" not in card
    assert "Random forest classifier" in card


def test_card_contains_seed_stability(metadata):
    card = render_model_card(metadata)

    assert "### Seed stability" in card
    assert "42, 123, 2026" in card
    assert "0.765000" in card
    assert "0.031000" in card


def test_card_contains_traceability(metadata):
    card = render_model_card(metadata)

    assert metadata["model_sha256"] in card
    assert metadata["data_fingerprint"] in card
    assert metadata["git_commit"] in card
    assert "### Library versions" in card


def test_card_contains_limitations(metadata):
    card = render_model_card(metadata)

    assert "synthetic" in card
    assert "calibration" in card
    assert "48.68%" in card
    assert "trusted model artifacts" in card


def test_generate_card_from_registry(
    tmp_path,
    model,
    metadata,
):
    registry = ModelRegistry(tmp_path)

    registry.save(
        model,
        metadata,
        model_version="v0002",
    )

    path = generate_model_card(
        registry,
        "v0002",
    )

    assert path.is_file()
    assert path.name == "MODEL_CARD.md"

    card = path.read_text(encoding="utf-8")

    assert "StationWatch Model Card" in card
    assert "v0002" in card


def test_generate_all_registered_cards(
    tmp_path,
    model,
    metadata,
):
    registry = ModelRegistry(tmp_path)

    registry.save(
        model,
        metadata,
        model_version="v0001",
    )

    registry.save(
        model,
        metadata,
        model_version="v0002",
    )

    paths = generate_all_cards(registry)

    assert len(paths) == 2
    assert all(path.is_file() for path in paths)


def test_empty_registry_cannot_generate_cards(tmp_path):
    registry = ModelRegistry(tmp_path)

    with pytest.raises(
        RegistryError,
        match="No registered models",
    ):
        generate_all_cards(registry)
