"""Tests for model training, evaluation and reproducibility."""

from dataclasses import replace

import numpy as np
import pytest

from stationwatch.config import Config
from stationwatch.data import split_data
from stationwatch.train import (
    SELECTION_METRIC,
    evaluate_probabilities,
    train_baseline,
    train_model,
)


@pytest.fixture(scope="module")
def config():
    return Config(
        seed=42,
        forest_n_estimators=20,
    )


@pytest.fixture(scope="module")
def data(config):
    return split_data(config)


@pytest.fixture(scope="module")
def baseline(config, data):
    return train_baseline(config, data)


def test_baseline_predicts_majority_class(baseline, data):
    model, metrics = baseline

    predictions = model.predict(data.X_validation)

    assert np.all(predictions == 0)
    assert metrics["recall"] == 0
    assert metrics["f1"] == 0
    assert metrics["tp"] == 0
    assert metrics["fn"] == int(data.y_validation.sum())

    assert metrics["average_precision"] == pytest.approx(data.y_validation.mean())


@pytest.mark.parametrize(
    "model_type",
    ["logistic", "forest"],
)
def test_model_beats_baseline(
    config,
    data,
    baseline,
    model_type,
):
    selected = replace(
        config,
        model_type=model_type,
    )

    _, metrics = train_model(selected, data)
    _, baseline_metrics = baseline

    assert metrics[SELECTION_METRIC] > baseline_metrics[SELECTION_METRIC]


@pytest.mark.parametrize(
    "model_type",
    ["logistic", "forest"],
)
def test_training_is_reproducible(
    config,
    data,
    model_type,
):
    selected = replace(
        config,
        model_type=model_type,
    )

    first_model, first_metrics = train_model(
        selected,
        data,
    )

    second_model, second_metrics = train_model(
        selected,
        data,
    )

    assert first_metrics == second_metrics

    np.testing.assert_array_equal(
        first_model.predict_proba(data.X_validation),
        second_model.predict_proba(data.X_validation),
    )

    repeated_data = split_data(selected)

    assert repeated_data.fingerprint == data.fingerprint


def test_metrics_on_known_predictions():
    y_true = [0, 0, 1, 1]
    probabilities = [0.1, 0.8, 0.4, 0.9]

    metrics = evaluate_probabilities(
        y_true,
        probabilities,
        threshold=0.5,
    )

    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5

    assert metrics["tn"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["tp"] == 1


def test_threshold_changes_warning_predictions():
    y_true = [0, 0, 1, 1]
    probabilities = [0.1, 0.3, 0.4, 0.9]

    default = evaluate_probabilities(
        y_true,
        probabilities,
        threshold=0.5,
    )

    lower = evaluate_probabilities(
        y_true,
        probabilities,
        threshold=0.3,
    )

    assert lower["recall"] > default["recall"]
    assert lower["fp"] > default["fp"]

    assert lower["average_precision"] == default["average_precision"]


def test_confusion_matrix_covers_validation_rows(config, data):
    _, metrics = train_model(config, data)

    total = sum(metrics[key] for key in ("tn", "fp", "fn", "tp"))

    assert total == len(data.validation)


def test_training_does_not_use_test_rows(config, data):
    _, original_metrics = train_model(config, data)

    modified_test = data.test.copy()

    modified_test["runs_empty"] = 1 - modified_test["runs_empty"]

    modified_test["bikes_now"] = 0

    modified_data = replace(
        data,
        test=modified_test,
    )

    _, modified_metrics = train_model(
        config,
        modified_data,
    )

    assert original_metrics == modified_metrics
