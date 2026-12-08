"""Tests for serving registered models and validating inputs."""

from copy import deepcopy

import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from bike_data import FEATURES
from stationwatch.registry import ModelRegistry, RegistryError
from stationwatch.serve import (
    InputValidationError,
    StationWatchPredictor,
    create_app,
    validate_inputs,
)

VALID_INPUT = {
    "hour": 17,
    "weekday": "Monday",
    "temp_c": 22.0,
    "rain_mm": 0.0,
    "capacity": 23,
    "bikes_now": 3,
    "event_nearby": False,
    "minutes_since_restock": 180,
}


@pytest.fixture
def predictor(tmp_path):
    registry = ModelRegistry(tmp_path)

    row = validate_inputs(**VALID_INPUT)

    training_data = pd.concat(
        [row] * 4,
        ignore_index=True,
    )

    model = DummyClassifier(strategy="prior")

    model.fit(
        training_data,
        [0, 0, 0, 1],
    )

    metadata = {
        "model_type": "baseline",
        "settings": {
            "warning_threshold": 0.5,
        },
    }

    registry.save(
        model,
        metadata,
        model_version="v0001",
    )

    return StationWatchPredictor(
        model_root=tmp_path,
        model_version="v0001",
    )


def test_valid_input_has_expected_features():
    row = validate_inputs(**VALID_INPUT)

    assert row.shape == (1, 8)
    assert list(row.columns) == list(FEATURES)
    assert row.iloc[0]["weekday"] == 0
    assert row.iloc[0]["event_nearby"] == 0


@pytest.mark.parametrize(
    "field",
    list(VALID_INPUT),
)
def test_missing_input_is_rejected(field):
    values = deepcopy(VALID_INPUT)
    values[field] = None

    with pytest.raises(
        InputValidationError,
        match="required",
    ):
        validate_inputs(**values)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("hour", 4),
        ("hour", 23),
        ("weekday", 7),
        ("weekday", -1),
        ("temp_c", 100),
        ("temp_c", -50),
        ("rain_mm", -1),
        ("rain_mm", 6),
        ("capacity", 0),
        ("capacity", 100),
        ("bikes_now", -1),
        ("bikes_now", 24),
        ("event_nearby", 2),
        ("minutes_since_restock", -1),
        ("minutes_since_restock", 720),
    ],
)
def test_out_of_range_input_is_rejected(
    field,
    value,
):
    values = deepcopy(VALID_INPUT)
    values[field] = value

    with pytest.raises(InputValidationError):
        validate_inputs(**values)


@pytest.mark.parametrize(
    "field",
    [
        "hour",
        "capacity",
        "bikes_now",
        "minutes_since_restock",
    ],
)
def test_fractional_integer_input_is_rejected(field):
    values = deepcopy(VALID_INPUT)
    values[field] = 17.5

    with pytest.raises(
        InputValidationError,
        match="whole number",
    ):
        validate_inputs(**values)


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_nonfinite_input_is_rejected(value):
    values = deepcopy(VALID_INPUT)
    values["temp_c"] = value

    with pytest.raises(
        InputValidationError,
        match="finite",
    ):
        validate_inputs(**values)


def test_nonnumeric_input_is_rejected():
    values = deepcopy(VALID_INPUT)
    values["temp_c"] = "invalid"

    with pytest.raises(
        InputValidationError,
        match="numeric",
    ):
        validate_inputs(**values)


def test_predictor_returns_probability(predictor):
    probability, warning = predictor.predict(**VALID_INPUT)

    assert 0 <= probability <= 1
    assert probability == pytest.approx(0.25)
    assert "Below warning threshold" in warning


def test_predictor_returns_warning(predictor):
    predictor.threshold = 0.2

    probability, warning = predictor.predict(**VALID_INPUT)

    assert probability == pytest.approx(0.25)
    assert "WARNING" in warning


def test_predictor_rejects_invalid_input(predictor):
    values = deepcopy(VALID_INPUT)
    values["bikes_now"] = 100

    with pytest.raises(
        InputValidationError,
        match="Available bikes",
    ):
        predictor.predict(**values)


def test_environment_selects_registered_model(
    predictor,
    monkeypatch,
):
    monkeypatch.setenv(
        "MODEL_ROOT",
        str(predictor.model_root),
    )

    monkeypatch.setenv(
        "MODEL_VERSION",
        "v0001",
    )

    loaded = StationWatchPredictor()

    assert loaded.version == "v0001"


def test_missing_version_has_clear_error(predictor):
    with pytest.raises(
        RegistryError,
        match=r"Available versions: v0001",
    ):
        StationWatchPredictor(
            model_root=predictor.model_root,
            model_version="v9999",
        )


def test_gradio_application_can_be_created(predictor):
    app = create_app(predictor)

    assert app is not None
    assert app.title == "StationWatch"
