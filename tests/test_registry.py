"""Tests for immutable model versions and integrity checks."""

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier

from stationwatch.registry import (
    ModelRegistry,
    RegistryError,
    file_sha256,
    library_versions,
)


@pytest.fixture
def model():
    classifier = DummyClassifier(strategy="most_frequent")

    classifier.fit(
        [[0], [1], [2], [3]],
        [0, 0, 0, 1],
    )

    return classifier


@pytest.fixture
def metadata():
    return {
        "model_type": "baseline",
        "settings": {"seed": 42},
        "data_fingerprint": "a" * 64,
        "validation_metrics": {
            "accuracy": 0.75,
            "average_precision": 0.25,
        },
    }


def test_empty_registry(tmp_path):
    registry = ModelRegistry(tmp_path)

    assert registry.available_versions() == []
    assert registry.next_version() == "v0001"


def test_save_creates_required_files(
    tmp_path,
    model,
    metadata,
):
    registry = ModelRegistry(tmp_path)

    saved = registry.save(model, metadata)

    assert saved == "v0001"

    directory = tmp_path / saved

    assert (directory / "model.joblib").is_file()
    assert (directory / "metadata.json").is_file()


def test_two_versions_and_latest(
    tmp_path,
    model,
    metadata,
):
    registry = ModelRegistry(tmp_path)

    first = registry.save(model, metadata)
    second = registry.save(model, metadata)

    assert first == "v0001"
    assert second == "v0002"

    assert registry.available_versions() == [
        "v0001",
        "v0002",
    ]

    _, first_metadata = registry.load("v0001")
    _, latest_metadata = registry.load("latest")

    assert first_metadata["version"] == "v0001"
    assert latest_metadata["version"] == "v0002"


def test_existing_version_cannot_be_overwritten(
    tmp_path,
    model,
    metadata,
):
    registry = ModelRegistry(tmp_path)

    registry.save(model, metadata, "v0001")

    model_path = tmp_path / "v0001" / "model.joblib"
    original_hash = file_sha256(model_path)

    with pytest.raises(
        RegistryError,
        match="already exists",
    ):
        registry.save(model, metadata, "v0001")

    assert file_sha256(model_path) == original_hash


def test_loaded_model_preserves_predictions(
    tmp_path,
    model,
    metadata,
):
    registry = ModelRegistry(tmp_path)

    registry.save(model, metadata)

    loaded, _ = registry.load()

    inputs = [[0], [1], [2]]

    np.testing.assert_array_equal(
        model.predict_proba(inputs),
        loaded.predict_proba(inputs),
    )


def test_damaged_model_is_refused(
    tmp_path,
    model,
    metadata,
):
    registry = ModelRegistry(tmp_path)

    saved = registry.save(model, metadata)

    path = tmp_path / saved / "model.joblib"

    with path.open("ab") as file:
        file.write(b"corrupted")

    with pytest.raises(
        RegistryError,
        match="Integrity check failed",
    ):
        registry.load(saved)


def test_missing_version_lists_available_versions(
    tmp_path,
    model,
    metadata,
):
    registry = ModelRegistry(tmp_path)

    registry.save(model, metadata)
    registry.save(model, metadata)

    with pytest.raises(
        RegistryError,
        match=r"Available versions: v0001, v0002",
    ):
        registry.load("v9999")


def test_metadata_contains_required_fields(
    tmp_path,
    model,
    metadata,
):
    registry = ModelRegistry(tmp_path)

    saved = registry.save(model, metadata)

    result = registry.read_metadata(saved)

    assert result["version"] == saved
    assert result["created_at"]
    assert result["model_type"] == "baseline"
    assert result["settings"]["seed"] == 42
    assert result["data_fingerprint"] == "a" * 64
    assert result["validation_metrics"]["accuracy"] == 0.75

    assert result["model_sha256"] == file_sha256(tmp_path / saved / "model.joblib")

    assert result["library_versions"] == library_versions()


@pytest.mark.parametrize(
    "name",
    ["../outside", "version1", "v1", "latest"],
)
def test_invalid_version_names(
    tmp_path,
    model,
    metadata,
    name,
):
    registry = ModelRegistry(tmp_path)

    with pytest.raises(
        RegistryError,
        match="Invalid model version",
    ):
        registry.save(model, metadata, name)


def test_invalid_metadata_is_refused(
    tmp_path,
    model,
    metadata,
):
    registry = ModelRegistry(tmp_path)

    saved = registry.save(model, metadata)

    path = tmp_path / saved / "metadata.json"

    path.write_text(
        "invalid JSON",
        encoding="utf-8",
    )

    with pytest.raises(
        RegistryError,
        match="Cannot read metadata",
    ):
        registry.load(saved)
