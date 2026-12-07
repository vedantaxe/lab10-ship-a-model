"""Tests for reproducible and leakage-free data preparation."""

import re

import pandas as pd
import pytest

from bike_data import FEATURES, TARGET
from stationwatch.config import Config
from stationwatch.data import (
    load_data,
    resplit_development,
    split_data,
    training_fingerprint,
)


@pytest.fixture(scope="module")
def primary_split():
    return split_data(Config(seed=42))


def test_original_dataset():
    frame = load_data()

    assert frame.shape == (6000, 9)
    assert list(frame.columns) == FEATURES + [TARGET]
    assert frame.isna().sum().sum() == 0
    assert set(frame[TARGET].unique()) == {0, 1}


def test_split_sizes(primary_split):
    assert len(primary_split.train) == 3600
    assert len(primary_split.validation) == 1200
    assert len(primary_split.test) == 1200


def test_split_partitions_do_not_overlap(primary_split):
    train = set(primary_split.train.index)
    validation = set(primary_split.validation.index)
    test = set(primary_split.test.index)

    assert train.isdisjoint(validation)
    assert train.isdisjoint(test)
    assert validation.isdisjoint(test)

    assert train | validation | test == set(range(6000))


def test_stratified_class_distribution(primary_split):
    original_rate = load_data()[TARGET].mean()

    for partition in (
        primary_split.train,
        primary_split.validation,
        primary_split.test,
    ):
        assert abs(partition[TARGET].mean() - original_rate) < 0.002


def test_same_seed_reproduces_split(primary_split):
    repeated = split_data(Config(seed=42))

    pd.testing.assert_frame_equal(
        primary_split.train,
        repeated.train,
    )
    pd.testing.assert_frame_equal(
        primary_split.validation,
        repeated.validation,
    )
    pd.testing.assert_frame_equal(
        primary_split.test,
        repeated.test,
    )

    assert primary_split.fingerprint == repeated.fingerprint


def test_different_seed_changes_fingerprint(primary_split):
    different = split_data(Config(seed=123))

    assert primary_split.fingerprint != different.fingerprint
    assert set(primary_split.train.index) != set(different.train.index)


def test_fingerprint_is_valid_sha256(primary_split):
    assert re.fullmatch(
        r"[0-9a-f]{64}",
        primary_split.fingerprint,
    )


def test_fingerprint_ignores_row_order(primary_split):
    shuffled = primary_split.train.sample(
        frac=1,
        random_state=42,
    )

    assert training_fingerprint(shuffled) == primary_split.fingerprint


def test_fingerprint_detects_changed_data(primary_split):
    modified = primary_split.train.copy()
    first_index = modified.index[0]

    modified.loc[first_index, "temp_c"] += 1.0

    assert training_fingerprint(modified) != primary_split.fingerprint


def test_features_and_targets(primary_split):
    assert list(primary_split.X_train.columns) == FEATURES
    assert list(primary_split.X_validation.columns) == FEATURES
    assert list(primary_split.X_test.columns) == FEATURES

    assert primary_split.X_train.shape == (3600, 8)
    assert primary_split.X_validation.shape == (1200, 8)
    assert primary_split.X_test.shape == (1200, 8)

    assert primary_split.y_train.name == TARGET
    assert primary_split.y_validation.name == TARGET
    assert primary_split.y_test.name == TARGET


@pytest.mark.parametrize("seed", [42, 123, 2026])
def test_development_resplit_preserves_test(primary_split, seed):
    repeated = resplit_development(
        primary_split,
        Config(seed=seed),
    )

    pd.testing.assert_frame_equal(
        primary_split.test,
        repeated.test,
    )

    train = set(repeated.train.index)
    validation = set(repeated.validation.index)
    test = set(repeated.test.index)

    assert len(train) == 3600
    assert len(validation) == 1200
    assert train.isdisjoint(validation)
    assert train.isdisjoint(test)
    assert validation.isdisjoint(test)

    original_development = set(primary_split.train.index) | set(
        primary_split.validation.index
    )

    assert train | validation == original_development


def test_development_resplit_changes_fingerprint(primary_split):
    first = resplit_development(
        primary_split,
        Config(seed=42),
    )
    second = resplit_development(
        primary_split,
        Config(seed=123),
    )

    assert first.fingerprint != second.fingerprint
