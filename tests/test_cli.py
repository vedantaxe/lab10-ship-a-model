"""Tests for experiment generation and CLI model selection."""

import pytest

from stationwatch.cli import (
    build_parser,
    experiment_configs,
    flatten_record,
    main,
    select_candidate,
)
from stationwatch.config import Config
from stationwatch.tracking import create_run_record


def make_candidate(name, score, config):
    return create_run_record(
        config=config,
        fingerprint="a" * 64,
        metrics={"average_precision": score},
        run_name=name,
    )


def test_sweep_contains_six_candidates():
    candidates = experiment_configs(Config())

    assert len(candidates) == 6

    names = [name for name, _ in candidates]
    assert len(set(names)) == 6

    logistic = [config for _, config in candidates if config.model_type == "logistic"]

    forest = [config for _, config in candidates if config.model_type == "forest"]

    assert len(logistic) == 3
    assert len(forest) == 3

    assert {c.logistic_c for c in logistic} == {
        0.01,
        0.1,
        1.0,
    }

    assert {c.forest_max_depth for c in forest} == {
        5,
        10,
        20,
    }


def test_selection_prefers_clear_winner():
    logistic = make_candidate(
        "logistic",
        0.75,
        Config(),
    )

    forest = make_candidate(
        "forest",
        0.85,
        Config(model_type="forest"),
    )

    selected, tied = select_candidate([logistic, forest])

    assert selected["run_name"] == "forest"
    assert len(tied) == 1


def test_selection_prefers_simpler_tied_model():
    logistic = make_candidate(
        "logistic",
        0.848,
        Config(),
    )

    forest = make_candidate(
        "forest",
        0.850,
        Config(model_type="forest"),
    )

    selected, tied = select_candidate([logistic, forest])

    assert selected["run_name"] == "logistic"
    assert len(tied) == 2


def test_selection_prefers_shallower_forest():
    shallow = make_candidate(
        "shallow",
        0.848,
        Config(
            model_type="forest",
            forest_max_depth=5,
        ),
    )

    deep = make_candidate(
        "deep",
        0.850,
        Config(
            model_type="forest",
            forest_max_depth=20,
        ),
    )

    selected, _ = select_candidate([shallow, deep])

    assert selected["run_name"] == "shallow"


def test_selection_rejects_empty_candidates():
    with pytest.raises(
        ValueError,
        match="No candidate experiments",
    ):
        select_candidate([])


def test_flatten_record():
    record = make_candidate(
        "example",
        0.80,
        Config(),
    )

    row = flatten_record(record)

    assert row["config_seed"] == 42
    assert row["val_average_precision"] == 0.80
    assert row["data_fingerprint"] == "a" * 64
    assert "validation_metrics" not in row
    assert "settings" not in row


def test_cli_parses_overrides():
    parser = build_parser()

    args = parser.parse_args(
        [
            "sweep",
            "--seed",
            "123",
            "--warning-threshold",
            "0.4",
        ]
    )

    assert args.command == "sweep"
    assert args.seed == 123
    assert args.warning_threshold == 0.4


def test_cli_rejects_unknown_argument():
    parser = build_parser()

    with pytest.raises(SystemExit) as error:
        parser.parse_args(["sweep", "--sead", "123"])

    assert error.value.code == 2


def test_cli_configuration_precedence(
    tmp_path,
    monkeypatch,
):
    path = tmp_path / "config.yaml"

    path.write_text(
        "seed: 100\n",
        encoding="utf-8",
    )

    monkeypatch.setenv(
        "STATIONWATCH_SEED",
        "200",
    )

    captured = {}

    def fake_sweep(config, reports_dir):
        captured["config"] = config
        captured["reports_dir"] = reports_dir

    monkeypatch.setattr(
        "stationwatch.cli.run_sweep",
        fake_sweep,
    )

    main(
        [
            "sweep",
            "--config",
            str(path),
            "--seed",
            "300",
        ]
    )

    assert captured["config"].seed == 300
