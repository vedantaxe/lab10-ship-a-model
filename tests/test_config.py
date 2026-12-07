"""Tests for configuration validation and precedence."""

from dataclasses import FrozenInstanceError

import pytest

from stationwatch.config import Config, ConfigError, load_config


@pytest.mark.parametrize(
    ("file_seed", "env_seed", "override_seed", "expected"),
    [
        (None, None, None, 42),
        (100, None, None, 100),
        (100, "200", None, 200),
        (100, "200", 300, 300),
        (None, "200", None, 200),
        (None, None, 300, 300),
    ],
)
def test_configuration_precedence(
    tmp_path,
    file_seed,
    env_seed,
    override_seed,
    expected,
):
    path = None

    if file_seed is not None:
        path = tmp_path / "config.yaml"
        path.write_text(f"seed: {file_seed}\n", encoding="utf-8")

    environment = {}
    if env_seed is not None:
        environment["STATIONWATCH_SEED"] = env_seed

    overrides = {}
    if override_seed is not None:
        overrides["seed"] = override_seed

    config = load_config(
        yaml_path=path,
        environ=environment,
        overrides=overrides,
    )

    assert config.seed == expected


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("seed", -1),
        ("seed", 1.5),
        ("seed", True),
        ("seed", 2**32),
        ("model_type", "unknown"),
        ("logistic_c", 0),
        ("logistic_c", -1),
        ("logistic_c", float("nan")),
        ("logistic_c", float("inf")),
        ("forest_max_depth", 0),
        ("forest_n_estimators", 0),
        ("warning_threshold", 0),
        ("warning_threshold", 1),
        ("warning_threshold", 1.5),
        ("warning_threshold", float("nan")),
        ("runs_dir", ""),
        ("registry_dir", ""),
    ],
)
def test_invalid_settings(setting, value):
    with pytest.raises(ConfigError, match=setting):
        load_config(overrides={setting: value}, environ={})


def test_unknown_yaml_setting(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("sead: 42\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="Unknown setting.*sead"):
        load_config(path, environ={})


def test_unknown_environment_setting():
    with pytest.raises(ConfigError, match="Unknown setting.*sead"):
        load_config(environ={"STATIONWATCH_SEAD": "42"})


def test_unknown_override_setting():
    with pytest.raises(ConfigError, match="Unknown setting.*sead"):
        load_config(overrides={"sead": 42}, environ={})


def test_configuration_is_frozen():
    config = Config()

    with pytest.raises(FrozenInstanceError):
        config.seed = 100


def test_environment_type_conversion():
    config = load_config(
        environ={
            "STATIONWATCH_SEED": "123",
            "STATIONWATCH_LOGISTIC_C": "0.1",
            "STATIONWATCH_WARNING_THRESHOLD": "0.4",
            "STATIONWATCH_FOREST_N_ESTIMATORS": "50",
        }
    )

    assert config.seed == 123
    assert config.logistic_c == 0.1
    assert config.warning_threshold == 0.4
    assert config.forest_n_estimators == 50


def test_missing_configuration_file(tmp_path):
    with pytest.raises(ConfigError, match="Cannot read configuration file"):
        load_config(tmp_path / "missing.yaml", environ={})


def test_invalid_yaml_structure(tmp_path):
    path = tmp_path / "invalid.yaml"
    path.write_text("- seed\n- model_type\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="must contain a mapping"):
        load_config(path, environ={})


def test_direct_configuration_validation():
    with pytest.raises(ConfigError, match="warning_threshold"):
        Config(warning_threshold=2.0)
