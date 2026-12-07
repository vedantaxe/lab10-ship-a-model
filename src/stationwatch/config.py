"""Validated configuration and configuration precedence for StationWatch."""

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path

import yaml


class ConfigError(ValueError):
    """Raised when a configuration setting is invalid."""


@dataclass(frozen=True)
class Config:
    """Immutable and validated project settings."""

    seed: int = 42
    model_type: str = "logistic"
    logistic_c: float = 1.0
    forest_max_depth: int = 10
    forest_n_estimators: int = 100
    warning_threshold: float = 0.5
    runs_dir: str = "runs"
    registry_dir: str = "registry"

    def __post_init__(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ConfigError("seed must be an integer between 0 and 2**32 - 1")

        if self.model_type not in ("logistic", "forest"):
            raise ConfigError("model_type must be 'logistic' or 'forest'")

        if (
            type(self.logistic_c) not in (int, float)
            or not math.isfinite(self.logistic_c)
            or self.logistic_c <= 0
        ):
            raise ConfigError("logistic_c must be a finite positive number")

        if type(self.forest_max_depth) is not int or self.forest_max_depth < 1:
            raise ConfigError("forest_max_depth must be a positive integer")

        if type(self.forest_n_estimators) is not int or self.forest_n_estimators < 1:
            raise ConfigError("forest_n_estimators must be a positive integer")

        if (
            type(self.warning_threshold) not in (int, float)
            or not math.isfinite(self.warning_threshold)
            or not 0 < self.warning_threshold < 1
        ):
            raise ConfigError("warning_threshold must be between 0 and 1")

        for name in ("runs_dir", "registry_dir"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ConfigError(f"{name} must be a non-empty folder path")


def _convert_setting(name: str, value):
    """Convert a setting to its expected type without silent truncation."""
    integer_fields = {
        "seed",
        "forest_max_depth",
        "forest_n_estimators",
    }
    float_fields = {"logistic_c", "warning_threshold"}

    try:
        if name in integer_fields:
            if type(value) is int:
                return value
            if isinstance(value, str):
                return int(value)
            raise ValueError("expected an integer")

        if name in float_fields:
            if type(value) in (int, float) or isinstance(value, str):
                return float(value)
            raise ValueError("expected a number")

        if not isinstance(value, str):
            raise ValueError("expected a string")

        return value

    except (TypeError, ValueError, OverflowError) as exc:
        raise ConfigError(f"Invalid value for {name}: {value!r}") from exc


def _merge_settings(
    destination: dict,
    incoming: Mapping,
    source: str,
) -> None:
    """Merge known settings and reject misspelled keys."""
    allowed = {field.name for field in fields(Config)}

    for name, value in incoming.items():
        if name not in allowed:
            raise ConfigError(f"Unknown setting {name!r} in {source}")

        destination[name] = _convert_setting(name, value)


def load_config(
    yaml_path: str | Path | None = None,
    overrides: Mapping | None = None,
    environ: Mapping | None = None,
) -> Config:
    """Load defaults, YAML, environment variables and explicit overrides."""
    settings = {}

    if yaml_path is not None:
        path = Path(yaml_path)

        try:
            content = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise ConfigError(f"Cannot read configuration file {path}: {exc}") from exc

        if content is None:
            content = {}

        if not isinstance(content, dict):
            raise ConfigError("YAML configuration must contain a mapping")

        _merge_settings(settings, content, str(path))

    environment = os.environ if environ is None else environ
    prefix = "STATIONWATCH_"

    environment_settings = {
        name[len(prefix) :].lower(): value
        for name, value in environment.items()
        if name.startswith(prefix)
    }

    _merge_settings(settings, environment_settings, "environment")

    if overrides is not None:
        _merge_settings(settings, overrides, "command-line overrides")

    return Config(**settings)
