"""Finalize selected models and evaluate the held-out test set once."""

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from stationwatch.config import Config
from stationwatch.data import split_data
from stationwatch.registry import ModelRegistry
from stationwatch.tracking import get_git_commit
from stationwatch.train import evaluate_model, train_model


class FinalizationError(RuntimeError):
    """Raised when final model preparation cannot proceed."""


def read_selection(reports_dir):
    """Load the completed validation-based selection."""
    path = Path(reports_dir) / "selection.json"

    if not path.is_file():
        raise FinalizationError(
            "selection.json is missing. Run the experiment sweep first."
        )

    return json.loads(path.read_text(encoding="utf-8"))


def read_alternative(reports_dir, selected_run):
    """Choose the best-F1 candidate from the other model family."""
    path = Path(reports_dir) / "results.csv"

    if not path.is_file():
        raise FinalizationError(
            "results.csv is missing. Run the experiment sweep first."
        )

    results = pd.read_csv(path)

    candidates = results[
        (results["stage"] == "sweep")
        & (results["model_type"] != selected_run["model_type"])
    ]

    if candidates.empty:
        raise FinalizationError("No alternative model family is available.")

    return candidates.sort_values(
        ["val_f1", "val_average_precision"],
        ascending=False,
    ).iloc[0]


def config_from_row(row):
    """Reconstruct a validated configuration from a CSV record."""
    return Config(
        seed=int(row["config_seed"]),
        model_type=str(row["config_model_type"]),
        logistic_c=float(row["config_logistic_c"]),
        forest_max_depth=int(row["config_forest_max_depth"]),
        forest_n_estimators=int(row["config_forest_n_estimators"]),
        warning_threshold=float(row["config_warning_threshold"]),
        runs_dir=str(row["config_runs_dir"]),
        registry_dir=str(row["config_registry_dir"]),
    )


def verify_reproduction(
    actual_metrics,
    expected_metrics,
    actual_fingerprint,
    expected_fingerprint,
):
    """Reject models that do not reproduce recorded experiments."""
    if actual_fingerprint != expected_fingerprint:
        raise FinalizationError(
            "Training-data fingerprint does not match the recorded run."
        )

    for name, expected in expected_metrics.items():
        actual = actual_metrics.get(name)

        if actual is None or not math.isclose(
            float(actual),
            float(expected),
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise FinalizationError(
                f"Validation metric mismatch for {name}: "
                f"expected {expected}, received {actual}"
            )


def ensure_not_finalized(registry, reports_dir):
    """Prevent overwriting versions or repeating final evaluation."""
    reports_dir = Path(reports_dir)

    if (reports_dir / "final.json").exists():
        raise FinalizationError(
            "Final test evaluation already exists. "
            "Refusing to evaluate the test set again."
        )

    if (reports_dir / "finalization.lock").exists():
        raise FinalizationError(
            "A finalization attempt has already started. "
            "Inspect its artifacts before proceeding."
        )

    if any((registry.root / name).exists() for name in ("v0001", "v0002")):
        raise FinalizationError(
            "Target model versions already exist. "
            "Refusing to overwrite registered models."
        )


def finalize_models(reports_dir="reports"):
    """Register two versions and evaluate only the selected model."""
    reports_dir = Path(reports_dir)

    selection = read_selection(reports_dir)
    selected_run = selection["selected_run"]

    selected_config = Config(**selection["selected_settings"])

    registry = ModelRegistry(selected_config.registry_dir)

    ensure_not_finalized(
        registry,
        reports_dir,
    )

    alternative_row = read_alternative(
        reports_dir,
        selected_run,
    )

    alternative_config = config_from_row(alternative_row)

    if alternative_config.seed != selected_config.seed:
        raise FinalizationError(
            "Alternative and selected models use different split seeds."
        )

    data = split_data(selected_config)

    print("STATIONWATCH FINAL MODEL PREPARATION")
    print(f"Training fingerprint: {data.fingerprint}")
    print()

    alternative_model, alternative_metrics = train_model(
        alternative_config,
        data,
    )

    alternative_expected = {
        name: float(alternative_row[f"val_{name}"]) for name in alternative_metrics
    }

    verify_reproduction(
        alternative_metrics,
        alternative_expected,
        data.fingerprint,
        alternative_row["data_fingerprint"],
    )

    selected_model, selected_metrics = train_model(
        selected_config,
        data,
    )

    verify_reproduction(
        selected_metrics,
        selected_run["validation_metrics"],
        data.fingerprint,
        selected_run["data_fingerprint"],
    )

    print("[PASS] Alternative validation metrics reproduced")
    print("[PASS] Selected validation metrics reproduced")
    print("[PASS] Training fingerprint verified")

    baseline_metrics = selection["baseline"]["validation_metrics"]

    common_metadata = {
        "data_fingerprint": data.fingerprint,
        "git_commit": get_git_commit(),
        "selection_metric": selection["selection_metric"],
        "baseline_validation_metrics": baseline_metrics,
        "data_sizes": {
            "train": len(data.train),
            "validation": len(data.validation),
            "test": len(data.test),
        },
    }

    alternative_metadata = {
        **common_metadata,
        "model_type": alternative_config.model_type,
        "settings": {key: value for key, value in vars(alternative_config).items()},
        "source_run_id": str(alternative_row["run_id"]),
        "source_git_commit": str(alternative_row["git_commit"]),
        "source_run_name": str(alternative_row["run_name"]),
        "validation_metrics": alternative_metrics,
        "test_evaluated": False,
        "purpose": "Alternative validation-only candidate",
    }

    # Exclusive creation prevents accidental repeated finalization.
    lock_path = reports_dir / "finalization.lock"

    try:
        with lock_path.open(
            "x",
            encoding="utf-8",
        ) as file:
            file.write("Finalization started.\n")
    except FileExistsError as exc:
        raise FinalizationError("Finalization has already started.") from exc

    first_version = registry.save(
        alternative_model,
        alternative_metadata,
        model_version="v0001",
    )

    print(f"[PASS] Saved {first_version}")
    print("[PASS] Alternative model not evaluated on test data")

    # The only official held-out test evaluation.
    test_metrics = evaluate_model(
        selected_model,
        data.X_test,
        data.y_test,
        threshold=selected_config.warning_threshold,
    )

    selected_metadata = {
        **common_metadata,
        "model_type": selected_config.model_type,
        "settings": selection["selected_settings"],
        "source_run_id": selected_run["run_id"],
        "source_git_commit": selected_run["git_commit"],
        "source_run_name": selected_run["run_name"],
        "validation_metrics": selected_metrics,
        "test_metrics": test_metrics,
        "test_evaluated": True,
        "stability": selection["stability"],
        "tied_candidates": selection["tied_candidates"],
        "tie_tolerance": selection["tie_tolerance"],
        "tie_break_rule": selection["tie_break_rule"],
        "purpose": "Selected deployment model",
    }

    second_version = registry.save(
        selected_model,
        selected_metadata,
        model_version="v0002",
    )

    final_metadata = registry.read_metadata(second_version)

    final_report = {
        "selected_version": second_version,
        "alternative_version": first_version,
        "selected_run": selected_run["run_name"],
        "selection_metric": selection["selection_metric"],
        "settings": selection["selected_settings"],
        "data_fingerprint": data.fingerprint,
        "data_sizes": common_metadata["data_sizes"],
        "baseline_validation_metrics": baseline_metrics,
        "validation_metrics": selected_metrics,
        "test_metrics": test_metrics,
        "test_evaluated": True,
        "test_evaluations": 1,
        "stability": selection["stability"],
        "model_sha256": final_metadata["model_sha256"],
        "library_versions": final_metadata["library_versions"],
        "git_commit": common_metadata["git_commit"],
    }

    report_path = reports_dir / "final.json"

    with report_path.open(
        "x",
        encoding="utf-8",
    ) as file:
        json.dump(
            final_report,
            file,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        file.write("\n")

    lock_path.unlink()

    print(f"[PASS] Saved {second_version}")
    print("[PASS] Final test evaluation completed once")
    print()
    print("FINAL HELD-OUT TEST METRICS")
    print(
        json.dumps(
            test_metrics,
            indent=2,
        )
    )
    print()
    print(f"Final report: {report_path}")

    return final_report


def main(argv=None):
    """Run final model preparation from the command line."""
    parser = argparse.ArgumentParser(description="Finalize StationWatch model versions")

    parser.add_argument(
        "--reports-dir",
        default="reports",
    )

    args = parser.parse_args(argv)

    try:
        finalize_models(args.reports_dir)
    except FinalizationError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
