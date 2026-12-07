"""Command-line interface and reproducible experiment sweeps."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

from stationwatch.config import Config, ConfigError, load_config
from stationwatch.data import resplit_development, split_data
from stationwatch.tracking import RunTracker, create_run_record
from stationwatch.train import (
    SELECTION_METRIC,
    train_baseline,
    train_model,
)

STABILITY_SEEDS = (42, 123, 2026)
TIE_TOLERANCE = 0.005


def experiment_configs(config: Config):
    """Generate six candidate model configurations."""
    candidates = []

    for value in (0.01, 0.1, 1.0):
        candidates.append(
            (
                f"logistic_c_{value:g}",
                replace(
                    config,
                    model_type="logistic",
                    logistic_c=value,
                ),
            )
        )

    for depth in (5, 10, 20):
        candidates.append(
            (
                f"forest_depth_{depth}",
                replace(
                    config,
                    model_type="forest",
                    forest_max_depth=depth,
                ),
            )
        )

    return candidates


def select_candidate(records):
    """Select by AP, preferring simpler models within the tie tolerance."""
    if not records:
        raise ValueError("No candidate experiments available")

    highest = max(record["validation_metrics"][SELECTION_METRIC] for record in records)

    tied = [
        record
        for record in records
        if highest - record["validation_metrics"][SELECTION_METRIC] <= TIE_TOLERANCE
    ]

    def complexity(record):
        settings = record["settings"]

        if record["model_type"] == "logistic":
            return (0, settings["logistic_c"])

        return (1, settings["forest_max_depth"])

    selected = min(tied, key=complexity)

    return selected, tied


def flatten_record(record):
    """Convert a nested experiment record into a CSV row."""
    row = {
        key: value
        for key, value in record.items()
        if key not in ("settings", "validation_metrics")
    }

    row.update({f"config_{key}": value for key, value in record["settings"].items()})

    row.update(
        {f"val_{key}": value for key, value in record["validation_metrics"].items()}
    )

    return row


def write_results(records, reports_dir):
    """Update the experiment results CSV."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    rows = [flatten_record(record) for record in records]

    pd.DataFrame(rows).to_csv(
        reports_dir / "results.csv",
        index=False,
    )


def record_experiment(
    tracker,
    records,
    reports_dir,
    config,
    data,
    name,
    stage,
    baseline=False,
):
    """Train, log and export one validation-only experiment."""
    if baseline:
        _, metrics = train_baseline(config, data)
        model_type = "baseline"
    else:
        _, metrics = train_model(config, data)
        model_type = config.model_type

    record = create_run_record(
        config=config,
        fingerprint=data.fingerprint,
        metrics=metrics,
        run_name=name,
        stage=stage,
        model_type=model_type,
    )

    tracker.log_run(record)
    records.append(record)

    write_results(records, reports_dir)

    print(
        f"{name}: "
        f"AP={metrics['average_precision']:.6f}, "
        f"ROC-AUC={metrics['roc_auc']:.6f}, "
        f"F1={metrics['f1']:.6f}"
    )

    return record


def run_sweep(config: Config, reports_dir="reports"):
    """Run baseline, six candidates and three stability experiments."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    tracker = RunTracker(config.runs_dir)
    records = []

    data = split_data(config)

    print("STATIONWATCH EXPERIMENT SWEEP")
    print(f"Primary seed: {config.seed}")
    print(f"Training fingerprint: {data.fingerprint}")
    print("Test evaluation: disabled")
    print()

    baseline = record_experiment(
        tracker,
        records,
        reports_dir,
        config,
        data,
        name="majority_baseline",
        stage="baseline",
        baseline=True,
    )

    candidates = []

    for name, candidate_config in experiment_configs(config):
        record = record_experiment(
            tracker,
            records,
            reports_dir,
            candidate_config,
            data,
            name=name,
            stage="sweep",
        )

        candidates.append(record)

    selected, tied = select_candidate(candidates)
    selected_config = Config(**selected["settings"])

    print()
    print("MODEL SELECTION")
    print(f"Selected run: {selected['run_name']}")
    print(f"Tie tolerance: {TIE_TOLERANCE}")
    print(
        "Effectively tied candidates:",
        ", ".join(record["run_name"] for record in tied),
    )

    stability_records = []

    seeds = tuple(dict.fromkeys((config.seed, *STABILITY_SEEDS)))[:3]

    print()
    print("SEED STABILITY")

    for seed in seeds:
        repeated_config = replace(
            selected_config,
            seed=seed,
        )

        if seed == config.seed:
            repeated_data = data
        else:
            repeated_data = resplit_development(
                data,
                repeated_config,
            )

        record = record_experiment(
            tracker,
            records,
            reports_dir,
            repeated_config,
            repeated_data,
            name=f"stability_seed_{seed}",
            stage="stability",
        )

        stability_records.append(record)

    scores = [
        record["validation_metrics"][SELECTION_METRIC] for record in stability_records
    ]

    summary = {
        "selection_metric": SELECTION_METRIC,
        "primary_seed": config.seed,
        "tie_tolerance": TIE_TOLERANCE,
        "tie_break_rule": (
            "Prefer logistic regression over forest; "
            "then prefer smaller C or shallower depth."
        ),
        "tied_candidates": [record["run_name"] for record in tied],
        "selected_run": selected,
        "selected_settings": asdict(selected_config),
        "baseline": baseline,
        "stability": {
            "seeds": list(seeds),
            "scores": scores,
            "mean": sum(scores) / len(scores),
            "minimum": min(scores),
            "maximum": max(scores),
            "range": max(scores) - min(scores),
        },
        "test_evaluated": False,
    }

    (reports_dir / "selection.json").write_text(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print("STABILITY SUMMARY")
    print(f"Mean AP: {summary['stability']['mean']:.6f}")
    print(f"Minimum AP: {min(scores):.6f}")
    print(f"Maximum AP: {max(scores):.6f}")
    print(f"AP range: {max(scores) - min(scores):.6f}")
    print(f"Experiments completed: {len(records)}")
    print(f"Results: {reports_dir / 'results.csv'}")
    print(f"Selection: {reports_dir / 'selection.json'}")
    print("Test set remains unevaluated.")

    return summary


def build_parser():
    """Construct the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="StationWatch model lifecycle commands"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    sweep = subparsers.add_parser(
        "sweep",
        help="Run validation-only model experiments",
    )

    sweep.add_argument("--config", default=None)
    sweep.add_argument("--seed", type=int)
    sweep.add_argument(
        "--model-type",
        choices=["logistic", "forest"],
    )
    sweep.add_argument("--logistic-c", type=float)
    sweep.add_argument("--forest-max-depth", type=int)
    sweep.add_argument("--forest-n-estimators", type=int)
    sweep.add_argument("--warning-threshold", type=float)
    sweep.add_argument("--runs-dir")
    sweep.add_argument("--registry-dir")
    sweep.add_argument("--reports-dir", default="reports")

    return parser


def main(argv=None):
    """Resolve configuration and execute the requested command."""
    parser = build_parser()
    args = parser.parse_args(argv)

    overrides = {
        key: value
        for key, value in vars(args).items()
        if key
        not in (
            "command",
            "config",
            "reports_dir",
        )
        and value is not None
    }

    try:
        config = load_config(
            yaml_path=args.config,
            overrides=overrides,
        )

        if args.command == "sweep":
            run_sweep(
                config,
                reports_dir=args.reports_dir,
            )

    except ConfigError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
