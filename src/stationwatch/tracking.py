"""Append-only experiment tracking and validation-based run selection."""

import json
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from stationwatch.config import Config
from stationwatch.train import SELECTION_METRIC


def get_git_commit() -> str:
    """Return the current Git commit or unknown."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )

        return result.stdout.strip() or "unknown"

    except (OSError, subprocess.SubprocessError):
        return "unknown"


def create_run_record(
    config: Config,
    fingerprint: str,
    metrics: dict,
    run_name: str,
    stage: str = "sweep",
    model_type: str | None = None,
) -> dict:
    """Create an auditable validation-only experiment record."""
    return {
        "run_id": uuid4().hex,
        "timestamp": datetime.now(UTC).isoformat(),
        "run_name": run_name,
        "stage": stage,
        "model_type": model_type or config.model_type,
        "settings": asdict(config),
        "data_fingerprint": fingerprint,
        "git_commit": get_git_commit(),
        "selection_metric": SELECTION_METRIC,
        "validation_metrics": dict(metrics),
    }


class RunTracker:
    """Store and retrieve experiment records in JSON Lines format."""

    def __init__(self, runs_dir: str | Path):
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
        self.path = self.runs_dir / "runs.jsonl"

    def log_run(self, record: dict) -> None:
        """Append one experiment without overwriting earlier runs."""
        with self.path.open(
            "a",
            encoding="utf-8",
        ) as file:
            file.write(
                json.dumps(
                    record,
                    sort_keys=True,
                    allow_nan=False,
                )
                + "\n"
            )

    def read_runs(self) -> list[dict]:
        """Read all recorded experiments."""
        if not self.path.exists():
            return []

        with self.path.open(
            "r",
            encoding="utf-8",
        ) as file:
            return [json.loads(line) for line in file if line.strip()]

    def best_run(
        self,
        metric: str = SELECTION_METRIC,
        stage: str = "sweep",
    ) -> dict:
        """Find the highest-scoring eligible validation run."""
        candidates = [
            record
            for record in self.read_runs()
            if record["stage"] == stage and record["model_type"] != "baseline"
        ]

        if not candidates:
            raise ValueError(f"No eligible runs found for stage {stage!r}")

        return max(
            candidates,
            key=lambda record: record["validation_metrics"][metric],
        )
