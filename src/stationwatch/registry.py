"""Versioned model storage with metadata and integrity verification."""

import hashlib
import json
import platform
import re
import shutil
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import joblib


class RegistryError(RuntimeError):
    """Raised when a registry operation fails."""


def file_sha256(path: str | Path) -> str:
    """Calculate the SHA-256 hash of a file."""
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)

    return digest.hexdigest()


def library_versions() -> dict:
    """Record the runtime and relevant dependency versions."""
    packages = (
        "numpy",
        "pandas",
        "scikit-learn",
        "joblib",
        "PyYAML",
        "gradio",
    )

    versions = {package: version(package) for package in packages}

    versions["python"] = platform.python_version()

    return versions


class ModelRegistry:
    """Save and load immutable model versions."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def available_versions(self) -> list[str]:
        """Return registered model versions in numerical order."""
        versions = [
            path.name
            for path in self.root.iterdir()
            if path.is_dir()
            and re.fullmatch(r"v\d{4,}", path.name)
            and (path / "model.joblib").is_file()
            and (path / "metadata.json").is_file()
        ]

        return sorted(
            versions,
            key=lambda name: int(name[1:]),
        )

    def next_version(self) -> str:
        """Determine the next unused version identifier."""
        numbers = [
            int(path.name[1:])
            for path in self.root.iterdir()
            if re.fullmatch(r"v\d{4,}", path.name)
        ]

        number = max(numbers, default=0) + 1

        return f"v{number:04d}"

    def resolve_version(self, model_version="latest") -> str:
        """Resolve an explicit version or the latest version."""
        available = self.available_versions()

        if model_version == "latest" and available:
            return available[-1]

        if model_version in available:
            return model_version

        names = ", ".join(available) or "none"

        raise RegistryError(
            f"Model version {model_version!r} not found. Available versions: {names}"
        )

    def save(
        self,
        model,
        metadata: dict,
        model_version: str | None = None,
    ) -> str:
        """Save a new model without overwriting existing versions."""
        model_version = model_version or self.next_version()

        if not re.fullmatch(r"v\d{4,}", model_version):
            raise RegistryError(f"Invalid model version: {model_version!r}")

        directory = self.root / model_version

        try:
            directory.mkdir(exist_ok=False)
        except FileExistsError as exc:
            raise RegistryError(
                f"Model version {model_version} already exists"
            ) from exc

        try:
            model_path = directory / "model.joblib"

            joblib.dump(
                model,
                model_path,
                compress=3,
            )

            saved_metadata = dict(metadata)

            saved_metadata.update(
                {
                    "version": model_version,
                    "created_at": datetime.now(UTC).isoformat(),
                    "model_file": "model.joblib",
                    "model_sha256": file_sha256(model_path),
                    "library_versions": library_versions(),
                }
            )

            metadata_path = directory / "metadata.json"

            metadata_path.write_text(
                json.dumps(
                    saved_metadata,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
                + "\n",
                encoding="utf-8",
            )

        except Exception:
            shutil.rmtree(directory)
            raise

        return model_version

    def read_metadata(self, model_version="latest") -> dict:
        """Read metadata for a registered version."""
        resolved = self.resolve_version(model_version)

        path = self.root / resolved / "metadata.json"

        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RegistryError(f"Cannot read metadata for {resolved}: {exc}") from exc

        if not isinstance(metadata, dict):
            raise RegistryError(f"Invalid metadata for {resolved}")

        if metadata.get("version") != resolved:
            raise RegistryError(f"Metadata version mismatch for {resolved}")

        return metadata

    def load(self, model_version="latest"):
        """Verify model integrity before deserialization."""
        resolved = self.resolve_version(model_version)

        metadata = self.read_metadata(resolved)

        model_path = self.root / resolved / "model.joblib"

        expected_hash = metadata.get("model_sha256")
        actual_hash = file_sha256(model_path)

        if expected_hash != actual_hash:
            raise RegistryError(
                f"Integrity check failed for {resolved}: model SHA-256 mismatch"
            )

        try:
            model = joblib.load(model_path)
        except Exception as exc:
            raise RegistryError(f"Cannot load model {resolved}: {exc}") from exc

        return model, metadata
