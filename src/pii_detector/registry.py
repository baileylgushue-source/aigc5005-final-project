"""Save and load versioned PII detector models."""

import hashlib
import json
import os
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import joblib


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def save_model(
    registry_dir: Path,
    model,
    *,
    approach: str,
    threshold: float,
    settings: dict,
    training_data_fingerprint: str,
    validation_metrics: dict,
    test_metrics: dict | None,
) -> Path:
    """Save a new version and return its model file path."""
    now = datetime.now(UTC)
    model_version = f"{now:%Y%m%dT%H%M%SZ}-{uuid4().hex}"
    registry_dir.mkdir(parents=True, exist_ok=True)

    # Publish the version after all three files have been written.
    staging_dir = registry_dir / f".{model_version}"
    staging_dir.mkdir()
    model_path = staging_dir / "model.joblib"
    joblib.dump(model, model_path)

    metadata = {
        "version": model_version,
        "created_at": now.isoformat(),
        "approach": approach,
        "threshold": threshold,
        "settings": settings,
        "training_data_fingerprint": training_data_fingerprint,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "model_sha256": _sha256(model_path),
        "library_versions": {
            name: version(name)
            for name in ("joblib", "numpy", "pandas", "scikit-learn", "torch")
        },
    }
    (staging_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    label = "Validation" if test_metrics is None else "Test"
    scores = validation_metrics if test_metrics is None else test_metrics
    note = "No test evaluation for this version.\n\n" if test_metrics is None else ""
    card = (
        "# PII detector model card\n\n"
        "## Intended use\n\n"
        "Flag text for human privacy review before sharing.\n\n"
        "## Model\n\n"
        f"{approach}, version `{model_version}`. "
        f"Validation-selected threshold `{threshold}`.\n\n"
        "## Data\n\n"
        "AdvPIIBench is a synthetic benchmark used as a stand-in for "
        "nonprofit documents.\n\n"
        f"Training data SHA-256: `{training_data_fingerprint}`.\n\n"
        "## Results\n\n"
        f"- {label} precision: {scores['precision']:.4f}\n"
        f"- {label} recall: {scores['recall']:.4f}\n"
        f"- {label} F1: {scores['f1']:.4f}\n\n"
        f"{note}"
        "## Limits\n\n"
        "The benchmark contains synthetic English prompts. "
        "Performance on real nonprofit documents remains unverified. "
        "Use the prediction to support human review.\n"
    )
    (staging_dir / "MODEL_CARD.md").write_text(card, encoding="utf-8")

    version_dir = registry_dir / model_version
    staging_dir.rename(version_dir)
    return version_dir / "model.joblib"


def load_model(registry_dir: Path, model_version: str | None = None):
    """Load and verify a model from the team's trusted registry."""
    if model_version is None:
        model_version = os.environ.get("PII_MODEL_VERSION")

    if (
        not model_version
        or model_version.startswith(".")
        or "/" in model_version
        or "\\" in model_version
        or ":" in model_version
    ):
        raise ValueError("Set PII_MODEL_VERSION to a valid registry version.")

    version_dir = registry_dir / model_version
    model_path = version_dir / "model.joblib"
    metadata_path = version_dir / "metadata.json"
    if not model_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"Model version '{model_version}' is unavailable.")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if _sha256(model_path) != metadata["model_sha256"]:
        raise ValueError(f"Model version '{model_version}' failed its hash check.")

    return joblib.load(model_path)
