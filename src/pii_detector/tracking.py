"""Save experiment results as individual JSON records."""

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def record_run(
    reports_dir: Path,
    *,
    approach: str,
    split: str,
    settings: dict,
    training_data_fingerprint: str,
    metrics: dict,
    artifact_path: str | None = None,
) -> Path:
    """Write a completed experiment record and return its path."""
    runs_dir = reports_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    recorded_at = datetime.now(timezone.utc)
    run_id = uuid4().hex
    record = {
        "run_id": run_id,
        "recorded_at": recorded_at.isoformat(),
        "approach": approach,
        "evaluation_split": split,
        "settings": settings,
        "training_data_fingerprint": training_data_fingerprint,
        "metrics": metrics,
        "artifact_path": artifact_path,
    }

    filename = f"{recorded_at:%Y%m%dT%H%M%SZ}-{run_id}.json"
    record_path = runs_dir / filename
    with record_path.open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2, allow_nan=False)
        file.write("\n")

    return record_path