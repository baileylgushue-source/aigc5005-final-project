"""Check training configuration and experiment records without training a model."""

import json
import runpy
import sys
from pathlib import Path

import pytest
import yaml

from pii_detector.tracking import record_run

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("alternate", [False, True], ids=["default", "override"])
def test_training_uses_configured_seed_and_paths(tmp_path, monkeypatch, alternate):
    config = ROOT / "configs" / "base.yaml"
    expected = yaml.safe_load(config.read_text(encoding="utf-8"))
    monkeypatch.delenv("PII_CONFIG", raising=False)
    if alternate:
        expected["split"]["seed"] += 1
        for name in ("reports", "models", "registry"):
            expected["paths"][name] = str(tmp_path / name)
        config = tmp_path / "alternate.yaml"
        config.write_text(yaml.safe_dump(expected), encoding="utf-8")
        monkeypatch.setenv("PII_CONFIG", str(config))

    # Isolate train.py's import path change and skip its __main__ training block.
    monkeypatch.setattr(sys, "path", sys.path.copy())
    training = runpy.run_path(str(ROOT / "train.py"))
    assert training["SEED"] == expected["split"]["seed"]
    for name in ("reports", "models", "registry"):
        assert training[name.upper()] == ROOT / expected["paths"][name]


def test_record_run_saves_experiment_details(tmp_path):
    settings = {"split": {"seed": 42}, "decision_threshold": 0.25}
    metrics = {"precision": 0.81, "recall": 0.96}
    path = record_run(
        tmp_path,
        approach="Logistic regression",
        split="test",
        settings=settings,
        training_data_fingerprint="sample-fingerprint",
        metrics=metrics,
        artifact_path="registry/example/model.joblib",
    )
    record = json.loads(path.read_text(encoding="utf-8"))
    assert path.parent == tmp_path / "runs"
    assert record["approach"] == "Logistic regression"
    assert record["evaluation_split"] == "test"
    assert record["settings"] == settings
    assert record["training_data_fingerprint"] == "sample-fingerprint"
    assert record["metrics"] == metrics
    assert record["artifact_path"] == "registry/example/model.joblib"
    assert record["recorded_at"]


def test_repeated_runs_keep_separate_results(tmp_path):
    details = {
        "approach": "Logistic regression",
        "split": "validation",
        "settings": {"split": {"seed": 42}},
        "training_data_fingerprint": "sample-fingerprint",
    }
    first = record_run(tmp_path, metrics={"f1": 0.80}, **details)
    second = record_run(tmp_path, metrics={"f1": 0.85}, **details)

    assert first != second
    original = json.loads(first.read_text(encoding="utf-8"))
    latest = json.loads(second.read_text(encoding="utf-8"))
    assert original["run_id"] != latest["run_id"]
    assert original["metrics"] == {"f1": 0.80}
    assert latest["metrics"] == {"f1": 0.85}
