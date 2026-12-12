import json

import pytest

from pii_detector.registry import load_model, save_model


def test_saving_twice_keeps_both_versions(tmp_path, monkeypatch):
    model = {"threshold": 0.25}
    details = {
        "approach": "Registry test fixture",
        "threshold": 0.25,
        "settings": {"split": {"seed": 42}},
        "training_data_fingerprint": "test-fixture",
        "validation_metrics": {"f1": 0.8},
        "test_metrics": {"precision": 0.75, "recall": 0.9, "f1": 0.82},
    }

    first = save_model(tmp_path, model, **details)
    second = save_model(tmp_path, model, **details)

    assert first.parent != second.parent
    assert first.is_file()
    assert second.is_file()

    metadata = json.loads((first.parent / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["training_data_fingerprint"] == "test-fixture"
    assert metadata["threshold"] == 0.25
    assert (first.parent / "MODEL_CARD.md").is_file()

    monkeypatch.setenv("PII_MODEL_VERSION", first.parent.name)
    assert load_model(tmp_path) == model


@pytest.mark.parametrize("model_version", ["", "..", "../other", r"..\other"])
def test_invalid_version_is_rejected(tmp_path, model_version):
    with pytest.raises(ValueError, match="valid registry version"):
        load_model(tmp_path, model_version)


def test_missing_version_has_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="unavailable"):
        load_model(tmp_path, "missing-version")
