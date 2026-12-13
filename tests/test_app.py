from pathlib import Path

import pytest

from app import ROOT, check_text, load_detector


@pytest.mark.parametrize("text", [None, "", "  \n\t"])
def test_empty_input_stops_before_prediction(text):
    assert "Enter some text" in check_text(text, model=None)


def test_long_input_stops_before_prediction():
    assert "10,000" in check_text("a" * 10001, model=None)


def test_missing_version_has_clear_message(monkeypatch):
    monkeypatch.setenv("PII_CONFIG", "configs/base.yaml")
    monkeypatch.setenv("PII_MODEL_VERSION", "missing-version")
    with pytest.raises(FileNotFoundError, match="missing-version.*unavailable"):
        load_detector()


def test_example_version_loads_and_predicts(monkeypatch):
    lines = Path(ROOT, ".env.example").read_text(encoding="utf-8").splitlines()
    for line in lines:
        if line.startswith(("PII_CONFIG=", "PII_MODEL_VERSION=")):
            name, value = line.split("=", 1)
            monkeypatch.setenv(name, value)
    model = load_detector()
    text = "Contact alex@example.com"
    assert model.predict([text])[0] == 1
    assert "Possible personal information" in check_text(text, model=model)
