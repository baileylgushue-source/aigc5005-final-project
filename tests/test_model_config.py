from pathlib import Path

import pytest
import yaml


@pytest.fixture(scope="module")
def config():
    project_root = Path(__file__).resolve().parents[1]
    config_path = project_root / "configs" / "base.yaml"

    with config_path.open(encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("min_precision", 0.80),
        ("tie_tolerance", 0.01),
    ],
)
def test_model_selection_defaults(config, key, expected):
    assert config["model_selection"][key] == expected


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("hidden_layer_size", 128),
        ("dropout", 0.25),
        ("epochs", 5),
        ("batch_size", 256),
        ("learning_rate", 0.001),
    ],
)
def test_torch_configuration_defaults(config, key, expected):
    assert config["torch"][key] == expected
