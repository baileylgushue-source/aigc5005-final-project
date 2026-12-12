import pandas as pd
import pytest

from pii_detector.data import clean_data, data_fingerprint
from pii_detector.features import get_features_target
from pii_detector.split import split_data


@pytest.mark.parametrize(
    "category, expected",
    [
        ("positive", 1),
        ("negative", 0),
        ("hard_negative", 0),
    ],
)
def test_target_creation(category, expected):
    df = pd.DataFrame(
        {
            "category": [category],
            "llm_input": ["Example text"],
        }
    )

    cleaned = clean_data(df)

    assert cleaned["contains_pii"].iloc[0] == expected


def test_remove_duplicates():
    df = pd.DataFrame(
        {
            "category": ["negative", "negative"],
            "llm_input": ["Same text", "Same text"],
        }
    )

    cleaned = clean_data(df)

    assert len(cleaned) == 1


def test_features_and_target():
    df = pd.DataFrame(
        {
            "llm_input": ["Example text"],
            "contains_pii": [0],
            "category": ["negative"],
            "input_id": [1],
        }
    )

    X, y = get_features_target(df)

    assert X.name == "llm_input"
    assert y.name == "contains_pii"
    assert X.tolist() == ["Example text"]
    assert y.tolist() == [0]


def test_split_no_leakage():
    df = pd.DataFrame(
        {
            "input_id": list(range(20)) * 2,
            "uid": range(40),
        }
    )

    train, validation, test = split_data(df)

    train_ids = set(train["input_id"])
    val_ids = set(validation["input_id"])
    test_ids = set(test["input_id"])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert len(train) + len(validation) + len(test) == len(df)


def test_data_fingerprint():
    df = pd.DataFrame(
        {
            "uid": [1, 2],
            "input_id": [1, 2],
            "llm_input": ["First text", "Second text"],
            "contains_pii": [0, 1],
        }
    )

    original = data_fingerprint(df)

    assert len(original) == 64
    assert original == data_fingerprint(df)
    assert original == data_fingerprint(df.iloc[::-1])

    changed = df.copy()
    changed.loc[0, "llm_input"] = "Different text"

    assert original != data_fingerprint(changed)
