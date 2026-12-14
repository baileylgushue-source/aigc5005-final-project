
"""Analyze Version 2 false negatives on the validation split only."""

import json
import sys
from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pii_detector.data import clean_data, load_data
from pii_detector.features import GROUP, TARGET
from pii_detector.registry import load_model


MODEL_VERSION = "20261213T030405Z-86bb1b40b55449078d4e0924c32452df"
METADATA_PATH = (
    PROJECT_ROOT / "registry" / MODEL_VERSION / "metadata.json"
)


def get_validation_data(df, seed):
    """Reproduce the project's split while returning validation rows only."""
    first_split = GroupShuffleSplit(
        n_splits=1, test_size=0.4, random_state=seed
    )
    _, remaining_indices = next(
        first_split.split(df, groups=df[GROUP])
    )

    remaining = df.iloc[remaining_indices].copy()

    second_split = GroupShuffleSplit(
        n_splits=1, test_size=0.5, random_state=seed
    )
    validation_indices, _ = next(
        second_split.split(remaining, groups=remaining[GROUP])
    )

    return remaining.iloc[validation_indices].copy()


def main():
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    if metadata["version"] != MODEL_VERSION:
        raise ValueError("Registry metadata version does not match.")

    threshold = float(metadata["threshold"])
    seed = int(metadata["settings"]["split"]["seed"])

    print("Loading dataset...")
    cleaned = clean_data(load_data())

    print("Recreating validation split...")
    validation = get_validation_data(cleaned, seed)

    print("Loading registered Version 2 model...")
    model = load_model(
        PROJECT_ROOT / "registry",
        MODEL_VERSION,
    )

    print("Generating validation predictions...")
    texts = validation["llm_input"].astype(str).tolist()
    probabilities = model.predict_proba(texts)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    actual = validation[TARGET].to_numpy()
    false_negative_mask = (actual == 1) & (predictions == 0)

    false_negatives = validation.loc[false_negative_mask].copy()
    false_negatives["pii_probability"] = probabilities[
        false_negative_mask
    ]
    false_negatives["decision_threshold"] = threshold
    false_negatives["threshold_gap"] = (
        threshold - false_negatives["pii_probability"]
    )
    false_negatives["actual_label"] = 1
    false_negatives["predicted_label"] = 0

    # Keep useful evidence fields when they exist in the dataset.
    evidence_columns = [
        "uid",
        "input_id",
        "category",
        "attack_target",
        "pii_spans",
        "llm_input",
        "pii_probability",
        "decision_threshold",
        "threshold_gap",
        "actual_label",
        "predicted_label",
    ]
    output_columns = [
        column
        for column in evidence_columns
        if column in false_negatives.columns
    ]

    output_dir = PROJECT_ROOT / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "version2_false_negatives.csv"
    false_negatives[output_columns].to_csv(
        output_path,
        index=False,
        encoding="utf-8",
    )

    expected_fn = metadata["validation_metrics"]["false_negatives"]

    print("\nVersion 2 validation error analysis")
    print("-----------------------------------")
    print(f"Model version: {MODEL_VERSION}")
    print(f"Validation rows: {len(validation)}")
    print(f"Decision threshold: {threshold:.17f}")
    print(f"False negatives found: {int(false_negative_mask.sum())}")
    print(f"False negatives in registry: {expected_fn}")

    if int(false_negative_mask.sum()) != int(expected_fn):
        print(
            "WARNING: The false-negative count differs from registry "
            "metadata. We should investigate before drawing conclusions."
        )
    else:
        print("Validation false-negative count matches registry metadata.")

    if "attack_target" in false_negatives.columns:
        print("\nFalse negatives by attack target:")
        print(
            false_negatives["attack_target"]
            .fillna("Unknown")
            .value_counts()
            .to_string()
        )

    if "category" in false_negatives.columns:
        print("\nFalse negatives by category:")
        print(
            false_negatives["category"]
            .fillna("Unknown")
            .value_counts()
            .to_string()
        )

    print(f"\nSaved examples to: {output_path}")


if __name__ == "__main__":
    main()
