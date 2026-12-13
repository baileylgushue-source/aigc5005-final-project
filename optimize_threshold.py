"""Compare the registered model with an optimized validation threshold."""

import json

import numpy as np
from sklearn.metrics import confusion_matrix, fbeta_score

import train
from pii_detector.data import clean_data, data_fingerprint, load_data
from pii_detector.features import get_features_target
from pii_detector.modeling import classification_metrics
from pii_detector.registry import load_model
from pii_detector.split import split_data
from pii_detector.threshold import optimize_threshold


def evaluate(labels, scores, threshold, beta):
    predictions = (scores >= threshold).astype(int)

    metrics = classification_metrics(labels, scores, threshold)

    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()

    metrics.update(
        {
            "f_beta": float(fbeta_score(labels, predictions, beta=beta)),
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        }
    )

    return metrics


def run_optimization():
    settings = train.settings
    options = settings["threshold_optimization"]

    results_path = train.REPORTS / "final_results.json"

    results = json.loads(results_path.read_text(encoding="utf-8"))

    original_version = results["model_version"]

    print("Loading original registered model...")

    model = load_model(train.REGISTRY, original_version)

    print("Original model version:", original_version)
    print("Original threshold:", model.threshold)

    if results["split_seed"] != train.SEED:
        raise ValueError("Split seed differs from the original run.")

    print("\nLoading and cleaning dataset...")

    cleaned = clean_data(load_data())

    training, validation, _ = split_data(cleaned, seed=train.SEED)

    expected = results["split_rows"]

    if len(training) != expected["train"] or len(validation) != expected["validation"]:
        raise ValueError("Data split sizes have changed.")

    print("Training rows:", len(training))
    print("Validation rows:", len(validation))
    print("Training fingerprint:", data_fingerprint(training))

    X_val, y_val = get_features_target(validation)
    y_val = np.asarray(y_val, dtype=int)

    print("\nGenerating validation predictions...")

    scores = model.predict_proba(X_val)[:, 1]

    original_metrics = evaluate(
        y_val,
        scores,
        model.threshold,
        options["beta"],
    )

    # Confirm that the original validation results are reproducible.
    for metric in ("precision", "recall", "f1"):
        if not np.isclose(
            original_metrics[metric],
            results["validation_metrics"][metric],
            atol=1e-8,
            rtol=0,
        ):
            raise ValueError(f"Original validation {metric} could not be reproduced.")

    new_threshold = optimize_threshold(
        y_val,
        scores,
        min_precision=options["min_precision"],
        min_recall=options["min_recall"],
        beta=options["beta"],
    )

    optimized_metrics = evaluate(
        y_val,
        scores,
        new_threshold,
        options["beta"],
    )

    print("\nVALIDATION COMPARISON")
    print("-" * 55)
    print(f"{'Metric':<24}{'Original':>13}{'Optimized':>15}")
    print("-" * 55)

    for metric in (
        "threshold",
        "precision",
        "recall",
        "f1",
        "f_beta",
        "accuracy",
        "false_positives",
        "false_negatives",
    ):
        old = original_metrics[metric]
        new = optimized_metrics[metric]

        if isinstance(old, int):
            print(f"{metric:<24}{old:>13}{new:>15}")
        else:
            print(f"{metric:<24}{old:>13.6f}{new:>15.6f}")

    print("-" * 55)

    print("\nOptimized threshold:", new_threshold)

    examples = [
        "The committee meets on Tuesday.",
        "The weather is pleasant today.",
        "Artificial intelligence is transforming technology.",
        "The organization provides community support.",
        "The sky is blue.",
        "My email address is alex@example.com.",
        "My name is John Smith.",
        "Please call me at 416-555-0123.",
        "Contact Sarah Johnson at sarah@example.com.",
    ]

    example_scores = model.predict_proba(examples)[:, 1]

    print("\nFICTIONAL EXAMPLE COMPARISON")

    for text, score in zip(examples, example_scores):
        original = "PII" if score >= model.threshold else "No PII"
        optimized = "PII" if score >= new_threshold else "No PII"

        print(f"\n{text}")
        print(f"Score: {score:.6f}")
        print(f"Original: {original}")
        print(f"Optimized: {optimized}")

    print("\nValidation optimization complete.")
    print("Original model preserved.")
    print("Test set was not evaluated.")


if __name__ == "__main__":
    run_optimization()
