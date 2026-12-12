# Part 2 → Part 3 Handoff

## Selected model and operating point

- **Selected model:** TF-IDF + Logistic Regression
- **Model artifact path from training run:** `models/final_model.joblib`
- **Decision threshold:** `0.008834297652651372`
- **Split seed:** 42
- **Dataset:** AdvPIIBench
- **Cleaned rows:** 103,630
- **Data fingerprint:** `e497bd6529b0e4d7976204265f04a912d450308d722d449f73aa750a0b9754ca`

## Split and test results

| Split | Rows |
|---|---:|
| Train | 61,092 |
| Validation | 22,256 |
| Test | 20,282 |

| Test metric | Value |
|---|---:|
| Precision | 0.7768988 |
| Recall | 1.0000000 |
| F1 | 0.8744435 |
| Accuracy | 0.7802978 |
| Average precision | 0.9987967 |
| ROC-AUC | 0.9958446 |

The SCOPE target is recall ≥ 0.95 and precision ≥ 0.80. Recall meets the target; precision does not. Treat the model as a research prototype and preserve human review.

## Artifacts

Included in this package:

- `reports/final_results.json`
- `reports/model_comparison.csv`
- `reports/error_analysis.csv`
- `reports/PART2_REPORT.md`
- `train.py` and `src/pii_detector/modeling.py`

**Model binary note:** the generated `models/final_model.joblib` was confirmed in the user's terminal output but was not present in either uploaded ZIP. This package therefore contains `models/README.md`, not a fabricated model binary. Copy the actual model from the user's local run into `models/` or regenerate it by running `python train.py` before deployment integration.

## Part 3 requirements checklist

1. Centralize the seed, split settings, model parameters, threshold, paths and other settings in configuration. Provide environment-variable overrides and `.env.example`; never commit secrets or `.env`.
2. Record every experiment at runtime, including timestamp, settings, seed, data fingerprint, metrics and artifact path. Save a comparison table under `reports/`.
3. Implement immutable model version directories; never overwrite prior versions.
4. Store metadata for each version: model settings, evaluation metrics, data fingerprint, library versions and model-file hash.
5. Generate a model card per version with all five required headings: **Intended use, Model, Data, Results, Limits**.
6. Coordinate one command that retrains, recreates reports and creates a new model version.
7. Verify reproducibility and test loading/prediction from the exact saved artifact.

## Integration cautions

- Apply the exact threshold `0.008834297652651372`; do not fall back to the default 0.5.
- Preserve the Part 1 fixed grouped split and fingerprint. Do not create a new split for deployment.
- Smoke-test `joblib.load("models/final_model.joblib")`, `predict()` and `predict_proba()` in the target environment.
- The model was trained on synthetic AI prompts, not real Philantrix reports. No claim of production readiness should be made without approved, anonymized domain evaluation.
- The exported 50-row error-analysis file contains validation false positives. It is not a test error sample.

## Handoff acceptance

Part 3 can begin configuration and experiment-tracking work using the metadata above. The handoff is complete only after the actual model binary has been transferred or regenerated and a smoke test confirms that it loads and applies the saved threshold.
