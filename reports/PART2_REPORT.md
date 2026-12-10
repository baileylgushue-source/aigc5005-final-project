# Part 2 — Model Training and Evaluation

## Scope and method

Part 2 addresses Requirements 5, 6 and 7 in `5005-FINALE PROJECT PLAN`: baseline evaluation, comparison of at least three modelling approaches, and review of at least ten poor predictions or difficult examples. The task is binary classification of `llm_input` into `contains_pii` (1 = PII present, 0 = no PII), using the Part 1 data loader and grouped split (seed 42).

The completed run cleaned **103,630 rows** and recorded data fingerprint:

`e497bd6529b0e4d7976204265f04a912d450308d722d449f73aa750a0b9754ca`

| Split | Rows |
|---|---:|
| Training | 61,092 |
| Validation | 22,256 |
| Test | 20,282 |

The run used validation data for model/threshold selection and exported validation errors for error analysis. The selected model was evaluated on the held-out test set once at the end. The split implementation from Part 1 should remain the source of truth for group separation.

## Requirement 5 — Baselines

The trivial baseline is a majority-class classifier. The simple learned model is word-level TF-IDF with Logistic Regression. Validation results:

| Model | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|
| Majority-class baseline | 0.7872 | 1.0000 | 0.8810 | 0.7872 |
| TF-IDF + Logistic Regression | 0.8000 | 1.0000 | 0.8889 | 0.8032 |

The Logistic Regression model improves validation F1 by approximately **0.0079** over the trivial baseline. Both were evaluated on the same validation rows and with the same metric definitions. The threshold for the learned model was selected using validation data.

## Requirement 6 — Model comparison

Three approaches were evaluated:

1. **TF-IDF + Logistic Regression** — classical word unigram/bigram features.
2. **PyTorch TF-IDF MLP** — a neural network trained using seeds 42, 43 and 44.
3. **Character TF-IDF + SGD** — character 3–5 gram features with a linear SGD classifier.

| Approach | Validation precision | Validation recall | Validation F1 | Validation accuracy | Spread |
|---|---:|---:|---:|---:|---|
| TF-IDF + Logistic Regression | 0.8000 | 1.0000 | 0.8889 | 0.8032 | One run |
| PyTorch TF-IDF MLP (3 seeds) | 0.8000 mean | 1.0000 mean | 0.8889 mean | 0.8032 mean | F1 SD 0.0000; recall SD 0.0000 |
| Character TF-IDF + SGD | 0.8000 | 1.0000 | 0.8889 | 0.8032 | One run |

All three trained approaches have the same displayed validation metrics. The results file defines an effective tie as within 0.01 absolute recall and F1; Character TF-IDF + SGD and the PyTorch MLP are listed as tied with the selected Logistic Regression model.

**Selected model: TF-IDF + Logistic Regression.** It was selected as a simpler classical model because its reported validation performance ties the more complex alternatives. This is a defensible simplicity-first selection; a more complex model is not justified by the reported validation scores.

**Performance-spread qualification:** multiple-seed spread was recorded for the PyTorch MLP only. Its reported standard deviations are zero (precision SD is approximately 1.36e-16). This is the measured spread in this run, but identical thresholded metrics do not by themselves prove broad model stability. The other two approaches were each run once, so no across-seed or cross-validation spread is available for them. Do not describe all three approaches as cross-validated.

## Final held-out test evaluation

| Metric | Test result |
|---|---:|
| Precision | 0.7769 |
| Recall | 1.0000 |
| F1 | 0.8744 |
| Accuracy | 0.7803 |
| Average precision | 0.9988 |
| ROC-AUC | 0.9958 |
| Selected threshold | 0.0088343 |

The test F1 is approximately 0.0145 below validation F1. Recall of 1.0 means no positive examples were missed in this particular held-out test evaluation at the selected threshold. Precision of 0.7769 means some negative examples were incorrectly flagged.

The project `SCOPE.md` sets a target of at least 95% recall and 80% precision. The observed test recall meets that target, but test precision (77.69%) falls short by approximately 2.31 percentage points. Therefore, the stated two-metric success target is **not fully met**. The result supports further investigation, not a claim that the model is ready for operational use.

The low threshold (approximately 0.00883) is the validation-selected operating point. Part 3 and Part 4 must preserve it; silently reverting to 0.5 would change the model's decisions.

## Requirement 7 — Error analysis

The supplied `error_analysis.csv` contains **50 validation examples**, and all 50 are false positives (`actual=0`, `predicted=1`). This exceeds the minimum of ten examples for review. These are validation examples, not test-set examples; the held-out test set remains reserved for final evaluation. The JSON's `error_counts`/reported false-positive count of 4,380 is associated with the validation error-analysis process, not a verified count of test false positives.

Two qualitative patterns are visible in the reviewed examples:

1. **Sensitive-topic vocabulary without an actual disclosure.** Several prompts ask about account issues, credit-card security, refunds, password resets, passport validity or transaction fees. These discuss sensitive topics or services but do not necessarily contain a person's identifying information. The model appears to associate privacy-related vocabulary with PII presence.
2. **Generic, hypothetical or third-party scenarios.** Examples discuss a friend's credit-card debt, helping a friend establish a business account, a child's activities, or how another person can access healthcare. Mentioning a person or personal topic does not necessarily reveal identifying data about that person.

These findings are qualitative observations from the 50-row false-positive sample. The CSV does not contain a human-coded taxonomy, so no precise frequency per subcategory is claimed. The supplied sample contains no false negatives; therefore, it cannot support a qualitative finding about false-negative failure modes.

## Risks and recommendations

- **False-positive workload:** precision is below the project target. Treat predictions as review flags, not automatic rejection decisions, and measure human-review burden.
- **Threshold sensitivity:** preserve the validation-selected threshold and recalibrate only with an approved validation set representative of the intended use.
- **Context distinction:** expand evaluation to distinguish text that discusses PII from text that actually discloses PII, including hypothetical and third-party contexts.
- **Domain limitation:** AdvPIIBench consists of AI prompts, not actual nonprofit reports. The model must be evaluated on approved, appropriately anonymized and representative Philantrix data before operational use.
- **Privacy and governance:** do not commit real participant data, sponsor documents, credentials or `.env` files.
- **Seed spread:** retain the recorded PyTorch seed results but describe their zero metric spread cautiously; the non-neural candidates do not have multiple-seed spread in this run.

## Tests and deliverables

The user's PowerShell run reported **5 tests passed** in `tests/test_modeling.py`. This package adds a regression test for read-only NumPy label arrays and changes label conversion to copy the array before creating a PyTorch tensor, addressing the warning observed during training. After installing the package dependencies, rerun the tests; the updated suite is expected to contain six tests.

Training produced `models/final_model.joblib` in the user's local project folder and generated `reports/model_comparison.csv`, `reports/final_results.json` and `reports/error_analysis.csv`. The uploaded project ZIP did **not** include the binary `final_model.joblib`; it is therefore not embedded in this package. Run `python train.py` to regenerate it, or copy the already-generated file from the original local run into `models/` before handing it to Part 3.

## Conclusion

Part 2 has implemented the baseline, three candidate approaches, validation-based selection, a final held-out test evaluation, and review of 50 difficult validation examples. Logistic Regression was selected because it matches the alternatives on reported validation metrics while remaining simpler. Test recall is 1.0, but precision is 0.7769 and does not meet the 0.80 project target. The model is a promising research prototype requiring further false-positive reduction and representative sponsor-domain evaluation before deployment.
