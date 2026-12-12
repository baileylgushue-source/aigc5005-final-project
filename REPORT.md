# AI-Assisted Personal Information Detection for Nonprofit Organizations: Technical Report

## Summary

Part 1 established the project scope, dataset access and grouped-split foundation. Part 2 implemented a trivial baseline and three modelling approaches, selected TF-IDF + Logistic Regression using validation results, and evaluated it once on the held-out test set. The selected model achieved test recall **1.0000**, precision **0.7769**, F1 **0.8744** and accuracy **0.7803**. The scope's recall target (at least 95%) was met, but its precision target (at least 80%) was not; therefore the current result is **feasible with conditions for further research, not ready for operational use**. Part 3 configuration/tracking/versioning and Part 4 application/deployment sections remain for their owners to complete.

## Problem and capstone link

Nonprofit organizations may handle documents containing personal information such as names, phone numbers and email addresses. Manual review before sharing can be time-consuming, and personal information may be overlooked. This prototype investigates whether text can be flagged for additional privacy review. It is a potential Philantrix capstone direction, not a deployed sponsor solution.

The supported decision is whether a text should receive further human privacy review. A missed disclosure could contribute to a privacy incident; a false alarm creates unnecessary review work. The system is not intended to guarantee that a document is safe or to replace human review.

## Data availability and quality

The project uses AdvPIIBench from Hugging Face, revision `02741d9f99a91b8fdcf48f4316a2c73be7a7449a`, with CC BY 4.0 recorded in the Part 1 scope. The original dataset contains 104,728 rows and six columns. The recorded original class counts are 80,936 positive, 22,560 negative and 1,232 hard negative. The original dataset was inspected during Part 1. No missing values or empty text entries were found. A total of 1,098 repeated text entries were removed, leaving 103,630 rows.

The cleaned dataset contains:

| Label | Meaning | Count |
|---|---|---:|
| 1 | Contains PII | 79,838 |
| 0 | Does not contain PII | 23,792 |

Approximately 77% of the entries contain PII, meaning the dataset is imbalanced. No conflicting labels for identical text or remaining duplicate text entries were found.

The input is `llm_input`; the target is derived from `category` (`positive` → 1; `negative` and `hard negative` → 0). `input_id` is used for grouped splitting rather than as a predictive feature. Annotation fields and identifiers are not used as inference-time text features. The dataset creators' annotations are treated as the label source; the team did not independently validate every label.

The fixed grouped split uses seed 42 and `input_id` as the grouping key. It contains 61,092 training rows, 22,256 validation rows and 20,282 test rows. Part 1 confirmed that no input IDs overlap between the three splits.

### Dataset fingerprint verification

The original Part 1 cleaned dataset fingerprint is:

`314c79c40ba23a1a4b8abb996d8dfae2a98c4f467652336680e220f4293f9cd8`

The historical Part 2 training fingerprint is:

`e497bd6529b0e4d7976204265f04a912d450308d722d449f73aa750a0b9754ca`

Both fingerprints were reproduced using the same 103,630 cleaned rows. The difference was caused by operating system CSV line endings rather than a demonstrated difference in the dataset.

The fingerprint function was updated to explicitly use LF line endings so that future fingerprints are consistent across operating systems.

The historical Part 2 fingerprint and evaluation results remain unchanged. See DATA.md for further details.

The Part 1 scope reports that the dataset examples are synthetic and generated using Faker through Microsoft Presidio, rather than real-person data. However, synthetic AI prompts are not representative evidence for actual nonprofit reports. Approved and appropriately anonymized Philantrix data would be needed for domain evaluation before any operational use.

## Approach and why

The task is binary text classification: detect whether the supplied text contains PII. Recall is important because missing a disclosure is potentially serious; precision and F1 are also important because false positives create manual-review workload.

The Part 1 grouped split is appropriate because the dataset contains multiple versions associated with input IDs. Grouping reduces the risk of related versions appearing across training and evaluation sets. The test set was reserved for the final selected-model evaluation.

Part 2 compared:
- A majority-class trivial baseline.
- Word-level TF-IDF + Logistic Regression.
- A PyTorch TF-IDF multilayer perceptron trained with seeds 42, 43 and 44.
- Character TF-IDF + SGD.

Logistic Regression was selected because its validation metrics tied the more complex approaches to the reported precision, recall and F1 precision. It is the simpler deployment choice. The PyTorch model's reported metric standard deviations across three seeds are zero (precision SD approximately `1.36e-16`); this observed spread should be interpreted cautiously and does not alone prove broad robustness. The other candidate models were each reported as single runs, not cross-validated.

### Configuration, tracking and model versioning

*To be completed by Part 3.*

## Baseline and final results

### Validation comparison

| Approach | Precision | Recall | F1 | Accuracy | Notes |
|---|---:|---:|---:|---:|---|
| Trivial majority-class baseline | 0.7872 | 1.0000 | 0.8810 | 0.7872 | Predicts positive for every row |
| TF-IDF + Logistic Regression | 0.8000 | 1.0000 | 0.8889 | 0.8032 | Selected model |
| PyTorch TF-IDF MLP (3 seeds) | 0.8000 mean | 1.0000 mean | 0.8889 mean | 0.8032 mean | F1 SD 0.0000; recall SD 0.0000 |
| Character TF-IDF + SGD | 0.8000 | 1.0000 | 0.8889 | 0.8032 | Effectively tied |

The simple Logistic Regression model improved validation F1 by approximately 0.0079 over the majority-class baseline. The three trained approaches were effectively tied under the project's 0.01 absolute recall/F1 tolerance. The simpler Logistic Regression model was selected.

### Test score of the chosen model, scored once

| Metric | Test result |
|---|---:|
| Precision | 0.7769 |
| Recall | 1.0000 |
| F1 | 0.8744 |
| Accuracy | 0.7803 |
| Average precision | 0.9988 |
| ROC-AUC | 0.9958 |
| Validation-selected threshold | 0.0088343 |

The test F1 is approximately 0.0145 below validation F1. Recall of 1.0 means no positive examples were missed in this held-out test evaluation at the selected threshold. Precision of 0.7769 is below the scope target of 0.80. The two-metric success condition is therefore not fully satisfied.

### Two findings from the error analysis

The supplied error-analysis CSV contains 50 difficult **validation** examples, all false positives. It is not a random sample of test errors and does not support claims about false-negative patterns.

1. **Sensitive-topic vocabulary without actual disclosure:** examples discuss account issues, credit-card security, refunds, password resets, passport validity and transaction fees. These subjects relate to sensitive information, but do not necessarily disclose an individual's identifying data.
2. **Generic, hypothetical or third-party scenarios:** examples discuss a friend's credit-card debt, helping a friend establish a business account, or managing a child's activities. Mentioning another person or a personal topic does not automatically mean that the text contains PII.

These are qualitative observations from the supplied 50-row sample; no subcategory frequency is claimed because the CSV has no human-coded taxonomy.

## Deployment

**Part 4 owner to complete.** The project plan calls for a Gradio application connected to a saved model, environment-based model/settings loading, input validation, clear invalid-input and missing-model messages, and a free public Hugging Face Space where possible. If public deployment is not possible, the local application check must be recorded in `reports/app_check.txt`.

The selected model's operating threshold is `0.008834297652651372`. Part 3 and Part 4 must preserve this threshold rather than silently using 0.5. The actual model binary must be present and load-tested before the application can be considered integrated.

## Technical risks that remain

| Risk | Evidence | Likelihood and impact | What we would do in the first three weeks of the capstone |
|---|---|---|---|
| False-positive workload | Test precision 0.7769 is below the 0.80 scope target; difficult-example sample contains false positives. | High impact on review workload; likelihood demonstrated in evaluation. | Evaluate thresholds on approved validation data; measure review burden; retain human review. |
| Domain mismatch | AdvPIIBench contains synthetic AI prompts, not actual nonprofit reports. | High impact; likelihood unknown until domain data is tested. | Request approved, anonymized representative Philantrix documents and run a domain-specific evaluation. |
| Group leakage or split drift | Related versions may share an `input_id`; Part 1 uses grouped splitting. | High impact if split rules are changed. | Preserve the fixed split and add/retain group-disjointness tests and fingerprint checks. |
| Threshold/configuration mismatch | Validation-selected threshold is approximately 0.0088343. | Medium-to-high impact if application defaults to 0.5. | Centralize threshold in Part 3 configuration and add an inference regression test. |
| Seed-spread uncertainty | PyTorch metrics show zero standard deviation across three seeds; other models have one run each. | Medium impact on confidence in model stability. | Verify independent seeded runs and repeat selected candidates with multiple seeds or grouped cross-validation. |
| Missing model artifact in transfer package | Training log confirms a local model save, but the uploaded project archives did not include the binary. | High impact on integration until transferred. | Copy the real `models/final_model.joblib` into the shared project, hash it and smoke-test loading. |

Additional considerations from Part 1:

- Class imbalance may influence model predictions. Performance should be evaluated for both labels.
- Personal information may still be missed in real nonprofit documents, despite the observed test recall. Human oversight remains necessary.
- Dataset privacy conditions and team approval must be confirmed before any future use of sponsor data.

## Plan for the capstone

1. Complete Part 3 configuration, experiment tracking and immutable model versioning.
2. Complete Part 4 Gradio application and deployment/local verification.
3. Obtain approved, appropriately anonymized and representative Philantrix examples, if permitted.
4. Re-evaluate false-positive workload and context-sensitive errors on the approved domain data.
5. Reconsider the feasibility verdict if the model cannot achieve the agreed recall and precision targets without an impractical review burden.

## Team and sources

Part 1 project scope records Bailey Gushue as the Part 1 owner. Part 1 included dataset loading, cleaning, feature and target selection, grouped splitting, data quality checks, testing and documentation. The project plan assigns Part 2 (model training/evaluation), Part 3 (configuration/tracking/versioning) and Part 4 (application/deployment) to team members to be confirmed. Complete the final team roster and each person's GitHub username/role before submission.

Sources:
- AdvPIIBench dataset: https://huggingface.co/datasets/roei-ar/AdvPIIBench
- Project plan: `5005-FINALE PROJECT PLAN`
- Dataset and split implementation in this repository (`src/pii_detector/data.py`, `src/pii_detector/split.py`)
- Model training/evaluation implementation in `train.py` and `src/pii_detector/modeling.py`
- AI assistance used to draft/revise project documentation and code should be cited in accordance with the course's AI-assistance citation requirements.
