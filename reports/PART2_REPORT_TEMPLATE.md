# Part 2 Report Contribution — Model Training and Evaluation

> Complete the bracketed fields after running `python train.py` and reviewing
> `model_comparison.csv`, `final_results.json`, and `error_analysis.csv`. Do not
> report unmeasured performance or infer error patterns without inspecting the
> examples.

## Approach and framework choice

The task is binary text classification: identify whether a written input
contains at least one PII annotation. Recall is the primary metric because a
false negative may allow personal information to pass without review. Precision
and F1 are also reported because excessive false positives create unnecessary
manual review.

The comparison includes a majority-class trivial baseline, word-level TF-IDF
with Logistic Regression, a PyTorch multilayer perceptron using the same
word-level TF-IDF representation, and character n-gram TF-IDF with an SGD
logistic classifier. The PyTorch model is repeated with three random seeds on
the same fixed Part 1 split. This measures initialization/training variability
without changing the data split. Threshold selection uses validation data only.

## Baseline and model comparison

Populate this table from `reports/model_comparison.csv` after training.

| Approach | Validation precision | Validation recall | Validation F1 | Performance spread |
|---|---:|---:|---:|---|
| Majority-class baseline | [value] | [value] | [value] | N/A |
| Word TF-IDF + Logistic Regression | [value] | [value] | [value] | [single run] |
| PyTorch TF-IDF MLP | [mean] | [mean] | [mean] | [mean ± SD across 3 seeds] |
| Character TF-IDF + SGD | [value] | [value] | [value] | [single run] |

Effectively tied models (defined as within 0.01 absolute recall and F1 of the
selected model): [names or none].

Selected model and rationale: [name, validation precision/recall/F1, selected
threshold, and why it is the best trade-off]. State whether the simpler model
performed best if applicable.

## Final test results

The test set was held out during model and threshold selection and evaluated
once for the selected model only.

- Selected model: [name]
- Test precision: [value]
- Test recall: [value]
- Test F1: [value]
- Test accuracy: [value]
- Project targets (recall ≥ 0.95 and precision ≥ 0.80): [met / not met]

## Error analysis

Review at least ten examples from `reports/error_analysis.csv`. Summarize the
actual text characteristics and why the model made the error. Use anonymized,
synthetic examples only.

1. Finding 1: [observed failure pattern, number/examples supporting it, and
   plausible reason].
2. Finding 2: [observed failure pattern, number/examples supporting it, and
   plausible reason].

Additional observations: [optional].

## Model-related risks and recommendations

- Synthetic prompt data may not represent real nonprofit reports; evaluate on
  approved, anonymized, representative Philantrix data before operational use.
- False negatives remain a privacy risk; keep human review and monitor recall.
- Thresholds selected on synthetic validation data may not transfer to a new
  domain; recalibrate only with approved validation data.
- Character and word features may miss context-dependent or obfuscated PII;
  inspect failure examples and consider a stronger sequence model only if
  compute and evidence justify it.
- Do not treat a positive or negative prediction as a guarantee that a document
  is safe to share.

## Handoff to Part 3 and Part 4

The selected model is saved as `models/final_model.joblib` and exposes
`predict()` and `predict_proba()` methods. Part 3 should add immutable model
versioning and metadata (settings, metrics, data fingerprint, library versions,
and model hash) without overwriting earlier versions. Part 4 can load the
artifact and apply the stored threshold; application messaging must retain
human review and the prototype's synthetic-data limitation.
