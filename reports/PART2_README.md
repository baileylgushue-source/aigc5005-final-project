# Part 2 — Model Training and Evaluation

Run from the repository root after activating the project environment:

```bash
python -m pip install -e .
python train.py
```

The script downloads the pinned AdvPIIBench revision through the existing Part 1
loader, applies the existing cleaning function, and reuses `split_data(...,
seed=42)` without changing the Part 1 grouped split. The vectorizers are fitted
only on training text. Validation data is used for model/threshold selection and
error analysis. The held-out test set is evaluated once, after selection.

## Approaches

1. Majority-class `DummyClassifier` trivial baseline.
2. Word unigram/bigram TF-IDF with class-weighted Logistic Regression.
3. Word TF-IDF with a PyTorch multilayer perceptron, repeated with seeds 42, 43,
   and 44 to report mean and standard deviation on the same fixed split.
4. Character 3–5 gram TF-IDF with a class-weighted SGD logistic classifier as a
   third, character-level approach.

The project scope prioritizes recall because false negatives can expose private
information. The validation threshold is selected to maximize recall while
meeting 0.80 precision where possible. If no threshold reaches 0.80 precision,
F1 is used as the fallback selection criterion. The final model is selected
using validation metrics, preferring models with at least 0.80 precision and
then highest recall (F1 breaks ties).

## Generated outputs

- `models/final_model.joblib`: selected model artifact for Part 3/Part 4 handoff.
- `reports/model_comparison.csv`: validation comparison of all approaches.
- `reports/final_results.json`: selected model, threshold, validation/test
  metrics, data fingerprint, split sizes, and PyTorch seed spread.
- `reports/error_analysis.csv`: up to 50 validation predictions for review,
  prioritizing misclassifications and then predictions closest to the selected
  threshold (so at least ten examples are available where the validation set
  contains at least ten rows).

Error analysis is based on validation rows to preserve the test set for the
single final evaluation. Review at least ten rows and document at least two
recurring failure patterns in the final report after inspecting the generated
CSV. Do not describe a failure pattern until it is supported by those examples.

## Tests

```bash
python -m pytest
```

`tests/test_modeling.py` adds three tests, including one parametrized test, for
metrics and threshold selection. The complete project test suite should also
include the Part 1 data/split tests and the Part 3/Part 4 tests as they are added.
