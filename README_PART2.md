# AIGC5005 — Part 2 package

This package contains the Part 1 project foundation, Part 2 training/evaluation implementation, the actual generated comparison/results/error-analysis files supplied by the user, the Part 2 report contribution, and the Part 3 handoff instructions.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pip install -e .
```

If using the existing conda environment, activate it and run the two `pip install` commands instead.

## Verify tests

```powershell
python -m pytest
```

The updated package contains six Part 2 tests. The previous user run reported five passing tests before the read-only-array warning fix and added regression test.

## Reproduce training and reports

```powershell
python train.py
```

The script loads the pinned AdvPIIBench revision, uses the existing Part 1 grouped split with seed 42, selects on validation data, evaluates the selected model on the held-out test set, and writes the model and reports. Internet access is required for the first dataset download. Training may take time and memory.

## Key files

- `train.py` — training, baseline, comparison, model selection and final evaluation.
- `src/pii_detector/` — data, features, split and model helpers.
- `tests/test_modeling.py` — model/metric/prediction tests.
- `reports/final_results.json` — actual results from the user's run.
- `reports/model_comparison.csv` — actual validation comparison.
- `reports/error_analysis.csv` — 50 difficult validation examples.
- `reports/PART2_REPORT.md` — report contribution.
- `reports/PART2_TO_PART3_HANDOFF.md` — Part 3 integration details.

## Important artifact limitation

The actual `models/final_model.joblib` was generated in the user's local run but was not present in the uploaded ZIP files. See `models/README.md`. The package includes the reproducible code and exact result files, but the model binary must be copied from the local run or regenerated before Part 3/Part 4 can load it.

## Model operating point and project target

Use the selected threshold `0.008834297652651372`. Test recall was 1.0000 and precision was 0.7769. The SCOPE precision target is 0.80, so the two-metric success target is not fully met. Keep human review and do not describe the prototype as production-ready.
