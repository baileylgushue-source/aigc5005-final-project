# AIGC5005 Final Project — restored project templates and Part 2

This folder combines the Part 1 project foundation and Part 2 implementation/results with the three project templates supplied in `AIGC5005_Final_Project_Templates.zip`.

## Restored project documents

- `SCOPE.md` — the existing completed project scope from the project archive; retained rather than overwritten.
- `DATA.md` — completed data card using the project scope, data-loading implementation and recorded Part 2 run.
- `REPORT.md` — integrated report draft. Part 1 and Part 2 content is populated; Part 3/Part 4 deployment content and final team details are explicitly marked for their owners.

## Original blank templates

The exact original templates supplied by the user are preserved in `templates/`:
- `templates/SCOPE.md`
- `templates/DATA.md`
- `templates/REPORT.md`

## Part 2

See:
- `train.py`
- `src/pii_detector/`
- `tests/`
- `reports/PART2_REPORT.md`
- `reports/PART2_TO_PART3_HANDOFF.md`
- `reports/model_comparison.csv`
- `reports/final_results.json`
- `reports/error_analysis.csv`

## Setup and verification (Windows PowerShell)

```powershell
python -m pip install -r requirements-dev.txt
python -m pip install -e .
python -m pytest
```

To reproduce training and regenerate reports/model:

```powershell
python train.py
```

The first run requires internet access to retrieve the pinned AdvPIIBench dataset revision.

## Important items before handoff/submission

1. The actual `models/final_model.joblib` was not included in the uploaded ZIPs. The training log confirms it was saved on the user's computer. Copy that real file into `models/`, or rerun `python train.py`.
2. Preserve the selected decision threshold `0.008834297652651372` in Part 3 and Part 4.
3. The held-out test precision is 0.7769, below the scope target of 0.80; do not claim both success thresholds were met.
4. The supplied 50-row error-analysis sample contains validation false positives, not test-set errors.
5. Verify the sixth dataset source-column name from the loaded dataset schema before finalizing the data-card column table.
6. Complete Part 3/Part 4 report sections and confirm team names/usernames before final submission.
