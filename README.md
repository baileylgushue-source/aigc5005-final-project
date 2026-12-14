# Personal information checker

[Try the public Gradio demo](https://huggingface.co/spaces/Janmesh8/aigc5005-pii-checker) · [Project scope](SCOPE.md) · [Data card](DATA.md) · [Technical report](REPORT.md)

[Watch the project demonstration video](https://humberital-my.sharepoint.com/personal/n10041639_humber_ca/_layouts/15/stream.aspx?id=%2Fpersonal%2Fn10041639%5Fhumber%5Fca%2FDocuments%2FRecordings%2F5005%20Final%20project%20video%20demo%2D20261213%5F203519%2DMeeting%20Recording%2Emp4&ga=1&share=cQqfWI5d1AEfRICSXIsIacRaEgUB57rdvGCCx9SEklhQYedM4A&referrer=StreamWebApp%2EWeb&referrerScenario=AddressBarCopied%2Eview%2E6e07cf85%2Dc5e1%2D4572%2Da35a%2Daf35bf72d78a)

This AIGC5005 project explores whether a classifier could help nonprofit staff
decide which passages need closer privacy review before sharing. The model
flags an entire passage. A reviewer still needs to locate and remove any
personally identifiable information (PII).

**Use fictional text only.** Enter a passage and select **Check text**.
The public Space runs **Version 2**. We verified these examples on the live app.

| Example | Version 2 result |
| --- | --- |
| `The committee meets on Tuesday.` | No personal information flagged |
| `My email address is alex@example.com.` | Possible personal information detected |
| `The meeting starts tomorrow.` | No personal information flagged |

Version 1 flagged the meeting sentence. Version 2 clears it, but a reviewer
should still check each passage for missed details before sharing.

## Run the saved model locally

Use Git and Anaconda Prompt on Windows. Clone with a GitHub account that has
repository access. From an existing checkout, start at the project root and
skip the first two commands. Create the Python 3.11 environment once.

```bat
git clone https://github.com/baileylgushue-source/aigc5005-final-project.git
cd aigc5005-final-project
conda env create -f environment.yml
conda activate aigc5005-final
python -m pip install -e .
```

The environment installs the pinned development and runtime dependencies.
The repository includes a trained model, so you can launch the app without
downloading the dataset or running training.

```bat
set "PII_CONFIG=configs/base.yaml"
set "PII_MODEL_VERSION=20261213T030405Z-86bb1b40b55449078d4e0924c32452df"
python app.py
```

Open the local URL printed in the terminal, usually `http://127.0.0.1:7860`.
Press **Ctrl+C** to stop the server. In a new terminal, activate the environment
and set the variables again. 
Use the commands above to match the live Space.
The app reads them from the process environment.

| Symptom | What to check |
| --- | --- |
| Blank input or a passage over 10,000 characters | Enter a shorter passage containing visible text. |
| Configuration file missing | Check `PII_CONFIG` against [the base configuration](configs/base.yaml). |
| Invalid or unavailable model version | Run `dir /b registry` and use the exact version folder name. |
| Model hash check failed | Restore the trusted model and matching metadata from the same version. |

## Verify the checkout

Run these commands from the repository root in the activated environment.

```bat
python -m ruff format --check .
python -m ruff check .
python -m pytest -v
```

The [application tests](tests/test_app.py) cover input limits, missing models
and the version in `.env.example`. The [threshold tests](tests/test_threshold.py)
check the selection rule. To verify the deployed version locally, run the
three examples above with the Version 2 ID.

## Reproduce Version 1 training and reports

For a full reproduction, use a separate checkout because training refreshes
the summary reports and `models/final_model.joblib`. The initial download
requires internet access. With the environment active, run

```bat
python train.py
```

The loader reads a pinned revision of [AdvPIIBench](https://huggingface.co/datasets/roei-ar/AdvPIIBench).
After duplicate removal, 103,630 rows remain. The split groups related
examples by `input_id` with seed 42. Only `llm_input` enters the classifier.
Training selects a model and decision threshold on validation data, then
evaluates the selected model on the held-out test split. Keep the test
split reserved for final evaluation.

| Output | Purpose |
| --- | --- |
| [Model comparison](reports/model_comparison.csv) | Compare the baseline, logistic regression, PyTorch MLP and character-based SGD on validation data. |
| [Version 1 results](reports/final_results.json) | Check split sizes, metrics, threshold, fingerprints and model version. |
| [Error analysis](reports/error_analysis.csv) | Inspect 50 difficult validation examples. |
| [Run records](reports/runs/) | Review settings, training fingerprints and metrics for individual experiments. |
| [Model registry](registry/) | Each new version contains `model.joblib`, `metadata.json` and `MODEL_CARD.md`. Earlier versions are preserved. |

To try a new version, set `PII_MODEL_VERSION` to the new folder name printed
by training and restart the app. The loader verifies the model's SHA-256
hash before loading it. The classifier uses its saved decision threshold.
When comparing historical fingerprints, see [the line-ending explanation](DATA.md#fingerprint).

## Version 2 results and deployment

Version 2 keeps the trained TF-IDF logistic regression model and raises the
decision threshold from 0.00883 to 0.11895. The [threshold comparison](reports/threshold_comparison_20261213T030405Z-86bb1b40b55449078d4e0924c32452df.json)
uses the same 22,256 validation passages for both versions.

| Validation measure | [Version 1](registry/20261212T162016Z-ed1a103c68664db5a3d5a0f112d3ef98/MODEL_CARD.md) | [Version 2](registry/20261213T030405Z-86bb1b40b55449078d4e0924c32452df/MODEL_CARD.md) |
| --- | ---: | ---: |
| Precision | 80.00% | 98.20% |
| Recall | 100.00% | 99.26% |
| F1 | 88.89% | 98.73% |
| Accuracy | 80.32% | 97.99% |
| False positives | 4,380 | 319 |
| Missed PII passages | 0 | 129 |

False positives fell by **92.72%**. Version 2 met both project targets on
the data used to select its threshold. It has no held-out test score.
Only Version 1 was evaluated on the 20,282 test passages, where it reached
77.69% precision, 100% recall and 87.44% F1.

### Compare thresholds without retraining

From the original checkout with the recorded `reports/final_results.json`,
run `python optimize_threshold.py` to compare cutoffs on validation data.
[The configuration](configs/base.yaml) sets minimum precision to 80%, minimum
recall to 95% and beta to 1.5. To save a separate version, run
`python register_threshold.py`. This creates a new ID and leaves the
deployed version unchanged.

### Hosting and rollback

The [Hugging Face Space](https://huggingface.co/spaces/Janmesh8/aigc5005-pii-checker/tree/main)
uses ZeroGPU with PyTorch scoring and a CPU fallback. The Space specifies
Python 3.12.12 and the local environment uses Python 3.11. Both pin
scikit-learn 1.9.1, NumPy 2.4.6 and joblib 1.6.0.

Both versions remain in the [hosted registry](https://huggingface.co/spaces/Janmesh8/aigc5005-pii-checker/tree/main/registry).
To roll back, set the Space variable `PII_MODEL_VERSION` to
`20261212T162016Z-ed1a103c68664db5a3d5a0f112d3ef98`. After restart, check the
`Loaded PII model` line in the container logs and repeat the examples above.
Version 1 should flag the meeting sentence again.

## Team

| Member | GitHub | Responsibilities |
| --- | --- | --- |
| Bailey Gushue | [baileylgushue-source](https://github.com/baileylgushue-source) | Scope, environment, data preparation, grouped splitting and data tests |
| Yoh Ishigaki | [Yoh-Ishigaki](https://github.com/Yoh-Ishigaki) | Baselines, model comparison, evaluation, error analysis and model tests |
| Sarthak Suman | [sarthak-suman](https://github.com/sarthak-suman) | Configuration, run tracking, registry, model cards and registry tests |
| Janmesh Bhavsar | [janmesh8-maker](https://github.com/janmesh8-maker) | Gradio app, deployment, app and tracking tests, integration and report compilation |

**Acknowledgements.** The team used the AdvPIIBench dataset under CC BY 4.0.
OpenAI ChatGPT and Codex assisted with code, tests, debugging, deployment
and documentation.
