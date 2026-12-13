# Personal information checker

[Try the public Gradio demo](https://huggingface.co/spaces/Janmesh8/aigc5005-pii-checker) · [Project scope](SCOPE.md) · [Data card](DATA.md) · [Technical report](REPORT.md)

This AIGC5005 project explores whether a classifier could help nonprofit staff
decide which passages need closer privacy review before sharing. The model
flags an entire passage. A reviewer still needs to locate and remove any
personally identifiable information (PII).

**Use fictional text only.** Try `Contact alex@example.com` and select **Check text**.
The checker should flag the passage. It also flagged `The meeting starts tomorrow.`
in our local and hosted checks. This false alarm illustrates why a person
needs to review the result.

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
set "PII_MODEL_VERSION=20261212T162016Z-ed1a103c68664db5a3d5a0f112d3ef98"
python app.py
```

Open the local URL printed in the terminal, usually `http://127.0.0.1:7860`.
Press **Ctrl+C** to stop the server. In a new terminal, activate the environment
and set the variables again. [.env.example](.env.example) lists the values.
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

The Part 4 checkout passed 29 test cases covering data quality, grouped
splitting, model behaviour, configuration, experiment tracking, versioning
and the application. The app tests include empty input, the length limit,
a missing model and a prediction with the registered version.

## Reproduce training and reports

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
| [Final results](reports/final_results.json) | Check split sizes, metrics, threshold, fingerprints and model version. |
| [Error analysis](reports/error_analysis.csv) | Inspect 50 difficult validation examples. |
| [Run records](reports/runs/) | Review settings, training fingerprints and metrics for individual experiments. |
| [Model registry](registry/) | Each new version contains `model.joblib`, `metadata.json` and `MODEL_CARD.md`. Earlier versions are preserved. |

To try a new version, set `PII_MODEL_VERSION` to the new folder name printed
by training and restart the app. The loader verifies the model's SHA-256
hash before loading it. The classifier uses its saved decision threshold.
When comparing historical fingerprints, see [the line-ending explanation](DATA.md#fingerprint).

## Results and deployment

The selected word TF-IDF logistic regression model achieved **100% recall,
77.69% precision and 87.44% F1** on 20,282 held-out synthetic examples.
It met the 95% recall target and fell short of the 80% precision target.
Testing on approved, anonymized nonprofit documents is still needed before
operational use. See the [model card](registry/20261212T162016Z-ed1a103c68664db5a3d5a0f112d3ef98/MODEL_CARD.md).

The [hosted implementation](https://huggingface.co/spaces/Janmesh8/aigc5005-pii-checker/tree/main)
uses free ZeroGPU hardware. It loads the same registered model and applies
the learned weights and threshold using PyTorch for GPU scoring. The Space
uses Python 3.10 and scikit-learn 1.7.2, while the training environment used
Python 3.11 and scikit-learn 1.9.1. Loading across versions produced a
compatibility warning. The two examples above agreed across environments.
These spot checks establish only limited agreement.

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
