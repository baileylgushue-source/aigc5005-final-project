# AI-Assisted Personal Information Detection for Nonprofit Organizations

## Summary

**Version 2 meets the [project targets](SCOPE.md) on validation data.** It achieved 98.20% precision and 99.26% recall on 22,256 synthetic passages. Raising the decision threshold reduced false alarms by 92.72% but introduced 129 missed disclosures. We recommend further evaluation with human reviewers before Philantrix uses the checker for release decisions.

We used the same validation passages to choose the cutoff and measure its performance. Only Version 1 has a held-out test result. Its precision of 77.69% fell below the 80% target, while recall reached 100%.

## Problem and capstone link

Nonprofit staff may need to check reports for names, phone numbers or email addresses before sharing them. A missed disclosure could expose a participant’s information. False alarms also matter because each one asks a staff member to read another passage.

Our prototype asks whether text classification can help staff prioritize passages for a closer look. It gives one decision per passage. A reviewer must locate any sensitive details, decide what to remove and authorize release. We used fictional examples in the demo and had no access to confidential Philantrix documents.

## Data availability and quality

We loaded Roei Arpaly and Yoni Birman’s [AdvPIIBench](https://huggingface.co/datasets/roei-ar/AdvPIIBench) from Hugging Face under CC BY 4.0. The [loader](src/pii_detector/data.py) reads the Parquet file with pandas at revision `02741d9f99a91b8fdcf48f4316a2c73be7a7449a`. The six original columns describe synthetic AI prompts and their annotations. The dataset included 80,936 positive, 22,560 negative and 1,232 hard-negative examples.

| Data quality check | Finding |
|---|---|
| Original rows | 104,728 |
| Missing values or empty text | None found |
| Repeated passages removed | 1,098 |
| Cleaned rows | 103,630 |
| Positive / negative after cleaning | 79,838 / 23,792 |

About 77% of the cleaned examples contain labelled PII. A classifier that flags every passage can therefore earn a high F1 score while saving reviewers no work. Hard negatives are especially useful because they resemble personal information without a labelled disclosure.

The team found no conflicting labels for identical text and no disagreement between the categories and annotated spans. Both come from the same dataset, so this comparison provides a consistency check. Independent reviewers would still need to establish how well the labels match a nonprofit’s disclosure policy. The prompts may underrepresent real report formats, languages and indirect identifiers.

### Dataset fingerprint verification

The team reproduced two SHA-256 values from the same 103,630 cleaned rows. The difference came from the line endings used during CSV serialization. The [data card](DATA.md#fingerprint) records both full hashes. The updated loader sorts by `uid` and explicitly uses LF line endings, producing a cleaned-data hash beginning `314c79c4`. The earlier run in [final_results.json](reports/final_results.json) records `e497bd65` for the full cleaned dataset and `717ccf3b` for the training subset. A future run should compare the same subset and serialization method before attributing a hash change to new data.

## Approach and why

We derived `contains_pii` from `category`, mapping positive to 1 and both negative categories to 0. The classifier sees only `llm_input`, the text available at prediction time. The category, target and `pii_spans` would reveal the answer. The row identifier `uid` has no meaning for a new passage, and the benchmark’s `attack_target` is unavailable to the user.

Several prompts can share an original `input_id`. We kept each group together using two [grouped splits](src/pii_detector/split.py) with seed 42. The first reserved 40% of groups and the second divided that reserve equally. Group sizes vary, which explains the unequal row counts. The team verified that no group crossed splits.

| Split | Rows | Use |
|---|---:|---|
| Training | 61,092 | Fit vocabularies and model parameters |
| Validation | 22,256 | Compare candidates, choose thresholds and examine errors |
| Test | 20,282 | Evaluate Version 1 once |

We compared an always-positive baseline with three trained approaches. Word TF-IDF with logistic regression gives a simple CPU-friendly model. A PyTorch multilayer perceptron tested whether nonlinear combinations of the same word features improved detection. Character TF-IDF with a linear classifier trained by stochastic gradient descent tested whether short character patterns captured identifiers missed by word features.

For the original Version 1 comparison, the [threshold selection code](src/pii_detector/modeling.py) prioritizes recall among validation thresholds achieving at least 80% precision. When several thresholds produce the same maximum recall, it takes the first qualifying threshold in ascending order. This favours a lower cutoff even when a higher cutoff could reduce false alarms at the same recall. We selected logistic regression because its validation recall and F1 tied the alternatives and it requires less inference machinery than the neural network.

### Configuration, tracking and model versioning

[Training](train.py) reads the split seed, output paths, vectorizer settings and model options from [base.yaml](configs/base.yaml). The environment variable `PII_CONFIG` selects an alternate YAML file. Version 1 defined the precision floor and tie tolerance in Python. Version 2 records its precision floor, recall floor and beta in the `threshold_optimization` section of the configuration.

The seven original [run records](reports/runs/) cover the baseline, logistic regression, three PyTorch seeds, the character model and the Version 1 test evaluation. A separate [Version 2 run record](reports/runs/20261213T030408Z-8c3c535a529f4b6490c6bb679a40f112.json) documents threshold optimization. Each stores settings, metrics and a training fingerprint. The [registry](src/pii_detector/registry.py) writes the model, metadata and generated model card into a staging folder before publishing a unique version. Metadata includes library versions, evaluation scores, the threshold and a SHA-256 checksum. The loader checks the file against that checksum before loading it. An automated test confirms that saving twice preserves both versions.

## Baseline and final results

### Original validation comparison

| Approach | Precision | Recall | F1 | Accuracy | Spread |
|---|---:|---:|---:|---:|---|
| Majority class | 0.7872 | 1.0000 | 0.8810 | 0.7872 | Deterministic |
| Word TF-IDF + logistic regression | 0.8000 | 1.0000 | 0.8889 | 0.8032 | One run |
| PyTorch MLP, mean of three seeds | 0.8000 | 1.0000 | 0.8889 | 0.8032 | F1 SD 0.0000 |
| Character TF-IDF + SGD | 0.8000 | 1.0000 | 0.8889 | 0.8032 | One run |

The [validation comparison](reports/model_comparison.csv) shows an F1 improvement of 0.0079 over the baseline. All three trained approaches fell within the 0.01 tolerance for both recall and F1. PyTorch seeds 42, 43 and 44 produced the same recall and F1 at the reported precision. That result describes initialization variability on one fixed split. Performance across different document groups remains uncertain.

### Version 1 only – held-out test results

| Measure | Test result |
|---|---:|
| Precision | 77.69% |
| Recall | 100.00% |
| F1 | 87.44% |
| Accuracy | 78.03% |
| Average precision | 0.9988 |
| ROC-AUC | 0.9958 |
| Validation-selected threshold | 0.008834297530589478 |

**Review workload was the limiting factor.** From the full-precision test metrics and row count, we reconstructed 15,517 true positives, 4,456 false positives, 309 true negatives and zero false negatives. A reviewer following every flag would read 19,973 of 20,282 passages. Only 309 passages would avoid priority review. These counts come from the recorded scores, without a second test evaluation.

The high ROC-AUC suggests that the model generally ranked positive examples above negatives. The selected cutoff still flagged 93.52% of negative examples. Precision fell 2.31 percentage points below target. We therefore examined how much the review workload could change by adjusting the cutoff alone.

### Version 1 error analysis

The [50 difficult validation examples](reports/error_analysis.csv) were all false positives. We observed two patterns in this selected sample.

1. **Sensitive subjects can trigger a flag.** A question about checking passport validity received a score of about 0.728 despite giving no passport number. Topic words may resemble those in disclosures.
2. **References to other people can trigger a flag.** A question about helping a friend open a business account scored about 0.511 without identifying the friend. The word features may capture financial and relationship terms while missing the hypothetical context.

The examples suggest explanations to test. The sample does not establish how often each pattern occurs or which real disclosures the model might miss.

### Version 2 – validation results after threshold optimization

We kept the trained model and changed the score required to flag a passage. The [selection algorithm](src/pii_detector/threshold.py) considered thresholds with at least 80% precision and 95% recall. It maximized the F-beta score with beta set to 1.5, giving recall more weight than precision. It broke ties by preferring higher recall, then higher precision.

The [comparison record](reports/threshold_comparison_20261213T030405Z-86bb1b40b55449078d4e0924c32452df.json) covers the same 22,256 validation passages for both versions. The [registration script](register_threshold.py) saved Version 2 separately without retraining or evaluating it on the test split.

| Validation measure | Version 1 | Version 2 |
|---|---:|---:|
| Decision threshold | 0.008834297530589478 | 0.11895276028207317 |
| Precision | 80.00% | 98.20% |
| Recall | 100.00% | 99.26% |
| F1 | 88.89% | 98.73% |
| Accuracy | 80.32% | 97.99% |
| True positives | 17,521 | 17,392 |
| False positives | 4,380 | 319 |
| True negatives | 355 | 4,416 |
| False negatives | 0 | 129 |
| Total passages flagged | 21,901 | 17,711 |

**Review workload and missed disclosures.** Version 2 avoided 4,061 false alarms, a 92.72% reduction. The total number of flags fell by 4,190 because the model also missed 129 passages containing PII. Staff relying only on flags would overlook those passages. We have yet to measure the time saved in an actual review workflow.

Version 2 exceeded the majority baseline F1 of 88.10% and met both targets on validation. A fresh evaluation is needed to estimate performance on unseen documents.

## Deployment

Open the [public Gradio Space](https://huggingface.co/spaces/Janmesh8/aigc5005-pii-checker), enter fictional text and select **Check text**. The checker rejects blank entries and passages longer than 10,000 characters. To run locally, follow the [installation instructions](README.md), set `PII_MODEL_VERSION` to the version below and run `python app.py`. The app reports a missing model at startup.

**Active model** [Version 2](registry/20261213T030405Z-86bb1b40b55449078d4e0924c32452df/MODEL_CARD.md)

`20261213T030405Z-86bb1b40b55449078d4e0924c32452df`

**Rollback model** [Version 1](registry/20261212T162016Z-ed1a103c68664db5a3d5a0f112d3ef98/MODEL_CARD.md)

`20261212T162016Z-ed1a103c68664db5a3d5a0f112d3ef98`

The [ZeroGPU Space](https://huggingface.co/spaces/Janmesh8/aigc5005-pii-checker/tree/main) runs Python 3.12.12. PyTorch applies the saved logistic regression weights and intercept, and the app compares the score with the registered threshold. The local application uses Python 3.11. Both environments specify scikit-learn 1.9.1, NumPy 2.4.6 and joblib 1.6.0. An earlier local Version 1 prediction took about 0.052 seconds after loading. This measurement excludes startup and network time.

After updating `PII_MODEL_VERSION`, we confirmed the Version 2 ID in the container logs. Three consecutive hosted requests completed successfully and agreed with the local results.

| Fictional input | Version 2 result |
|---|---|
| `The committee meets on Tuesday.` | No PII flagged |
| `My email address is alex@example.com.` | Possible PII detected |
| `The meeting starts tomorrow.` | No PII flagged |

Version 1 incorrectly flagged the meeting sentence. Version 2 cleared it, but still flagged `It is sunny outside.` during a separate local check. These examples illustrate individual decisions. They cannot establish reliability across document types.

A sponsor pilot would need an access-controlled service, an approved data retention policy, a trusted model store and a named reviewer. Staff should keep real participant data out of the public Space. The sponsor should first test a private CPU deployment with the training library versions and verify rollback to a previous model.

## Technical risks that remain

| Risk | Evidence | Likelihood and impact | First three weeks of the capstone |
|---|---|---|---|
| Excessive review workload | Version 2 flagged 17,711 of 22,256 validation passages | High workload on this benchmark, staff cost unknown | Measure minutes per batch against manual review. |
| Missed disclosures in real documents | Version 2 missed 129 synthetic PII passages | Unknown likelihood, high privacy impact | Obtain approved anonymized examples and retain human release decisions. |
| Group leakage or changed data | Multiple prompts share an ID and historical hashes differ | Low with current checks, high evaluation impact | Check group separation and compare standardized fingerprints for matching subsets. |
| Configuration and tracking drift | The example environment selects Version 1 while the Space uses Version 2 | Possible, high impact on flags | Verify the loaded ID and threshold against the registry at startup. |
| Runtime incompatibility | Local and hosted Python versions and scoring paths differ | Three examples agreed, broader impact unknown | Compare scores near the cutoff on a fixed sample. |
| Exposure through public input | Anyone can submit text to the demo | Possible, high privacy impact | Keep the demo fictional and restrict pilot access, logging and retention. |

## Plan for the capstone

1. **Week 1.** Ask Philantrix for approved anonymized excerpts representing common report types, languages and ambiguous cases. Agree on what counts as a disclosure, how reviewers resolve disagreements and how much review time staff can afford.
2. **Week 2.** Group examples by source document. On a new validation set, examine missed disclosures at the Version 2 cutoff and compare alternatives that retain at least 95% recall. Track false alarms by document type and measure review time against manual review.
3. **Week 3.** Freeze the model and cutoff before evaluating on a fresh held-out sample. Compare local and hosted predictions and investigate disagreements. Recommend a supervised pilot only if recall reaches 95%, precision reaches 80%, F1 beats the majority baseline and review time falls within the sponsor’s agreed budget. Otherwise, continue manual review and reassess the approach.

## Team and sources

| Team member | GitHub | Contribution |
|---|---|---|
| Bailey Gushue | baileylgushue-source | Scope, environment, data quality, grouped splits, tests and documentation |
| Yoh Ishigaki | Yoh-Ishigaki | Baselines, training, framework comparison, evaluation, error analysis and model tests |
| Sarthak Suman | sarthak-suman | Configuration, experiment tracking, model registry, model cards and registry tests |
| Janmesh Bhavsar | janmesh8-maker | Application, deployment, configuration and app tests, integration review and report compilation |

- Roei Arpaly and Yoni Birman, [AdvPIIBench](https://huggingface.co/datasets/roei-ar/AdvPIIBench), CC BY 4.0. The [data card](DATA.md) documents the revision, columns and cleaning decisions.
- AIGC5005 course [report template](templates/REPORT.md) and the team’s *5005-FINALE PROJECT PLAN* guided the structure and division of work.
- Project evidence includes the [training results](reports/final_results.json), [Version 2 model card](registry/20261213T030405Z-86bb1b40b55449078d4e0924c32452df/MODEL_CARD.md) and [application tests](tests/test_app.py).
- Software references include [scikit-learn](https://scikit-learn.org/stable/), [PyTorch](https://pytorch.org/docs/stable/), [Gradio](https://www.gradio.app/docs) and [Hugging Face Spaces](https://huggingface.co/docs/hub/spaces).
- OpenAI ChatGPT and Codex assisted with code, tests, troubleshooting, deployment, interpretation of recorded results and drafting the documentation.
