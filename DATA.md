# Data card: AI-Assisted Personal Information Detection for Nonprofit Organizations

## Source and licence

- Dataset: [AdvPIIBench](https://huggingface.co/datasets/roei-ar/AdvPIIBench)
- Dataset revision used by the project loader: `02741d9f99a91b8fdcf48f4316a2c73be7a7449a`
- Creators identified in the project scope: Roei Arpaly and Yoni Birman, Reichman University.
- Licence recorded in the Part 1 project scope: **CC BY 4.0**. Retain attribution and check the dataset card/licence terms when redistributing dataset-derived material.
- Loading method: `pandas.read_parquet()` using the Hugging Face `hf://` dataset URL.

## Kind of data

A public benchmark of AI prompts containing synthetic PII examples and negative/hard-negative examples. The project scope reports that the personal information was generated with Faker through Microsoft Presidio and that the dataset creators state it does not refer to real people. It is not real Philantrix participant data or a representative sample of nonprofit reports.

## Size and columns

The original dataset contains **104,728 rows and six columns**. The Part 1 scope identifies the following fields:

| Column | Meaning | Known at prediction time? | Used? | Reason if not used |
|---|---|---|---|---|
| `llm_input` | Text presented to the PII detector | Yes | Yes — input feature | This is the text to be screened. |
| `category` | Original dataset category (`positive`, `negative`, `hard negative`) | No | Used only to derive target | This is the source annotation, not an inference-time feature. |
| `uid` | Row identifier | Not a text feature | No | Identifier only; not meaningful text evidence. |
| `input_id` | Original input/group identifier | Available as dataset metadata | Grouping only | Used to keep related versions in one split, not as a predictive feature. |
| `pii_spans` | Annotated PII spans | No | No — annotation/target derivation context | Annotation information is unavailable at prediction time and would leak the answer. |
| Sixth source column | The project scope records six source columns, but its name and definition are not documented in the supplied Part 1 scope excerpt. | To verify from loaded schema | Not used unless explicitly justified | Do not infer or add a feature until the exact source schema is checked. |

The project loader derives `contains_pii = 1` when `category == "positive"` and `0` otherwise. The feature module uses `llm_input` as the text input and the group split uses `input_id`.

## Label

Binary target: `contains_pii`.

- `1`: source category is `positive`, meaning at least one PII span is annotated.
- `0`: source category is `negative` or `hard negative`, meaning no PII span is annotated.

The labels originate from the dataset creators' annotations. The project did not independently verify every annotation.

## Quality

The original class counts recorded in the project scope are:

| Source category | Rows |
|---|---:|
| Positive | 80,936 |
| Negative | 22,560 |
| Hard negative | 1,232 |
| Total | 104,728 |

The project cleaning script removes duplicate `llm_input` text and resets the row index. The completed Part 2 run reports **103,630 rows after cleaning**. The Part 1 scope reports no missing values in its initial inspection. The Part 2 fingerprint is:

`e497bd6529b0e4d7976204265f04a912d450308d722d449f73aa750a0b9754ca`

The grouped split uses `input_id` to reduce leakage from related versions of the same original input. The recorded split is 61,092 training rows, 22,256 validation rows and 20,282 test rows.

## Bias and privacy

- The dataset is synthetic AI-prompt text; it may not reflect the writing style, document structure, languages, or PII distribution of actual nonprofit reports.
- The project scope reports that no real-person information is intended to be present in the source data.
- The model can confuse discussion of sensitive topics with actual disclosure of identifying information. The Part 2 false-positive examples demonstrate this limitation.
- No real Philantrix participant records, confidential sponsor documents, or credentials should be added to the repository.
- Any future sponsor-data evaluation must use explicit approval, appropriate anonymization, access controls and an agreed retention policy.

## Fingerprint

Data fingerprint recorded by the completed Part 2 training run:

`e497bd6529b0e4d7976204265f04a912d450308d722d449f73aa750a0b9754ca`

The training script and result JSON are the run-level sources of truth for this fingerprint. Preserve it when Part 3 adds experiment tracking and model versioning.

## Confidentiality statement

The repository contains code, documentation and benchmark-derived reports. It must not contain confidential Philantrix material, real participant information, credentials, `.env` files, or restricted data. The project scope states that only synthetic examples will be used in the application. Confirm team/sponsor approval before any future use of sponsor data.
