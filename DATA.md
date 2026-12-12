# Data card: AI-Assisted Personal Information Detection for Nonprofit Organizations

## Source and licence

The dataset used for this project is AdvPIIBench, created by Roei Arpaly and Yoni Birman from Reichman University.

Source: https://huggingface.co/datasets/roei-ar/AdvPIIBench

The dataset is publicly available under the CC BY 4.0 licence, which allows reuse and modification with attribution. It is loaded directly from Hugging Face using pandas.read_parquet().

Dataset revision: 02741d9f99a91b8fdcf48f4316a2c73be7a7449a

## Kind of data

This is a publicly available synthetic dataset being used as a stand-in for nonprofit documents. It contains AI prompts with and without artificially generated personal information, including negative and hard-negative examples.

According to the project scope, the personal information was generated using Faker through Microsoft Presidio.

No sponsor data or real Philantrix participant records are being used.

## Size and columns

The original dataset contains 104,728 rows and 6 columns. After removing duplicate text and creating the target column, the dataset contains 103,630 rows and 7 columns.

| Column | Meaning | Known at prediction time? | Used? | Reason if not used |
|--------|---------|---------------------------|-------|--------------------|
| uid | Unique row identifier | No | No | Identifies the dataset row |
| input_id | Identifier for related text entries | No | Grouping only | Prevents related entries from appearing in different splits |
| category | Original classification | No | Target creation only | Reveals the correct answer |
| attack_target | Information targeted during an attack | No | No | Not available for new text |
| llm_input | Written text | Yes | Yes | Main model input |
| pii_spans | Locations and types of personal information | No | No | Reveals the correct answer |
| contains_pii | Whether the text contains PII | No | Target only | The answer the model must predict |

## Label

The original labels were provided by the dataset creators. Our team converted these labels into a binary target called contains_pii.

- 1: Positive, meaning personal information is present.
- 0: Negative or hard negative, meaning no labelled personal information is present.

Hard negatives contain information that may resemble PII but is not labelled as PII.

The original categories were compared against the PII annotations, and no inconsistencies were found. However, this does not guarantee that every original annotation is correct.

## Quality

The original dataset was inspected for missing values, duplicate entries, conflicting labels and unusual text lengths.

Original class distribution:

| Category | Rows |
|----------|-----:|
| Positive | 80,936 |
| Negative | 22,560 |
| Hard negative | 1,232 |
| Total | 104,728 |

Data quality checks:

- Missing values: 0
- Duplicate row identifiers: 0
- Duplicate text entries removed: 1,098
- Conflicting labels for identical text: 0
- Empty text entries: 0
- Remaining duplicate text entries: 0

The shortest text contains 4 words, and the longest contains 429 words. The average text length is approximately 52 words. Shorter and longer entries were retained because personal information can appear in text of any length.

After cleaning, the dataset contains:

- Contains PII: 79,838 rows (77.04%)
- Does not contain PII: 23,792 rows (22.96%)

The dataset is imbalanced because most entries contain PII.

The data was divided into training, validation and testing sets using input_id to keep related text entries together.

| Split | Rows |
|-------|-----:|
| Training | 61,092 |
| Validation | 22,256 |
| Testing | 20,282 |
| Total | 103,630 |

No input IDs overlap between the three sets.

The completed Part 2 training run also reports 103,630 cleaned rows and the same split sizes.

## Bias and privacy

The dataset only contains English text and may not represent other languages, writing styles or the types of documents used by nonprofit organizations.

The majority of entries contain personal information, which may not reflect how frequently personal information appears in real nonprofit documents.

According to the dataset creators, all PII is artificially generated and does not refer to real individuals.

The Part 2 false-positive examples demonstrate that the model can confuse discussions of sensitive topics with actual disclosure of identifying information.

The model may perform differently when presented with real nonprofit documents. Its predictions should support human review rather than determine whether a document is completely safe to share.

Any future evaluation using sponsor data must receive approval and follow appropriate anonymization, access controls and retention policies.

## Fingerprint

SHA-256 fingerprint of the cleaned dataset:

314c79c40ba23a1a4b8abb996d8dfae2a98c4f467652336680e220f4293f9cd8

Original SHA-256 fingerprint of the training data recorded in Part 1:

6dfe4730f314f20b99b376a9db494e80824005c57eef6ea9e71af7bc0dc75595

Historical fingerprint recorded by the completed Part 2 training run:

e497bd6529b0e4d7976204265f04a912d450308d722d449f73aa750a0b9754ca

### Fingerprint verification

The fingerprint function selects uid, input_id, llm_input and contains_pii, sorts the data by uid, converts it to CSV format and generates a SHA-256 hash.

The difference between the Part 1 and Part 2 cleaned dataset fingerprints was investigated on December 12, 2026.

Both fingerprints were successfully reproduced using the same 103,630 cleaned rows. The difference was caused by CSV line endings:

- Mac/Linux uses LF (\n).
- Windows uses CRLF (\r\n).

The fingerprint function in src/pii_detector/data.py was updated to explicitly use lineterminator="\n" so that future fingerprints are consistent across operating systems.

The historical Part 2 fingerprint is preserved in reports/final_results.json to maintain an accurate record of the completed training run. Future experiment tracking and model versioning should use the standardized fingerprint function.

No changes were made to the dataset cleaning process, split sizes or historical model evaluation results as part of this fix.

## Confidentiality statement

The repository is intended to contain project code, documentation, configuration files, model files and benchmark-derived evaluation results.

No confidential sponsor documents, real participant records, credentials, .env files or private organizational information will be included.

The raw dataset is excluded from Git and can be retrieved from its public source using the data loading script.

Only synthetic examples should be entered into the public demonstration application.

Team confirmation of this confidentiality statement is pending. Team and sponsor approval must be obtained before any future use of sponsor data.
