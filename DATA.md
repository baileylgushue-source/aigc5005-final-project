# Data card: AI-Assisted Personal Information Detection for Nonprofit Organizations

## Source and licence

The dataset used for this project is AdvPIIBench, created by Roei Arpaly and Yoni Birman from Reichman University.

Source: https://huggingface.co/datasets/roei-ar/AdvPIIBench

The dataset is publicly available under the CC BY 4.0 licence, which allows reuse and modification with attribution. It is loaded directly from Hugging Face using Python and pandas.

Dataset revision: 02741d9f99a91b8fdcf48f4316a2c73be7a7449a

## Kind of data

This is a publicly available synthetic dataset being used as a stand-in for nonprofit documents. The dataset contains realistic written text with and without artificially generated personal information.

No sponsor data is being used.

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

## Bias and privacy

The dataset only contains English text and may not represent other languages, writing styles or the types of documents used by nonprofit organizations.

The majority of entries contain personal information, which may not reflect how frequently personal information appears in real nonprofit documents.

According to the dataset creators, all PII is artificially generated and does not refer to real individuals.

The model may perform differently when presented with real nonprofit documents. Its predictions should support human review rather than determine whether a document is completely safe to share.

## Fingerprint

SHA-256 fingerprint of the cleaned dataset:

314c79c40ba23a1a4b8abb996d8dfae2a98c4f467652336680e220f4293f9cd8

SHA-256 fingerprint of the training data:

6dfe4730f314f20b99b376a9db494e80824005c57eef6ea9e71af7bc0dc75595

These fingerprints allow the team to verify that the same data is being used when training and evaluating models.

## Confidentiality statement

The repository is intended to contain project code, documentation, configuration files, model files and evaluation results.

No confidential sponsor documents, real participant records or private organizational information will be included.

The raw dataset is excluded from Git and can be retrieved from its public source using the data loading script.

Only synthetic examples should be entered into the public demonstration application.

Team confirmation of this confidentiality statement is pending.
