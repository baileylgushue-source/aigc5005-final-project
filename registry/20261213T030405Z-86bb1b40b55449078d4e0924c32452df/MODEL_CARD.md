# PII detector model card

## Intended use

Flag text for human privacy review before sharing.

## Model

TF-IDF + Logistic Regression (optimized threshold), version `20261213T030405Z-86bb1b40b55449078d4e0924c32452df`. Validation-selected threshold `0.11895276028207317`.

## Data

AdvPIIBench is a synthetic benchmark used as a stand-in for nonprofit documents.

Training data SHA-256: `6dfe4730f314f20b99b376a9db494e80824005c57eef6ea9e71af7bc0dc75595`.

## Results

- Validation precision: 0.9820
- Validation recall: 0.9926
- Validation F1: 0.9873

No test evaluation for this version.

## Limits

The benchmark contains synthetic English prompts. Performance on real nonprofit documents remains unverified. Use the prediction to support human review.
