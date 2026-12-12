# PII detector model card

## Intended use

Flag text for human privacy review before sharing.

## Model

TF-IDF + Logistic Regression, version `20261212T162016Z-ed1a103c68664db5a3d5a0f112d3ef98`. Validation-selected threshold `0.008834297530589478`.

## Data

AdvPIIBench is a synthetic benchmark used as a stand-in for nonprofit documents.

Training data SHA-256: `717ccf3ba4baabdfa10b2f9f817e741c38c94c813a20ef454201231839335e67`.

## Results

- Test precision: 0.7769
- Test recall: 1.0000
- Test F1: 0.8744

## Limits

The benchmark contains synthetic English prompts. Performance on real nonprofit documents remains unverified. Use the prediction to support human review.
