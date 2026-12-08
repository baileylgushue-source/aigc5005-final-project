# AI-Assisted Personal Information Detection for Nonprofit Organizations: Technical Report

## Summary

*To be completed by Part 4.*

## Problem and capstone link

Nonprofit organizations may handle personal information when creating and sharing documents. Manually reviewing these documents can be time-consuming, and personal information may accidentally be missed.

This project explores whether AI can detect personally identifiable information (PII), such as names, addresses and phone numbers, and flag text for further human review.

This relates to our upcoming capstone with Philantrix through its focus on nonprofit organizations, document processing and responsible AI use. Since we have not yet received our official capstone requirements or data, this project explores a potential use of AI without using confidential company information.

## Data availability and quality

We used the publicly available AdvPIIBench dataset from Hugging Face, licensed under CC BY 4.0.

The original dataset contained 104,728 rows and six columns. There were no missing values or empty text entries. However, 1,098 repeated text entries were removed, leaving 103,630 rows.

A new target column, `contains_pii`, was created:

| Label | Meaning | Count |
|---|---|---:|
| 1 | Contains PII | 79,838 |
| 0 | Does not contain PII | 23,792 |

Approximately 77% of the entries contain PII, which may cause the model to favour predicting that personal information is present.

The dataset contains text prompts rather than actual nonprofit documents, which may affect how well the model performs in real situations. The dataset's privacy conditions still require confirmation.

## Approach and why

### Feature and target selection

The model will only receive written text (`llm_input`) to predict whether personal information is present (`contains_pii`). Other columns were excluded because they could reveal the correct answer or would not be available when using the tool.

### Data splitting

| Dataset | Rows |
|---|---:|
| Training | 61,092 |
| Validation | 22,256 |
| Testing | 20,282 |

Related text entries were kept together using `input_id` to prevent data leakage. We confirmed that no input IDs appeared across multiple groups.

A fixed random seed of 42, a fixed dataset version and data fingerprints were used to help ensure that all team members work with the same data and splits.

### Model selection and training

*To be completed by Part 2.*

### Configuration, tracking and model versioning

*To be completed by Part 3.*

## Baseline and final results

*To be completed by Part 2.*

## Deployment

*To be completed by Part 4.*

## Technical risks that remain

| Risk | Evidence | Likelihood | Impact | Proposed action |
|---|---|---|---|---|
| Data differs from real documents | Dataset contains text prompts. | High | High | Test on approved nonprofit documents when available. |
| Unequal class sizes | 77% of entries contain PII. | Medium | Medium | Evaluate performance for both labels. |
| Personal information may be missed | Model accuracy has not yet been established. | Unknown | High | Maintain human oversight. |

*Additional risks to be added by other team members.*

## Plan for capstone

*To be completed as a team.*

## Team and sources

Dataset: https://huggingface.co/datasets/roei-ar/AdvPIIBench

Licence: CC BY 4.0.

*Team contributions, additional references and AI-use acknowledgements to be added.*