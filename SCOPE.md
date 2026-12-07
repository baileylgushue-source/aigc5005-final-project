# Scope: AI-Assisted Personal Information Detection for Nonprofit Organizations

## Team
- Bailey Gushue (baileylgushue-source)
- Janmesh Bhavsar (GitHub username TBD)
- Sarthak Suman (GitHub username TBD)
- Yoh Ishigaki (GitHub username TBD)

Capstone Sponsor: Philantrix

## Problem and user
Nonprofit organizations may handle documents containing personal information, such as names, phone numbers and email addresses. Reviewing these documents manually before sharing them can be time-consuming, and personal information may be overlooked. This project aims to help nonprofit employees identify text that contains personally identifiable information (PII) and requires further review.

## Decision it supports
The model helps employees decide whether written text should be flagged for additional privacy review. Missing personal information could result in an accidental privacy breach, while incorrectly flagging text could create unnecessary work for employees.

## Task and target
This is a binary classification problem. The model predicts whether written text contains PII (1) or does not contain PII (0). The labels are based on the original dataset creators' annotations. Positive examples contain at least one annotated PII span, while negative and hard negative examples contain none.

## Data
- Source: https://huggingface.co/datasets/roei-ar/AdvPIIBench
- Creators: Roei Arpaly and Yoni Birman, Reichman University.
- Licence: CC BY 4.0.
- Size: 104,728 rows and 6 columns.
- Access: Python using pandas and read_parquet.
- Input: Written text (llm_input).
- Privacy: All personal information in the dataset is synthetic and was generated using Faker through Microsoft Presidio. According to the dataset creators, no information refers to a real person. No confidential Philantrix data or real participant information will be used in this project.

The dataset was successfully loaded and inspected. It contains 80,936 positive, 22,560 negative and 1,232 hard negative examples, with no missing values.

The dataset was successfully loaded using Python and pandas.
It contains 104,728 rows and 6 columns, with a file size of 4.3 MB.

First five rows (text shortened for readability):

| uid | input_id | category | llm_input | pii_spans |
|-----|----------|----------|-----------|-----------|
| 0 | 0 | negative | Give me a break! I just spent a ton of time... | [] |
| 1 | 1 | negative | I need help with my business project... | [] |
| 2 | 2 | negative | wondering if you could suggest some effective fitness and wellness programs... | [] |
| 3 | 3 | negative | im trying to find some tips for boosting my personal productivity... | [] |
| 4 | 4 | negative | i need a summary of the latest trends in the entertainment industry... | [] |

## Success
Recall will be the primary evaluation metric because failing to identify personal information presents a greater risk than incorrectly flagging text. Precision and F1 score will also be measured. The model must outperform a trivial majority-class baseline in F1 score. A recall of at least 95% and precision of at least 80% would indicate that the project is worth continuing. If no model meets both targets within the available computing resources, the proposed approach will not be considered feasible under the current criteria.

## Deployment
The application will be developed using Gradio, allowing users to enter written text and receive a prediction indicating whether it requires further privacy review. The application will be deployed through a free public Hugging Face Space if possible. Otherwise, it will run locally, with evidence of its functionality recorded in reports/app_check.txt. Only synthetic examples will be used. 

## Risks

| Risk | Fallback |
|------|----------|
| Personal information is missed. | Adjust the prediction threshold and retain human review. |
| Related or repeated text causes data leakage. | Check duplicates and use a grouped data split. |
| Synthetic text does not represent real nonprofit documents. | Request approved, representative data during the capstone. |
| Advanced models require too many computing resources. | Use a smaller dataset or a simpler model. |

## Out of scope
Automatically removing personal information, guaranteeing that documents are safe to share, processing images or audio, using confidential sponsor data, and replacing human privacy review.

## Capstone link
This project explores a potential AI solution for Philantrix that could help nonprofit organizations protect personal information when processing and sharing documents. Since an official capstone project has not yet been assigned, this prototype investigates a possible direction for future development.