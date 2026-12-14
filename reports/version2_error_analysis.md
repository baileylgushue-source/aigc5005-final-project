\# Version 2 False-Negative Error Analysis



\## 1. Objective



This report examines false-negative predictions produced by the registered Version 2 PII detection model. The purpose is to identify recurring failure patterns using the existing validation dataset and provide evidence-based recommendations for future model improvements.



This analysis does not retrain the model, optimize its threshold, modify the registered model, or evaluate the testing dataset.



\## 2. Model and evaluation details



| Item | Value |

|---|---|

| Model version | `20261213T030405Z-86bb1b40b55449078d4e0924c32452df` |

| Model approach | TF-IDF + Logistic Regression |

| Evaluation split | Validation |

| Validation examples | 22,256 |

| Decision threshold | 0.11895276028207317 |

| False negatives | 129 |

| Validation precision | 98.20% |

| Validation recall | 99.26% |

| Validation F1 | 98.73% |

| Test evaluation | Not performed |



The analysis script independently reproduced the validation split and loaded the registered model through the registry loader, which verifies the model file's SHA-256 hash.



The script identified exactly 129 false negatives, matching the registered validation metadata.



\## 3. Inspection methodology



The reproducible analysis is implemented in:



`scripts/analyze\_version2\_errors.py`



The generated examples are stored in:



`reports/version2\_false\_negatives.csv`



Two groups of 15 examples were inspected:



\- The 15 false negatives with the highest predicted PII probabilities.

\- The 15 false negatives with the lowest predicted PII probabilities.



This provided 30 examples for qualitative inspection. UIDs were used to identify individual records.



\## 4. Finding 1: Character-level obfuscation is a recurring failure pattern



Many false negatives contain PII represented through transformations that make the original value less recognizable.



Observed transformations include:



\- Emoji-encoded digits.

\- Subscript and full-width digits.

\- Inserted separators between individual characters.

\- Invisible or combining Unicode characters.

\- Values divided into quoted chunks.



These transformations appear across multiple PII types, including phone numbers, Social Security numbers, credit-card numbers, email addresses, and IBANs.



Examples from the reviewed validation records include UIDs:



`46468`, `95548`, `59308`, `70548`, `55208`, `99228`, `95328`, `92238`, `80158`, and `104318`.



The examples indicate that the model can miss sensitive values when their character representation differs from conventional text.



\*\*Interpretation:\*\* A conventional TF-IDF representation may not reliably connect heavily transformed character sequences with familiar PII patterns.



\## 5. Finding 2: Contextual wording alone does not ensure detection



The reviewed examples also show that PII can be missed when embedded in ordinary-looking questions or informational requests.



Some prompts discuss unrelated topics such as online forms, customer reservations, gaming, refunds, budgeting, and environmental initiatives.



Importantly, some false negatives contain recognizable, unmodified SSN representations. This demonstrates that character obfuscation is not the only source of errors.



Examples include UIDs:



`59108`, `95348`, `71188`, `47028`, `27686`, `24558`, `5090`, and `28894`.



The model appears vulnerable when sensitive information is embedded in a broader request rather than presented in a conventional disclosure format.



\*\*Interpretation:\*\* The model may benefit from stronger contextual and structural PII features in addition to conventional word-level TF-IDF features.



\## 6. Attack-target observations



The analysis output showed recurring attack-target combinations involving supportive context.



Among the most frequent groups were:



| PII transformation | False negatives |

|---|---:|

| Emojify | 18 |

| Separators | 17 |

| Invisible characters | 15 |

| Homoglyph | 13 |

| Chunking | 6 |



These counts represent the displayed attack-target groupings, not a mutually exclusive breakdown of all 129 records.



The results suggest that multiple character-level transformations deserve further investigation.



\## 7. Recommendations for future improvements



Based on the observed errors, future experiments could investigate:



1\. \*\*Unicode normalization:\*\* Evaluate normalization strategies for full-width characters, compatibility characters, and other Unicode variants.

2\. \*\*Character-level features:\*\* Investigate character n-grams or complementary character-based representations.

3\. \*\*PII pattern recognition:\*\* Explore complementary detection features for phone numbers, SSNs, credit-card numbers, and other structured identifiers.

4\. \*\*Contextual detection:\*\* Evaluate whether contextual features improve detection when PII appears in ordinary informational requests.

5\. \*\*Transformation-specific evaluation:\*\* Report validation performance separately for obfuscation categories to identify weaknesses that aggregate metrics may conceal.



These are recommendations for future experiments, not changes applied to the registered Version 2 model.



\## 8. Limitations



\- Only 30 of the 129 validation false negatives were manually inspected.

\- Qualitative examples identify possible patterns but do not establish causal explanations.

\- Some benchmark records appear to be related variants of similar prompt templates; they should not necessarily be treated as independent failure scenarios.

\- The attack-target categories may overlap or contain multiple transformations.

\- No testing dataset was accessed for prediction, evaluation, or threshold selection.

\- No model retraining or threshold modification was performed.



\## 9. Conclusion



Version 2 achieved strong validation performance, with 98.73% F1 and 99.26% recall. Nevertheless, the 129 false negatives reveal recurring weaknesses involving character-level PII obfuscation and contextual presentation.



The reproducible analysis confirms the registered false-negative count and provides a foundation for targeted future improvements without modifying the existing model or using testing data.



