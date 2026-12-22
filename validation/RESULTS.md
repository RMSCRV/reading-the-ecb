# Validation results

Written by `validate.py`. Do not edit by hand.

## Check 1: Published ECB labels

| Model                 | Part   |   Sentences |   Macro F1 |
|:----------------------|:-------|------------:|-----------:|
| CBSI-CentralBank-BERT | choose |         831 |      0.679 |
| CBSI-CentralBank-BERT | test   |         145 |      0.676 |
| CBSI-ModernBERT-base  | choose |         831 |      0.638 |
| CBSI-ModernBERT-base  | test   |         145 |      0.646 |

Test sentences, model in use (CBSI-CentralBank-BERT):

|                 |   Predicted dovish |   Predicted hawkish |   Predicted neutral |
|:----------------|-------------------:|--------------------:|--------------------:|
| Labeled dovish  |                 31 |                   7 |                  15 |
| Labeled hawkish |                  5 |                  28 |                   7 |
| Labeled neutral |                  8 |                   5 |                  39 |

```
              precision    recall  f1-score   support

      dovish       0.70      0.58      0.64        53
     hawkish       0.70      0.70      0.70        40
     neutral       0.64      0.75      0.69        52

    accuracy                           0.68       145
   macro avg       0.68      0.68      0.68       145
weighted avg       0.68      0.68      0.67       145
```

## Check 2: Rate decisions

95 meetings, 2015-03-05 to 2026-12-17. Change is the deposit facility rate decision in percentage points.

| Period | Score | Meetings | Rate changes | Spearman correlation with the change | p |
|---|---|---|---|---|---|
| All | Average of speeches before the meeting | 95 | 24 | 0.33 | < .001 |
| All | Press conference on the day | 95 | 24 | 0.39 | < .001 |
| Before 2022 | Average of speeches before the meeting | 55 | 3 | 0.07 | 0.598 |
| Before 2022 | Press conference on the day | 55 | 3 | 0.26 | 0.059 |
| From 2022 | Average of speeches before the meeting | 40 | 21 | 0.51 | < .001 |
| From 2022 | Press conference on the day | 40 | 21 | 0.45 | 0.004 |

| Decision   |   Meetings |   Speeches before (mean) |   Press conference (mean) |
|:-----------|-----------:|-------------------------:|--------------------------:|
| Cut        |         11 |                   -0.014 |                    -0.019 |
| Increase   |         13 |                    0.094 |                     0.093 |
| No change  |         71 |                   -0.007 |                     0.044 |

The p values treat meetings as independent. They are not, because decisions come in runs, so read the p values as too optimistic. With very few rate changes, as before 2022, the correlation says little, because most policy worked through asset purchases then.
