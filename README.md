# Predicting Employee Attrition (Kaggle Playground S6E12)

Predicting the probability that an employee leaves, using [Kaggle Playground Series S6E12](https://www.kaggle.com/competitions/playground-series-s6e12).

**Final private leaderboard:** 0.83779 ROC AUC, rank 1558 (up 141 places from the public leaderboard)

**Best public score:** 0.83805 (CV 0.83667)

![CV AUC progress](progress.png)

## Data

| File | Rows |
|---|---|
| train.csv | 699,689 |
| test.csv | 299,867 |

About 18% of employees in the training data left. The metric is ROC AUC.

The data is not included here. Download it from the competition page. One experiment also used [Employee Attrition & HR Analytics 2026](https://www.kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026) by Udit Jain.

## Approach

1. **Baselines:** LightGBM, CatBoost and XGBoost with stratified 5-fold CV (seed 42).
2. **Shallow trees:** LightGBM with 5 leaves.
3. **Feature engineering:** value counts, digit features and fold-safe target encoding.
4. **CatBoost on categories:** every value, including numbers, also treated as a category.
5. **Blending:** weights chosen on out-of-fold predictions.

## Results

| Step | CV AUC | Public AUC |
|---|---|---|
| LightGBM baseline | 0.83552 | 0.83684 |
| LightGBM + CatBoost | 0.83604 | 0.83721 |
| Weighted 3-model blend | 0.83617 | 0.83727 |
| + shallow LightGBM | 0.83621 | 0.83728 |
| + target encoding model | 0.83648 | 0.83786 |
| CatBoost on categories (single model) | 0.83650 | 0.83796 |
| **Final blend** | **0.83667** | **0.83805** |

The final blend is about half CatBoost on categories and half the earlier blend.

## What did not help

| Experiment | CV AUC | Outcome |
|---|---|---|
| 4 hand-made features | 0.83522 | Dropped (baseline 0.83552) |
| Logistic regression on encodings | 0.83307 | Blend weight 0 |
| Encoded feature pairs | 0.83593 | Too little blend gain |
| Original dataset features | 0.83620 | Almost no change (0.83618 without) |

## What I learned

- Better features and encodings helped more than adding similar tree models.
- Target encoding must be fitted inside each fold to avoid leakage.
- Judge changes by cross-validation, not the public leaderboard.
- Blend weights picked on out-of-fold predictions make the blend CV slightly optimistic.

## How to run

1. Open the notebook on Kaggle and attach the competition data and the extra dataset.
2. Turn on the GPU.
3. Run all cells. A full run takes about two hours.

## Tools

Python, pandas, NumPy, scikit-learn, LightGBM, CatBoost, XGBoost, Matplotlib
