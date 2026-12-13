# Student Performance Prediction – Synent Internship Task 8

**Author:** Chandika Ganewatte

## Problem Statement
Predict a secondary-school student's final grade (`G3`, scale 0–20) from demographic, family, social and school features, and find out which factors matter most.

## Dataset
- **Source:** UCI Machine Learning Repository – *Student Performance* (Cortez & Silva, 2008), Mathematics course (`data/student-mat.csv`)
- 395 students × 33 attributes (semicolon-separated), two Portuguese schools
- Target: `G3` (final grade). `G1` and `G2` are first- and second-period grades.
- No missing values or duplicates; 38 students have `G3 = 0`.

## Approach
1. **Cleaning and EDA:** checked quality, studied grade distribution, correlations and group differences (failures, study time, higher-education goal, support, address).
2. **Preprocessing:** one-hot encoding (41 features), 80/20 train-test split.
3. **Feature selection:** SelectKBest (F-regression), compared with using all features.
4. **Models:** Linear Regression, Decision Tree, Random Forest; the trees tuned with 5-fold grid search.
5. **Evaluation:** RMSE, MAE, R² and "within ±2 grade points" accuracy, against two baselines (predict the mean; predict G3 = G2).
6. **Robustness:** with vs without `G1`/`G2`, and with vs without the `G3 = 0` students.
7. Saved the final model to `models/student_grade_rf.joblib` with a `predict_grade()` helper.

## Results (test set)
| Model | RMSE | R² | Within ±2 |
|---|---|---|---|
| Baseline: mean | 4.55 | – | – |
| Baseline: G3 = G2 | 2.07 | 0.79 | 94.9% |
| Linear Regression | 2.35 | 0.73 | 75.9% |
| Decision Tree (tuned) | 2.47 | 0.70 | 84.8% |
| **Random Forest (tuned)** | **1.97** | **0.81** | 88.6% |

## Key Findings
- Previous grades (`G2`, `G1`) are the dominant predictors; past failures are the strongest background factor.
- Without `G1`/`G2`, R² falls to 0.27, so background data alone is a weak predictor.
- **Honest caveat:** simply predicting G3 = G2 is almost as good as the model. For students who sat the final, it is actually more accurate. The model's edge comes from learning that all 38 zero-grade students have 0 absences, which is a data-recording artifact.
- Best use: mid-year screening of at-risk students, not individual high-stakes decisions.

## How to Run
```bash
pip install -r requirements.txt
jupyter notebook Student_Performance_Prediction_Synent_Internship.ipynb
```
Quick prediction after running the notebook: `predict_grade({...})` (see the last code cell).

## Limitations
Small dataset (395 students, one subject, two schools); a single random split, so test metrics (79 students) are noisy; associations, not causes.

##Deploy_Link
https://synent-task8-studentperformanceprediction-chandika-whwok9mtzh9.streamlit.app/
