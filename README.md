# Explainable ML for Adult Autism Screening

I built a classifier for ASD traits from the AQ-10 screening questionnaire, explained each prediction answer by answer, and then tested whether the model was actually needed. **It was not: the dataset's label is exactly "total AQ-10 score is at least 7", and a one-line rule reproduces it perfectly.** This repo documents that finding, the evidence for it, and an explainable demo built on the simplest model that works.

> **Live demo:** https://autism-screening-xai-gsxuzhezwwrypahaqyo6mg.streamlit.app/
> **Disclaimer:** educational project, not a diagnostic tool.

## Problem
A screening questionnaire gives a score; a user or clinician also wants to know *why* a result came out the way it did, and a data scientist wants to know whether a model adds anything beyond the score.

## Data
[UCI Autism Screening Adult dataset](https://archive.ics.uci.edu/dataset/426/autism+screening+adult) (please credit the dataset donor listed on that page): 704 records (189 ASD-positive, 26.8%), 10 AQ-10 answers (`A1_Score`-`A10_Score`), age, gender, ethnicity, jaundice at birth, family history and country.
Download `Autism-Adult-Data.arff` into `data/`.

## Approach
1. **EDA:** class balance, age outliers, ASD rate per group, and ASD rate by total AQ-10 score (`notebooks/01_eda_and_modeling_clean.ipynb`).
2. **Cleaning:** dropped `result` (the sum of A1-A10, so it leaks the label), `age_desc`, `relation` and `used_app_before`; impossible ages set to missing; encoding and imputation live inside scikit-learn `Pipeline`s so cross-validation has no leakage.
3. **Model comparison:** Logistic Regression, Random Forest and XGBoost, each on two input sets (all features vs the ten answers only), plus a one-line "score cut-off" rule as a baseline. 5-fold stratified CV.
4. **Selection:** the best ML model by F1 is shipped; ties go to fewer inputs, so extra features are used only if they genuinely help.
5. **Feature ablation:** answers only vs demographics only vs everything.
6. **Explainability:** exact per-feature contributions for the linear model (SHAP for tree models), shown per person in the demo.

## Results
5-fold stratified cross-validation (`results/model_comparison.csv`):

| Model | Features | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| **Logistic Regression (selected)** | answers only | 1.000 | 1.000 | 1.000 | **1.000** | 1.000 |
| Score cut-off rule (baseline) | answers only | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Logistic Regression | all features | 0.986 | 0.985 | 0.963 | 0.973 | 1.000 |
| XGBoost | answers only | 0.980 | 0.963 | 0.963 | 0.963 | 0.999 |
| XGBoost | all features | 0.967 | 0.943 | 0.937 | 0.939 | 0.996 |
| Random Forest | answers only | 0.957 | 0.919 | 0.926 | 0.921 | 0.995 |
| Random Forest | all features | 0.953 | 0.947 | 0.883 | 0.910 | 0.993 |

Feature ablation for the selected model, Logistic Regression (`results/feature_ablation.csv`):

| Features | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Screening answers only (A1-A10) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| All features | 0.986 | 0.985 | 0.963 | 0.973 | 1.000 |
| Demographics only (no A1-A10) | 0.727 | 0.494 | 0.291 | 0.364 | 0.747 |

Hold-out set (20%, stratified, 141 records): 100% accuracy, including all 38 ASD cases (`results/holdout_report.json`). The cut-off learned from the data is **total AQ-10 score >= 7** (`results/selected_model.json`).

![SHAP summary](images/shap_summary.png)
![Confusion matrix](images/confusion_matrix.png)

## Key findings
1. **The label is a deterministic function of the questionnaire score.** The score cut-off rule (total >= 7) reaches F1 1.000 in cross-validation, and so does Logistic Regression on the ten answers alone. XGBoost (0.939) and Random Forest (0.910) on all features do worse, because they have to approximate a simple sum.
2. **Demographics add noise, not signal.** On their own they reach accuracy 0.727, no better than always predicting "no ASD" (0.732), with a weak ROC-AUC of 0.747. Adding them to the ten answers lowered F1 from 1.000 to 0.973, so they are excluded from the deployed model.
3. **So the ML model is not adding predictive value over the score.** What it adds is the per-answer explanation. The honest conclusion is that this dataset cannot show clinical diagnostic ability, only that the label follows the AQ-10 scoring rule.

## Limitations
- The label is derived from the AQ-10 score, so near-perfect accuracy reflects how the data was built, not clinical ability.
- The percentage shown in the demo is the model's confidence, not a clinical probability. It is under-confident near the cut-off: a total of 7, which is always labelled positive in this data, shows about 74%. Every case is still classified on the correct side of 50%.
- Because every question counts equally in the label, differences between the bars in the explanation chart reflect model fitting on 704 rows, not some questions being more important than others.
- 704 rows, self-reported, uneven country and ethnicity coverage, no clinical validation.
- A real diagnostic model would need clinician-confirmed labels.

## Demo
The chart shows how each answer moves the prediction: red bars push it up, blue bars push it down.

| Total score 5 (about 4%) | Total score 8 (about 96%) |
|---|---|
| ![Low score example](images/demo_low.png) | ![High score example](images/demo_high.png) |

## Run it
```bash
pip install -r requirements.txt
python -m src.train --data data/Autism-Adult-Data.arff   # compares, selects, explains, saves the model
streamlit run app.py                                      # launches the demo
pip install -r requirements-dev.txt && pytest -q          # optional: run the tests
```

## Project structure
```
src/config.py              paths, column groups, feature sets, constants
src/data.py                loading and cleaning
src/pipelines.py           preprocessing and the three candidate models
src/baselines.py           score cut-off baseline
src/train.py               CV comparison, model selection, ablation, explanations, export
src/services/              Predictor (validation + prediction) and Explainer (contributions)
app.py                     Streamlit UI only
tests/                     pytest suite (synthetic data)
notebooks/                 01 = cleaned, narrated notebook; 00 = first version
DEVELOPER_NOTES.md         architecture, design decisions, limitations
```

## Author
Albin Michael - M.Sc. Applied Data Science, SRM IST. [LinkedIn](www.linkedin.com/in/albin-michael-774a8a356) | [GitHub](https://github.com/Albin2304)
