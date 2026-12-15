# Developer notes

## Architecture
```
src/config.py            single source of truth: paths, column groups, constants
src/data.py              load (.arff/.csv) and clean
src/pipelines.py         preprocessing + the three candidate models (Logistic Regression, Random Forest, XGBoost)
src/baselines.py         one-line baseline: predict ASD if the total AQ-10 score >= a learned cut-off
src/train.py             CV comparison (models x feature sets), selection, ablation, hold-out, explanations, export
src/services/predictor.py  validation + predict_proba (loads the saved pipeline)
src/services/explainer.py  per-feature contributions (SHAP for trees, exact coefficient x value for the linear model)
app.py                   Streamlit UI only: no ML logic
tests/                   pytest, runs on synthetic data (no dataset needed)
```
Data flow: `data.clean` -> `pipelines.build_models` -> `train` saves `models/model_pipeline.joblib` -> `Predictor.load` -> `app.py`.

## Design decisions
- **Model and inputs are chosen by evidence, not habit.** `train.py` cross-validates Logistic Regression, Random Forest and XGBoost on two input sets (all features, or the ten answers only) and ships the best CV F1 (`results/selected_model.json`). Ties go to fewer inputs. On the real dataset the answers-only Logistic Regression reaches F1 1.000, so no demographic data is collected or used.
- **Why demographics are dropped.** Alone they score below the majority-class baseline, and adding them lowered F1. Using ethnicity or country to predict a health-related outcome also needs a justification the data does not provide.
- **The model reads its inputs from the pipeline.** `Predictor.required_features` comes from the fitted pipeline, so the same service and app work whether the saved model uses ten inputs or sixteen.
- **A rule baseline sits in the same table.** "Predict ASD if total score >= cut-off" is reported next to the ML models so the value of model complexity is measurable. It is never selected as the shipped model.
- **Linear explanations are exact.** The linear pipeline centres every feature (after one-hot encoding), so each feature has mean 0 on the training data and its SHAP value is exactly `coefficient x centred value`. Features are centred but not rescaled: an earlier version standardised the one-hot columns, which inflated rare categories (a country with a handful of rows) into large, misleading effects. A test checks that intercept + contributions equals the model's log-odds.
- **One-hot for the linear model, ordinal for trees.** Integer codes for country or ethnicity would imply a false order for a linear model; trees don't care.
- **Drop `result`.** It is the sum of A1-A10, so keeping it gives the model the label's formula.
- **Preprocessing inside the sklearn `Pipeline`.** Imputation and encoding are fit on training folds only, so cross-validation scores are not inflated by leakage. It also means the saved model accepts raw inputs.
- **Ages outside 10-100 become NaN**, then the pipeline imputes the training median. The raw data contains an age of 383.
- **Unknown categories map to -1** (`handle_unknown="use_encoded_value"`), so the app never crashes on a new country or ethnicity.
- **Cross-validation instead of one split.** The positive class is about 27% of 704 rows, so a single 20% test set holds ~38 positives and is noisy.
- **Services separate from UI.** `Predictor` and `Explainer` can be tested and reused (for example behind a FastAPI endpoint) without Streamlit.
- **Retraining overwrites the model file.** Re-run `python -m src.train` whenever the data or pipelines change; the app loads `models/model_pipeline.joblib`.
- **Why no Flask/routes:** the demo is a single page; Streamlit covers it. A `/predict` API would be a natural next step, built on `Predictor`.

## Commands
```bash
pip install -r requirements-dev.txt
python -m src.train --data data/Autism-Adult-Data.arff   # writes results/, images/, models/
pytest -q                                                 # tests (synthetic data)
streamlit run app.py
```

## Known limitations
- The label is derived from the AQ-10 score, so the answers predict it almost directly. High accuracy reflects that, not clinical ability (see the EDA "ASD rate by total score" plot and the ablation table).
- 704 rows, self-reported, uneven country/ethnicity coverage, no clinical validation.
- The saved model must be loaded with the same library versions that trained it. Pin versions in `requirements.txt` after training.

## Possible next steps
- FastAPI service (`/predict`, `/explain`) wrapping `Predictor` and `Explainer`.
- Probability calibration; evaluation on a clinician-labelled dataset.
- CI: run `pytest` on every push with GitHub Actions.
