"""Compare models and feature sets, pick the best, explain it and export it.

Run from the repository root:
    python -m src.train --data data/Autism-Adult-Data.arff
"""
import argparse
import json
import logging

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from src.baselines import ScoreCutoffClassifier
from src.config import (CATEGORICAL, DEFAULT_DATA, FEATURE_SETS, IMAGES_DIR, MODEL_PATH,
                        RESULTS_DIR, SCORE_COLS, SEED, TARGET)
from src.data import load_clean
from src.pipelines import build_models
from src.services.explainer import Explainer

log = logging.getLogger("train")
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]
BASELINE_NAME = "Score cut-off rule (baseline)"


def cross_validated_scores(estimator, X, y, cv) -> dict[str, float]:
    res = cross_validate(estimator, X, y, cv=cv, scoring=METRICS)
    return {m: res[f"test_{m}"].mean() for m in METRICS}


def compare_models(X: pd.DataFrame, y: pd.Series, cv) -> pd.DataFrame:
    """CV scores for every model on every feature set, plus the score cut-off baseline."""
    rows = []
    for fs_name, (cat, num) in FEATURE_SETS.items():
        for name, pipe in build_models(cat, num).items():
            rows.append({"model": name, "features": fs_name,
                         **cross_validated_scores(pipe, X[cat + num], y, cv)})
    rows.append({"model": BASELINE_NAME, "features": "answers only",
                 **cross_validated_scores(ScoreCutoffClassifier(), X[SCORE_COLS], y, cv)})
    return pd.DataFrame(rows).round(3)


def select_best(comparison: pd.DataFrame) -> tuple[str, str]:
    """(model, feature set) with the highest CV F1 among ML models.

    F1 is compared at 3 decimals; ties go to fewer input features, then to the simpler model
    (listed first). So extra inputs are only used when they genuinely help.
    """
    ml = comparison[comparison["model"] != BASELINE_NAME].copy()
    ml["n_features"] = ml["features"].map(lambda f: sum(len(cols) for cols in FEATURE_SETS[f]))
    best = ml.sort_values(["f1", "n_features"], ascending=[False, True], kind="stable").iloc[0]
    return str(best["model"]), str(best["features"])


def feature_ablation(X: pd.DataFrame, y: pd.Series, cv, model_name: str) -> pd.DataFrame:
    """Same model, different inputs: how much do the 10 answers vs demographics carry?"""
    sets = {
        "Screening answers only (A1-A10)": ([], SCORE_COLS),
        "Demographics only (no A1-A10)": (CATEGORICAL, ["age"]),
        "All features": FEATURE_SETS["all features"],
    }
    rows = []
    for label, (cat, num) in sets.items():
        pipe = build_models(cat, num)[model_name]
        rows.append({"features": label, **cross_validated_scores(pipe, X[cat + num], y, cv)})
    return pd.DataFrame(rows).round(3)


def evaluate_and_explain(X: pd.DataFrame, y: pd.Series, model_name: str, feature_set: str) -> None:
    """Hold-out report, confusion matrix and explanation plots for the selected model."""
    cat, num = FEATURE_SETS[feature_set]
    X_tr, X_te, y_tr, y_te = train_test_split(X[cat + num], y, test_size=0.2,
                                              random_state=SEED, stratify=y)
    model = build_models(cat, num)[model_name].fit(X_tr, y_tr)
    pred = model.predict(X_te)
    log.info("Hold-out report (%s, %s):\n%s", model_name, feature_set, classification_report(y_te, pred))
    report = classification_report(y_te, pred, output_dict=True)
    (RESULTS_DIR / "holdout_report.json").write_text(
        json.dumps({"model": model_name, "features": feature_set, **report}, indent=2))

    ConfusionMatrixDisplay.from_predictions(y_te, pred, display_labels=["No ASD", "ASD"])
    plt.title(f"{model_name} ({feature_set}) - hold-out confusion matrix")
    plt.savefig(IMAGES_DIR / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()

    explainer = Explainer(model)
    values, data = explainer.shap_values(X_te), explainer.transform(X_te)
    shap.summary_plot(values.values, data, show=False)
    plt.savefig(IMAGES_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    shap.summary_plot(values.values, data, plot_type="bar", show=False)
    plt.savefig(IMAGES_DIR / "shap_importance.png", dpi=150, bbox_inches="tight")
    plt.close()


def main(data_path: str) -> None:
    for d in (RESULTS_DIR, IMAGES_DIR, MODEL_PATH.parent):
        d.mkdir(parents=True, exist_ok=True)

    df = load_clean(data_path)
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    log.info("Rows: %d | ASD-positive share: %.1f%%", len(df), 100 * y.mean())

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    comparison = compare_models(X, y, cv)
    comparison.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    log.info("Model comparison (5-fold CV):\n%s", comparison.to_string(index=False))

    cutoff = int(ScoreCutoffClassifier().fit(X[SCORE_COLS], y).threshold_)
    log.info("Baseline rule learned from the data: ASD when total AQ-10 score >= %d", cutoff)

    model_name, feature_set = select_best(comparison)
    log.info("Selected: %s on %s", model_name, feature_set)
    (RESULTS_DIR / "selected_model.json").write_text(json.dumps({
        "model": model_name, "features": feature_set, "baseline_cutoff": cutoff,
        "selected_by": "highest 5-fold CV F1 among ML models; ties go to fewer features"}, indent=2))

    ablation = feature_ablation(X, y, cv, model_name)
    ablation.to_csv(RESULTS_DIR / "feature_ablation.csv", index=False)
    log.info("Feature ablation (%s):\n%s", model_name, ablation.to_string(index=False))

    evaluate_and_explain(X, y, model_name, feature_set)

    cat, num = FEATURE_SETS[feature_set]
    joblib.dump(build_models(cat, num)[model_name].fit(X[cat + num], y), MODEL_PATH)
    log.info("Saved %s", MODEL_PATH)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    main(ap.parse_args().data)
