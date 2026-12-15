import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.baselines import ScoreCutoffClassifier
from src.config import SCORE_COLS, TARGET
from src.train import BASELINE_NAME, compare_models, select_best


def test_cutoff_baseline_learns_the_threshold(clean_df):
    clf = ScoreCutoffClassifier().fit(clean_df[SCORE_COLS], clean_df[TARGET])
    assert clf.threshold_ == 7                     # synthetic label is "total > 6"
    assert (clf.predict(clean_df[SCORE_COLS]) == clean_df[TARGET]).all()


def test_cutoff_baseline_probabilities_are_valid(clean_df):
    clf = ScoreCutoffClassifier().fit(clean_df[SCORE_COLS], clean_df[TARGET])
    proba = clf.predict_proba(clean_df[SCORE_COLS])
    assert proba.shape == (len(clean_df), 2)
    assert np.allclose(proba.sum(axis=1), 1) and proba.min() >= 0


def test_comparison_covers_every_model_and_feature_set(clean_df):
    X, y = clean_df.drop(columns=[TARGET]), clean_df[TARGET]
    table = compare_models(X, y, StratifiedKFold(3, shuffle=True, random_state=0))
    assert not table.isna().any().any(), "a metric failed to compute"
    assert len(table) == 3 * 2 + 1                  # 3 models x 2 feature sets + baseline
    assert BASELINE_NAME in set(table["model"])


def _table(rows):
    return pd.DataFrame(rows, columns=["model", "features", "f1"])


def test_selection_never_picks_the_baseline():
    t = _table([("Logistic Regression", "all features", 0.9), (BASELINE_NAME, "answers only", 1.0)])
    assert select_best(t) == ("Logistic Regression", "all features")


def test_selection_prefers_fewer_features_on_a_tie():
    t = _table([("Logistic Regression", "all features", 1.0),
                ("Logistic Regression", "answers only", 1.0)])
    assert select_best(t) == ("Logistic Regression", "answers only")


def test_selection_uses_extra_features_only_if_they_help():
    t = _table([("XGBoost", "all features", 0.97), ("XGBoost", "answers only", 0.95)])
    assert select_best(t) == ("XGBoost", "all features")
