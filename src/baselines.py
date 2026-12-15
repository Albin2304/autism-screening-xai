"""A deliberately simple baseline: predict ASD when the total AQ-10 score reaches a cut-off."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin


class ScoreCutoffClassifier(ClassifierMixin, BaseEstimator):
    """Sum the screening answers; predict positive when the sum >= a threshold learned from training data.

    If this one-line rule matches the machine-learning models, the label is essentially
    a function of the questionnaire score, which is why it is worth reporting.
    """

    def fit(self, X: pd.DataFrame, y):
        totals = np.asarray(X).sum(axis=1)
        y = np.asarray(y)
        self.n_features_ = np.asarray(X).shape[1]
        candidates = range(self.n_features_ + 2)
        self.threshold_ = max(candidates, key=lambda t: ((totals >= t) == y).mean())
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X) -> np.ndarray:
        return (np.asarray(X).sum(axis=1) >= self.threshold_).astype(int)

    def predict_proba(self, X) -> np.ndarray:
        p = np.asarray(X).sum(axis=1) / self.n_features_   # monotone in the score, used for ROC-AUC
        return np.column_stack([1 - p, p])
