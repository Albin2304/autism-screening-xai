"""Explanation service: which features pushed a prediction up or down.

* Tree models (XGBoost, Random Forest): SHAP TreeExplainer.
* Logistic Regression: every transformed feature is centred to mean 0 on the training data,
  so the exact linear SHAP value of a feature is simply coefficient * centred value.
  Contributions plus the intercept add up to the model's log-odds.
"""
import pandas as pd
import shap
from sklearn.pipeline import Pipeline


class Explainer:
    def __init__(self, pipeline: Pipeline):
        self._features = pipeline[:-1]          # everything before the classifier
        self._clf = pipeline[-1]
        self._linear = hasattr(self._clf, "coef_")
        self._tree = None if self._linear else shap.TreeExplainer(self._clf)

    def transform(self, rows: pd.DataFrame) -> pd.DataFrame:
        """The model-ready feature matrix, with readable column names."""
        return pd.DataFrame(self._features.transform(rows),
                            columns=self._features.get_feature_names_out(), index=rows.index)

    def shap_values(self, rows: pd.DataFrame) -> pd.DataFrame:
        """One row of per-feature contributions (log-odds) for each input row."""
        x = self.transform(rows)
        if self._linear:
            return x * self._clf.coef_[0]
        return pd.DataFrame(self._tree.shap_values(x), columns=x.columns, index=x.index)

    def contributions(self, row: pd.DataFrame, top_n: int = 8) -> pd.Series:
        """Contributions for a one-row frame, keeping the `top_n` largest by size.
        Positive values raise the ASD probability, negative values lower it."""
        values = self.shap_values(row).iloc[0]
        return values.reindex(values.abs().sort_values().tail(top_n).index)
