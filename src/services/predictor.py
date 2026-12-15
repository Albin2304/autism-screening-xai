"""Prediction service: validates a person's inputs and returns P(ASD traits)."""
import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import AGE_MAX, AGE_MIN, CATEGORICAL, MODEL_PATH, SCORE_COLS

log = logging.getLogger(__name__)


class Predictor:
    """Thin wrapper around the trained scikit-learn pipeline.

    The pipeline remembers which input columns it was trained on (`required_features`),
    so the same service works for a model that uses only the ten answers or for one that
    also uses demographics.
    """

    def __init__(self, pipeline: Pipeline):
        self.pipeline = pipeline

    @classmethod
    def load(cls, path: str | Path = MODEL_PATH) -> "Predictor":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"Model not found at {path}. Train it first: python -m src.train --data <dataset>")
        return cls(joblib.load(path))

    @property
    def required_features(self) -> list[str]:
        """Input columns the model needs, in training order."""
        return list(self.pipeline.named_steps["prep"].feature_names_in_)

    @property
    def categories(self) -> dict[str, list[str]]:
        """Allowed values per categorical input (empty if the model uses none)."""
        enc = self.pipeline.named_steps["prep"].named_transformers_.get("cat")
        if enc is None or not hasattr(enc, "categories_"):
            return {}
        return {c: [str(v) for v in cats] for c, cats in zip(enc.feature_names_in_, enc.categories_)}

    def to_frame(self, record: dict) -> pd.DataFrame:
        """Validate one person's inputs and turn them into a one-row DataFrame.

        Only the fields the model actually uses are required; extra keys are ignored.
        """
        needed = self.required_features
        missing = [f for f in needed if f not in record]
        if missing:
            raise ValueError(f"Missing fields: {missing}")
        for col in (c for c in SCORE_COLS if c in needed):
            if record[col] not in (0, 1):
                raise ValueError(f"{col} must be 0 or 1, got {record[col]!r}")
        if "age" in needed:
            age = record["age"]
            if not isinstance(age, (int, float)) or not AGE_MIN <= age <= AGE_MAX:
                raise ValueError(f"age must be a number between {AGE_MIN} and {AGE_MAX}")
        row = {f: record[f] for f in needed}
        for col in (c for c in CATEGORICAL if c in needed):
            row[col] = str(row[col]).strip().lower()
        return pd.DataFrame([row])

    def predict_proba(self, record: dict) -> float:
        """Probability (0-1) that the person shows ASD traits, per the model."""
        return float(self.pipeline.predict_proba(self.to_frame(record))[0, 1])
