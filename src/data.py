"""Loading and cleaning the UCI Autism Screening Adult dataset."""
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff

from src.config import AGE_MAX, AGE_MIN, CATEGORICAL, DROP_COLS, SCORE_COLS, TARGET

log = logging.getLogger(__name__)


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read the dataset from .arff (the UCI original) or .csv."""
    path = str(path)
    if path.lower().endswith(".arff"):
        df = pd.DataFrame(arff.loadarff(path)[0])
        for col in df.select_dtypes(include="object").columns:
            df[col] = df[col].str.decode("utf-8")
        return df
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a model-ready copy: leaky columns dropped, ages validated, text normalised.

    Missing/invalid ages are left as NaN on purpose. The model pipeline imputes the
    median using training data only, so no information leaks from the test split.
    """
    out = df.drop(columns=[c for c in DROP_COLS if c in df.columns]).copy()

    out["age"] = pd.to_numeric(out["age"], errors="coerce")
    invalid = (out["age"] < AGE_MIN) | (out["age"] > AGE_MAX)
    if invalid.any():
        log.info("Setting %d impossible age value(s) to missing", int(invalid.sum()))
    out.loc[invalid, "age"] = np.nan

    for col in SCORE_COLS:
        out[col] = out[col].astype(int)
    for col in CATEGORICAL:
        out[col] = out[col].astype(str).str.strip().str.lower()
    out[TARGET] = (out[TARGET].astype(str).str.strip().str.upper() == "YES").astype(int)
    return out


def load_clean(path: str | Path) -> pd.DataFrame:
    """Convenience wrapper: load_raw followed by clean."""
    return clean(load_raw(path))
