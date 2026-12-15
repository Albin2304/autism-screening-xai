"""Shared fixtures: a small synthetic dataset shaped like the UCI file (no real data needed)."""
import numpy as np
import pandas as pd
import pytest

from src.config import CATEGORICAL, NUMERIC, SCORE_COLS, TARGET
from src.data import clean
from src.pipelines import build_models


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame({c: rng.integers(0, 2, n) for c in SCORE_COLS})
    df["age"] = rng.integers(18, 60, n).astype(float)
    df.loc[0, "age"] = 383                      # impossible age, as in the real data
    df["gender"] = rng.choice(["m", "f"], n)
    df["ethnicity"] = rng.choice(["White-European", "Asian", "?", "Others"], n)
    df["jundice"] = rng.choice(["yes", "no"], n)
    df["austim"] = rng.choice(["yes", "no"], n)
    df["contry_of_res"] = rng.choice(["India", "United States", "UK"], n)
    df["used_app_before"] = "no"
    df["result"] = df[SCORE_COLS].sum(axis=1)
    df["age_desc"] = "18 and more"
    df["relation"] = "Self"
    df[TARGET] = np.where(df["result"] > 6, "YES", "NO")
    return df


@pytest.fixture(scope="session")
def clean_df(raw_df) -> pd.DataFrame:
    return clean(raw_df)


@pytest.fixture(scope="session", params=["Logistic Regression", "XGBoost"])
def trained_pipeline(request, clean_df):
    """Each service test runs against both the linear and the tree model."""
    return build_models(CATEGORICAL, NUMERIC)[request.param].fit(
        clean_df.drop(columns=[TARGET]), clean_df[TARGET])


@pytest.fixture(scope="session")
def answers_only_pipeline(clean_df):
    return build_models([], SCORE_COLS)["Logistic Regression"].fit(
        clean_df[SCORE_COLS], clean_df[TARGET])


@pytest.fixture
def valid_record() -> dict:
    return {**{c: 0 for c in SCORE_COLS}, "age": 30, "gender": "m", "ethnicity": "asian",
            "jundice": "no", "austim": "no", "contry_of_res": "india"}
