import numpy as np

from src.config import DROP_COLS, SCORE_COLS, TARGET
from src.data import clean


def test_leaky_and_useless_columns_are_dropped(raw_df):
    out = clean(raw_df)
    assert not set(DROP_COLS) & set(out.columns)


def test_impossible_age_becomes_missing_not_a_value(raw_df):
    out = clean(raw_df)
    assert np.isnan(out.loc[0, "age"])
    assert out["age"].dropna().between(10, 100).all()


def test_target_is_binary_and_scores_are_ints(raw_df):
    out = clean(raw_df)
    assert set(out[TARGET].unique()) <= {0, 1}
    assert all(out[c].dtype.kind == "i" for c in SCORE_COLS)


def test_text_columns_are_normalised(raw_df):
    out = clean(raw_df)
    for col in ["gender", "ethnicity", "jundice", "austim", "contry_of_res"]:
        assert (out[col] == out[col].str.strip().str.lower()).all()


def test_clean_does_not_modify_input(raw_df):
    before = raw_df.copy()
    clean(raw_df)
    assert raw_df.equals(before)
