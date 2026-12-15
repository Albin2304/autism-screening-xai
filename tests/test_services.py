import pytest

from src.config import CATEGORICAL, NUMERIC, SCORE_COLS, TARGET
from src.pipelines import build_models
from src.services.explainer import Explainer
from src.services.predictor import Predictor


def test_probability_is_between_0_and_1(trained_pipeline, valid_record):
    assert 0.0 <= Predictor(trained_pipeline).predict_proba(valid_record) <= 1.0


def test_more_positive_answers_raise_the_probability(trained_pipeline, valid_record):
    predictor = Predictor(trained_pipeline)
    low = predictor.predict_proba(valid_record)
    high = predictor.predict_proba({**valid_record, **{c: 1 for c in SCORE_COLS}})
    assert high > low


def test_missing_field_is_rejected(trained_pipeline, valid_record):
    del valid_record["age"]
    with pytest.raises(ValueError, match="Missing"):
        Predictor(trained_pipeline).predict_proba(valid_record)


@pytest.mark.parametrize("bad", [2, -1, "yes"])
def test_score_must_be_zero_or_one(trained_pipeline, valid_record, bad):
    valid_record["A1_Score"] = bad
    with pytest.raises(ValueError):
        Predictor(trained_pipeline).predict_proba(valid_record)


def test_age_out_of_range_is_rejected(trained_pipeline, valid_record):
    valid_record["age"] = 383
    with pytest.raises(ValueError, match="age"):
        Predictor(trained_pipeline).predict_proba(valid_record)


def test_unseen_category_does_not_crash(trained_pipeline, valid_record):
    valid_record["contry_of_res"] = "atlantis"
    assert 0.0 <= Predictor(trained_pipeline).predict_proba(valid_record) <= 1.0


def test_missing_model_file_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m src.train"):
        Predictor.load(tmp_path / "nope.joblib")


def test_explainer_returns_top_n_signed_contributions(trained_pipeline, valid_record):
    predictor = Predictor(trained_pipeline)
    top = Explainer(trained_pipeline).contributions(predictor.to_frame(valid_record), top_n=5)
    assert len(top) == 5
    assert top.abs().is_monotonic_increasing


def test_linear_contributions_add_up_to_the_models_log_odds(clean_df, valid_record):
    """Logistic Regression: intercept + sum of contributions == decision_function (exact)."""
    pipe = build_models(CATEGORICAL, NUMERIC)["Logistic Regression"].fit(
        clean_df.drop(columns=[TARGET]), clean_df[TARGET])
    row = Predictor(pipe).to_frame(valid_record)
    total = Explainer(pipe).shap_values(row).iloc[0].sum() + pipe[-1].intercept_[0]
    assert total == pytest.approx(pipe.decision_function(row)[0], abs=1e-6)


# ---- a model that uses only the ten answers --------------------------------------------------
def test_answers_only_model_needs_only_the_answers(answers_only_pipeline, valid_record):
    predictor = Predictor(answers_only_pipeline)
    assert predictor.required_features == SCORE_COLS
    assert predictor.categories == {}
    only_answers = {c: valid_record[c] for c in SCORE_COLS}
    assert 0.0 <= predictor.predict_proba(only_answers) <= 1.0


def test_answers_only_model_ignores_demographics(answers_only_pipeline, valid_record):
    """The whole point of dropping them: changing who the person is cannot change the result."""
    predictor = Predictor(answers_only_pipeline)
    a = predictor.predict_proba(valid_record)
    b = predictor.predict_proba({**valid_record, "age": 60, "gender": "f", "contry_of_res": "uk"})
    assert a == b


def test_answers_only_model_still_validates_scores(answers_only_pipeline, valid_record):
    valid_record["A3_Score"] = 5
    with pytest.raises(ValueError):
        Predictor(answers_only_pipeline).predict_proba(valid_record)


def test_answers_only_explanations_list_only_answers(answers_only_pipeline, valid_record):
    predictor = Predictor(answers_only_pipeline)
    top = Explainer(answers_only_pipeline).contributions(predictor.to_frame(valid_record))
    assert set(top.index) <= set(SCORE_COLS)
