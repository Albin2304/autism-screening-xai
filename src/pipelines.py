"""scikit-learn pipelines. Encoding, imputation and scaling live inside the pipeline so that
cross-validation never leaks information from validation folds."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier

from src.config import SEED


def make_preprocessor(cat: list[str], num: list[str], onehot: bool = False) -> ColumnTransformer:
    """Median-impute numerics and encode categoricals (unseen values never crash).

    onehot=True is used for the linear model, where arbitrary integer codes would imply a false order.
    """
    if onehot:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    else:
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    return ColumnTransformer(
        [("cat", encoder, cat), ("num", Pipeline([("imp", SimpleImputer(strategy="median"))]), num)],
        verbose_feature_names_out=False,
    )


def build_models(cat: list[str], num: list[str]) -> dict[str, Pipeline]:
    """The three candidate models, each wrapped with its own preprocessing.

    The last step is always called 'clf'; everything before it is the feature transform.
    The linear model centres every feature (mean 0, no rescaling). Rescaling one-hot columns would
    inflate rare categories such as a country with a handful of rows.
    """
    return {
        "Logistic Regression": Pipeline([
            ("prep", make_preprocessor(cat, num, onehot=True)),
            ("centre", StandardScaler(with_std=False)),
            ("clf", LogisticRegression(max_iter=1000)),
        ]),
        "Random Forest": Pipeline([
            ("prep", make_preprocessor(cat, num)),
            ("clf", RandomForestClassifier(n_estimators=300, random_state=SEED)),
        ]),
        "XGBoost": Pipeline([
            ("prep", make_preprocessor(cat, num)),
            ("clf", XGBClassifier(random_state=SEED, eval_metric="logloss")),
        ]),
    }
