"""Central configuration: paths, column groups and constants used across the project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "data" / "Autism-Adult-Data.arff"
MODEL_PATH = ROOT / "models" / "model_pipeline.joblib"
RESULTS_DIR = ROOT / "results"
IMAGES_DIR = ROOT / "images"

SEED = 42

SCORE_COLS = [f"A{i}_Score" for i in range(1, 11)]
CATEGORICAL = ["gender", "ethnicity", "jundice", "austim", "contry_of_res"]  # 'jundice'/'contry' are the dataset's spellings
NUMERIC = SCORE_COLS + ["age"]
FEATURES = CATEGORICAL + NUMERIC

# Candidate input sets. Order matters: ties in CV score go to the earlier model, and the
# selection prefers fewer features, so "answers only" wins whenever it is as good.
FEATURE_SETS = {
    "all features": (CATEGORICAL, NUMERIC),
    "answers only": ([], SCORE_COLS),
}
TARGET = "Class/ASD"

# 'result' is the sum of A1..A10, which leaks the label. The others carry no signal.
DROP_COLS = ["result", "age_desc", "relation", "used_app_before"]

# Ages outside this range are treated as data-entry errors (the raw data contains an age of 383).
AGE_MIN, AGE_MAX = 10, 100
