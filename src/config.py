"""Central configuration and reproducible constants for Navapur Delivery Time."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "dataset"
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
SAMPLE_SUB_PATH = DATA_DIR / "sample_submission.csv"

SUBMISSIONS_DIR = ROOT_DIR / "submissions"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"
METRICS_PATH = ROOT_DIR / "reports" / "cv_log.jsonl"

SEED = 42
N_FOLDS = 5
TARGET_COL = "delivery_minutes"
ID_COL = "id"

# Ensure output directories exist
for d in (SUBMISSIONS_DIR, ARTIFACTS_DIR, FIGURES_DIR):
    d.mkdir(parents=True, exist_ok=True)
