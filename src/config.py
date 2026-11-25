"""Project-wide paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
FIGURES = ROOT / "reports" / "figures"

TRAIN_FILE = DATA_RAW / "application_train.csv"
TARGET = "TARGET"
ID_COL = "SK_ID_CURR"
RANDOM_STATE = 42
TEST_SIZE = 0.2
