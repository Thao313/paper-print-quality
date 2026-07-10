from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
FIGURES_DIR = BASE_DIR / "results" / "figures"
REPORTS_DIR = BASE_DIR / "results" / "reports"

for d in [DATA_RAW_DIR, DATA_PROCESSED_DIR, MODELS_DIR, FIGURES_DIR, REPORTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

INPUT_FEATURES = [
    "Lpaper", "apaper", "bpaper",
    "W",
    "YI",
    "Gloss",
    "Thickness",
    "Brightness",
]

TARGET_OPTIONS = {
    "GamutVolume": "Gamut Volume",
}

TARGET = "Gamut Volume"

TEST_SIZE = 0.2
RANDOM_STATE = 42

RF_PARAMS = {
    "n_estimators": 100,
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "random_state": RANDOM_STATE,
}

GRID_SEARCH_PARAMS = {
    "n_estimators": [50, 100, 200],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
}

CV_FOLDS = 5
EXCEL_FILE = "paper_data.xlsx"
SHEET_NAME = 0
OUTLIER_IQR_MULTIPLIER = 1.5
