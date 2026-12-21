from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
RAW_SOLAR = DATASET_DIR / "raw" / "POSOCO_reported_solar_MU_daily.csv"
RAW_CAPACITY = DATASET_DIR / "raw" / "tabulated-installed-by-date.csv"
PROCESSED_SOLAR = DATASET_DIR / "processed" / "solar_daily_clean.csv"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"
