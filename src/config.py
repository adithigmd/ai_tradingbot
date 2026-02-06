from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
RESULTS_MODELS = PROJECT_ROOT / "data" / "results" / "models"
RESULTS_BACKTESTS = PROJECT_ROOT / "data" / "results" / "backtests"

for p in [DATA_RAW, DATA_PROCESSED, RESULTS_MODELS, RESULTS_BACKTESTS]:
    p.mkdir(parents=True, exist_ok=True)
