import json
from pathlib import Path

import joblib
import pandas as pd

from src.evaluate import evaluate
from src.features import ALL_FEATURES

TEST_PATH = Path("data/processed/test.csv")
MODEL_PATH = Path("models/model.pkl")
METRICS_PATH = Path("reports/metrics.json")


def evaluate_model():
    model = joblib.load(MODEL_PATH)
    df = pd.read_csv(TEST_PATH)

    scores = model.predict_proba(df[ALL_FEATURES])[:, 1]
    metrics = evaluate(df["misstate"], scores)

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    evaluate_model()