from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.features import ALL_FEATURES

TRAIN_PATH = Path("data/processed/train.csv")
MODEL_PATH = Path("models/model.pkl")
PARAMS_PATH = Path("params.yaml")


def load_params(path=PARAMS_PATH):
    with open(path) as f:
        return yaml.safe_load(f)["train"]


def build_model(params):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=params["n_estimators"],
            min_samples_leaf=params["min_samples_leaf"],
            max_features=params["max_features"],
            max_depth=params["max_depth"],
            n_jobs=-1,
            random_state=params["random_state"],
        )),
    ])


def train():
    params = load_params()
    df = pd.read_csv(TRAIN_PATH)

    model = build_model(params)
    model.fit(df[ALL_FEATURES], df["misstate"])

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Trained on {len(df):,} rows, saved model to {MODEL_PATH}")


if __name__ == "__main__":
    train()