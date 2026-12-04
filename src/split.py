from pathlib import Path

import pandas as pd
import yaml

CLEAN_DATA_PATH = Path("data/processed/clean.csv")
TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")
PARAMS_PATH = Path("params.yaml")


def load_params(path=PARAMS_PATH):
    with open(path) as f:
        return yaml.safe_load(f)["split"]


def split_by_year(df, train_end_year, test_start_year, test_end_year):
    train = df[df["fyear"] <= train_end_year]
    test = df[(df["fyear"] >= test_start_year) & (df["fyear"] <= test_end_year)]
    return train, test


def remove_crossing_cases(train, test):
    # a fraud case with years on both sides would let the model recognise it in testing
    train_cases = set(train.loc[train["misstate"] == 1, "p_aaer"])
    test_cases = set(test.loc[test["misstate"] == 1, "p_aaer"])
    crossing_cases = train_cases & test_cases
    train_clean = train[~train["p_aaer"].isin(crossing_cases)]
    return train_clean, crossing_cases


def split():
    params = load_params()
    df = pd.read_csv(CLEAN_DATA_PATH)

    train, test = split_by_year(
        df,
        params["train_end_year"],
        params["test_start_year"],
        params["test_end_year"],
    )
    train_clean, crossing_cases = remove_crossing_cases(train, test)

    train_clean.to_csv(TRAIN_PATH, index=False)
    test.to_csv(TEST_PATH, index=False)

    removed = len(train) - len(train_clean)
    print(f"Removed {removed} training rows from {len(crossing_cases)} crossing fraud cases")
    print(f"Train: {len(train_clean):,} rows, {train_clean['misstate'].sum()} frauds")
    print(f"Test:  {len(test):,} rows, {test['misstate'].sum()} frauds")


if __name__ == "__main__":
    split()