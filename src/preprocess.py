from pathlib import Path

import numpy as np
import pandas as pd

RAW_DATA_PATH = Path("data/raw/data_FraudDetection_JAR2020.csv")
CLEAN_DATA_PATH = Path("data/processed/clean.csv")

# raw items that can't be negative in real accounts; negatives here are data errors
NON_NEGATIVE_COLUMNS = [
    "act", "che", "cogs", "dlc", "dltis", "dp", "invt", "ivao",
    "ivst", "pstk", "rect", "sale", "sstk", "txp", "xint",
]


def load_raw_data(path=RAW_DATA_PATH):
    return pd.read_csv(path)


def mark_impossible_values(df):
    df = df.copy()
    # a listed company can't have zero assets, so these zeros are missing values
    df.loc[df["at"] == 0, "at"] = np.nan
    for column in NON_NEGATIVE_COLUMNS:
        df.loc[df[column] < 0, column] = np.nan
    return df


def preprocess():
    df = load_raw_data()
    blanks_before = df.isna().sum().sum()

    df = mark_impossible_values(df)
    blanks_after = df.isna().sum().sum()

    CLEAN_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_DATA_PATH, index=False)

    print(f"Marked {blanks_after - blanks_before:,} impossible values as missing")
    print(f"Saved {len(df):,} rows to {CLEAN_DATA_PATH}")
    return df


if __name__ == "__main__":
    preprocess()