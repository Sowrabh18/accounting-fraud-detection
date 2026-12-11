import numpy as np
import pandas as pd

from src.preprocess import NON_NEGATIVE_COLUMNS, mark_impossible_values


def make_company():
    row = {}
    for column in NON_NEGATIVE_COLUMNS:
        row[column] = 1.0
    row["at"] = 100.0
    row["ni"] = 5.0
    return pd.DataFrame([row])


def test_zero_assets_become_missing():
    df = make_company()
    df.loc[0, "at"] = 0.0

    cleaned = mark_impossible_values(df)

    assert np.isnan(cleaned.loc[0, "at"])


def test_negative_sales_become_missing():
    df = make_company()
    df.loc[0, "sale"] = -5.0

    cleaned = mark_impossible_values(df)

    assert np.isnan(cleaned.loc[0, "sale"])


def test_losses_are_kept():
    df = make_company()
    df.loc[0, "ni"] = -20.0

    cleaned = mark_impossible_values(df)

    assert cleaned.loc[0, "ni"] == -20.0