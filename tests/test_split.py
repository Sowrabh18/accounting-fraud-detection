import pandas as pd

from src.split import remove_crossing_cases, split_by_year


def make_data():
    return pd.DataFrame({
        "gvkey":    [1,    1,    1,    1,    2,    2],
        "fyear":    [2000, 2001, 2003, 2004, 1996, 2005],
        "misstate": [1,    1,    1,    1,    1,    0],
        "p_aaer":   [10,   10,   10,   10,   20,   None],
    })


def test_split_by_year_uses_the_right_years():
    train, test = split_by_year(make_data(), 2001, 2003, 2008)

    assert train["fyear"].max() <= 2001
    assert test["fyear"].min() >= 2003


def test_crossing_case_is_removed_from_training_only():
    train, test = split_by_year(make_data(), 2001, 2003, 2008)
    train_clean, crossing_cases = remove_crossing_cases(train, test)

    assert 10 in crossing_cases
    assert 10 not in train_clean["p_aaer"].tolist()
    assert 20 in train_clean["p_aaer"].tolist()
    assert len(test) == 3