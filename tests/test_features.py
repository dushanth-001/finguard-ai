import pandas as pd
from src.models.features import FEATURES, add_features


def test_engineered_values(risky):
    df = add_features(pd.DataFrame([risky]))
    assert df.loc[0, "total_past_due"] == 6          # 3 + 1 + 2
    assert df.loc[0, "income_per_person"] == 2500 / 4
    assert df.loc[0, "has_past_due"] == 1


def test_all_features_present(safe):
    df = add_features(pd.DataFrame([safe]))
    assert all(f in df.columns for f in FEATURES)
    assert df.loc[0, "has_past_due"] == 0


def test_input_not_mutated(risky):
    df = pd.DataFrame([risky])
    add_features(df)
    assert "total_past_due" not in df.columns