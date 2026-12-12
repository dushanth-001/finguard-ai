import pandas as pd

FEATURES = [
    "revolving_utilization", "age", "past_due_30_59", "debt_ratio",
    "monthly_income", "open_credit_lines", "past_due_90",
    "real_estate_loans", "past_due_60_89", "dependents",
    "total_past_due", "income_per_person", "has_past_due",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["total_past_due"] = (
        df["past_due_30_59"] + df["past_due_60_89"] + df["past_due_90"]
    )
    df["income_per_person"] = df["monthly_income"] / (df["dependents"] + 1)
    df["has_past_due"] = (df["total_past_due"] > 0).astype(int)
    return df
