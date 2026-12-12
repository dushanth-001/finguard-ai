import os
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv

load_dotenv()
engine = create_engine(os.getenv("DB_URL"))

# EXTRACT: read the CSV
df = pd.read_csv("data/raw/cs-training.csv", index_col=0)

# TRANSFORM: clean it
df.columns = [
    "default", "revolving_utilization", "age",
    "past_due_30_59", "debt_ratio", "monthly_income",
    "open_credit_lines", "past_due_90",
    "real_estate_loans", "past_due_60_89", "dependents",
]
df = df.drop_duplicates()

# 96 / 98 are error codes in this dataset, not real counts
for c in ["past_due_30_59", "past_due_60_89", "past_due_90"]:
    df[c] = df[c].clip(upper=20)

df = df[(df["age"] >= 18) & (df["age"] <= 100)]
df["monthly_income"] = df["monthly_income"].fillna(df["monthly_income"].median())
df["dependents"] = df["dependents"].fillna(0)
df["revolving_utilization"] = df["revolving_utilization"].clip(upper=1.5)
df["debt_ratio"] = df["debt_ratio"].clip(upper=df["debt_ratio"].quantile(0.99))
df.insert(0, "customer_id", range(1, len(df) + 1))

# LOAD: save into PostgreSQL
df.to_sql("customers", engine, if_exists="replace", index=False)
print(f"Loaded {len(df)} rows")
