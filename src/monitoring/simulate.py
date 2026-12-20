import json
import os
import sys
import joblib
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from src.models.features import FEATURES, add_features
from src.monitoring.drift import RAW

load_dotenv()
mode = sys.argv[1] if len(sys.argv) > 1 else "drifted"
engine = create_engine(os.getenv("DB_URL"))
model = joblib.load("artifacts/model.joblib")
thr = json.load(open("artifacts/meta.json"))["threshold"]

X = pd.read_sql("SELECT * FROM customers", engine).sample(500, random_state=7)[RAW].copy()
if mode == "drifted":                      # economy slowdown + younger applicants
    X["monthly_income"] *= 0.6
    X["revolving_utilization"] = (X["revolving_utilization"] + 0.25).clip(upper=1.5)
    X["age"] = (X["age"] - 8).clip(lower=18)

proba = model.predict_proba(add_features(X)[FEATURES])[:, 1]
records = json.loads(X.to_json(orient="records"))

with engine.begin() as conn:
    conn.execute(text("DELETE FROM predictions WHERE username = 'simulator'"))
    for rec, p in zip(records, proba):
        conn.execute(
            text("""INSERT INTO predictions (username, input, decision, probability)
                    VALUES ('simulator', CAST(:i AS JSONB), :d, :p)"""),
            {"i": json.dumps(rec), "d": "REJECTED" if p >= thr else "APPROVED",
             "p": float(p)})
print(f"Inserted {len(records)} '{mode}' predictions")