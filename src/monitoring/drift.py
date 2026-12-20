import os
import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine
from src.models.features import FEATURES, add_features

load_dotenv()
RAW = ["revolving_utilization", "age", "past_due_30_59", "debt_ratio",
       "monthly_income", "open_credit_lines", "past_due_90",
       "real_estate_loans", "past_due_60_89", "dependents"]
MIN_ROWS = 30


def psi(ref, cur, bins=10) -> float:
    ref, cur = pd.Series(ref), pd.Series(cur)
    if ref.nunique() <= 12:                      # count-type features
        cats = np.sort(ref.unique())
        r = [(ref == v).mean() for v in cats] + [0.0]
        c = [(cur == v).mean() for v in cats] + [(~cur.isin(cats)).mean()]
        r, c = np.array(r), np.array(c)
    else:                                        # continuous: decile bins
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        r = np.histogram(ref, edges)[0] / len(ref)
        c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def status(v: float) -> str:
    return "STABLE" if v < 0.1 else "MODERATE" if v < 0.25 else "DRIFT"


def run():
    engine = create_engine(os.getenv("DB_URL"))
    ref = pd.read_sql("SELECT * FROM customers", engine).sample(20000, random_state=42)
    cur_raw = pd.read_sql("SELECT input FROM predictions", engine)
    if len(cur_raw) < MIN_ROWS:
        print(f"Only {len(cur_raw)} predictions. Need at least {MIN_ROWS}.")
        return None
    cur = pd.DataFrame(cur_raw["input"].tolist())

    model = joblib.load("artifacts/model.joblib")
    ref_score = model.predict_proba(add_features(ref[RAW])[FEATURES])[:, 1]
    cur_score = model.predict_proba(add_features(cur[RAW])[FEATURES])[:, 1]

    rows = [{"feature": f, "psi": round(psi(ref[f], cur[f]), 4)} for f in RAW]
    rows.append({"feature": "MODEL SCORE", "psi": round(psi(ref_score, cur_score), 4)})
    rep = pd.DataFrame(rows)
    rep["status"] = rep["psi"].map(status)
    rep = rep.sort_values("psi", ascending=False)
    rep.to_csv("reports/drift_report.csv", index=False)

    print(f"Compared {len(cur)} live predictions vs training data\n")
    print(rep.to_string(index=False))
    print(f"\nAvg risk score: training {ref_score.mean():.3f} | live {cur_score.mean():.3f}")
    return rep


if __name__ == "__main__":
    rep = run()
    if rep is not None and (rep["status"] == "DRIFT").any():
        print("\n🚨 ALERT: significant drift. Consider retraining.")
        raise SystemExit(1)   # non-zero exit = alert in a scheduled job