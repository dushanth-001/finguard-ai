import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.models.data import load_split
from src.models.explain import predict_and_explain

model = joblib.load("artifacts/model.joblib")
with open("artifacts/meta.json") as f:
    THRESHOLD = json.load(f)["threshold"]

_, _, X_test, _, _, y_test = load_split()
df = X_test.copy()
df["actual"] = y_test.values
df["proba"] = model.predict_proba(X_test)[:, 1]
df["pred"] = (df["proba"] >= THRESHOLD).astype(int)
df["outcome"] = np.select(
    [(df.actual == 1) & (df.pred == 1), (df.actual == 1) & (df.pred == 0),
     (df.actual == 0) & (df.pred == 1)],
    ["TP", "FN", "FP"], default="TN")

print("Outcome counts:\n", df["outcome"].value_counts())

# 1. Who are the False Negatives (missed defaulters)?
cols = ["age", "monthly_income", "revolving_utilization", "debt_ratio",
        "total_past_due", "has_past_due"]
profile = df.groupby("outcome")[cols].mean().T.round(2)
print("\nAverage profile by outcome:\n", profile)
print("\nMissed defaulters with NO late payment history: {:.1%}".format(
    (df[df.outcome == "FN"]["has_past_due"] == 0).mean()))


# 2. Segment-wise performance (fairness check)
def segment_table(col):
    rows = []
    for name, g in df.groupby(col, observed=True):
        tp = (g.outcome == "TP").sum()
        fn = (g.outcome == "FN").sum()
        fp = (g.outcome == "FP").sum()
        rows.append({
            "segment": str(name), "customers": len(g),
            "default_rate": round(g.actual.mean(), 3),
            "recall": round(tp / (tp + fn), 3) if tp + fn else np.nan,
            "precision": round(tp / (tp + fp), 3) if tp + fp else np.nan,
        })
    return pd.DataFrame(rows)


df["age_band"] = pd.cut(df["age"], [17, 25, 35, 45, 55, 65, 100])
df["income_band"] = pd.qcut(df["monthly_income"], 4,
                            labels=["Low", "Mid-low", "Mid-high", "High"])
df["late_history"] = df["has_past_due"].map({0: "No late", 1: "Has late"})

tables = {c: segment_table(c) for c in ["age_band", "income_band", "late_history"]}
for name, t in tables.items():
    print(f"\n--- {name} ---\n", t.to_string(index=False))

pd.concat(tables, names=["by"]).to_csv("reports/error_analysis.csv")

# 3. Chart
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, (name, t) in zip(axes, tables.items()):
    ax.bar(t["segment"], t["recall"], color="#58a")
    ax.set_title(f"Recall by {name}")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=45)
plt.tight_layout()
plt.savefig("reports/error_analysis.png", dpi=120)
plt.close()

# 4. Explain one missed defaulter with SHAP
fn = df[df.outcome == "FN"].sort_values("proba").head(1)
if len(fn):
    customer = X_test.loc[fn.index[0]].to_dict()
    res = predict_and_explain(customer, top_n=3)
    print("\nA defaulter the model missed (lowest risk score):")
    print("Probability:", res["default_probability"], "| Decision:", res["decision"])
    for r in res["top_reasons"]:
        print(f"  - {r['label']} = {r['value']} ({r['effect']})")