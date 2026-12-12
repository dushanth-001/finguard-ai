import json
import joblib
import numpy as np
import matplotlib.pyplot as plt
import mlflow
from sklearn.metrics import (
    roc_auc_score, average_precision_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay,
)
from xgboost import XGBClassifier
from src.models.data import load_split
from src.models.features import FEATURES

# Business assumption: missing a defaulter costs 10x a wrongly rejected customer
COST_FN, COST_FP = 10, 1

X_train, X_val, X_test, y_train, y_val, y_test = load_split()
spw = (y_train == 0).sum() / (y_train == 1).sum()

with open("artifacts/best_params.json") as f:
    params = json.load(f)

model = XGBClassifier(
    **params, scale_pos_weight=spw, tree_method="hist",
    eval_metric="auc", early_stopping_rounds=30, random_state=42,
)
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)


def cost(y_true, pred):
    fn = ((pred == 0) & (y_true == 1)).sum()
    fp = ((pred == 1) & (y_true == 0)).sum()
    return fn * COST_FN + fp * COST_FP


# Threshold chosen on VALIDATION set by minimum business cost
val_proba = model.predict_proba(X_val)[:, 1]
grid = np.linspace(0.05, 0.95, 91)
costs = [cost(y_val.values, (val_proba >= t).astype(int)) for t in grid]
threshold = float(grid[int(np.argmin(costs))])

# Final evaluation on untouched TEST set
proba = model.predict_proba(X_test)[:, 1]
pred = (proba >= threshold).astype(int)
roc = roc_auc_score(y_test, proba)
pr = average_precision_score(y_test, proba)

cost_model = cost(y_test.values, pred)
cost_all = cost(y_test.values, np.zeros(len(y_test), dtype=int))  # approve everyone
saving = 1 - cost_model / cost_all

print(f"Threshold (cost-based): {threshold:.2f}")
print(f"ROC-AUC: {roc:.4f} | PR-AUC: {pr:.4f}")
print(classification_report(y_test, pred))
print(f"Cost if we approve everyone: {cost_all}")
print(f"Cost with FinGuard model:    {cost_model}")
print(f"Cost reduction: {saving:.1%}")

ConfusionMatrixDisplay(confusion_matrix(y_test, pred),
                       display_labels=["Repaid", "Default"]).plot(cmap="Blues")
plt.title("Confusion matrix (test set)")
plt.savefig("reports/confusion_matrix.png", dpi=120, bbox_inches="tight")
plt.close()

# Save model + settings
joblib.dump(model, "artifacts/model.joblib")
with open("artifacts/meta.json", "w") as f:
    json.dump({"threshold": threshold, "roc_auc": roc, "pr_auc": pr,
               "cost_reduction": float(saving), "features": FEATURES}, f, indent=2)
print("Saved model + meta to artifacts/")

# Experiment tracking (MLflow)
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("finguard-risk")
with mlflow.start_run(run_name="xgb-tuned"):
    mlflow.log_params(params)
    mlflow.log_param("threshold", threshold)
    mlflow.log_param("cost_fn", COST_FN)
    mlflow.log_metrics({"roc_auc": roc, "pr_auc": pr,
                        "cost_reduction": float(saving)})
    mlflow.log_artifact("reports/confusion_matrix.png")
    mlflow.log_artifact("artifacts/meta.json")
print("Logged to MLflow")
