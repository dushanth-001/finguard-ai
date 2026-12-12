import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_validate
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from src.models.data import load_split

X_train, X_val, X_test, y_train, y_val, y_test = load_split()
spw = (y_train == 0).sum() / (y_train == 1).sum()

models = {
    "Dummy (baseline 0)": DummyClassifier(strategy="prior"),
    "Logistic Regression (baseline)": make_pipeline(
        FunctionTransformer(np.log1p),
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=8, min_samples_leaf=20,
        class_weight="balanced", n_jobs=-1, random_state=42),
    "XGBoost": XGBClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=4,
        scale_pos_weight=spw, tree_method="hist", random_state=42),
    "LightGBM": LGBMClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=4,
        scale_pos_weight=spw, random_state=42, verbose=-1),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows = []
for name, model in models.items():
    print(f"Running {name} ...")
    s = cross_validate(model, X_train, y_train, cv=cv,
                       scoring=["roc_auc", "average_precision"], n_jobs=-1)
    rows.append({
        "model": name,
        "ROC-AUC": s["test_roc_auc"].mean(),
        "ROC-AUC std": s["test_roc_auc"].std(),
        "PR-AUC": s["test_average_precision"].mean(),
    })

res = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False).round(4)
print("\n", res.to_string(index=False))
res.to_csv("reports/model_comparison.csv", index=False)

