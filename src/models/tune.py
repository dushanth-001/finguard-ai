import json
import optuna
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier
from src.models.data import load_split

X_train, X_val, X_test, y_train, y_val, y_test = load_split()
spw = (y_train == 0).sum() / (y_train == 1).sum()
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)


def objective(trial):
    model = XGBClassifier(
        n_estimators=trial.suggest_int("n_estimators", 200, 600, step=100),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        max_depth=trial.suggest_int("max_depth", 3, 7),
        min_child_weight=trial.suggest_int("min_child_weight", 1, 10),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 0.1, 10, log=True),
        scale_pos_weight=spw,
        tree_method="hist",
        random_state=42,
    )
    return cross_val_score(model, X_train, y_train, cv=cv,
                           scoring="roc_auc", n_jobs=-1).mean()


optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=25, show_progress_bar=True)

print("Best CV ROC-AUC:", round(study.best_value, 4))
print("Best params:", study.best_params)
with open("artifacts/best_params.json", "w") as f:
    json.dump(study.best_params, f, indent=2)
    