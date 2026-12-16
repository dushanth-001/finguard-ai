import os
import pandas as pd
import shap
import joblib
import matplotlib.pyplot as plt
from sqlalchemy import create_engine
from dotenv import load_dotenv
from src.models.features import FEATURES, add_features

load_dotenv()
engine = create_engine(os.getenv("DB_URL"))
model = joblib.load("artifacts/model.joblib")

df = pd.read_sql("SELECT * FROM customers", engine)
X = add_features(df)[FEATURES].sample(2000, random_state=42)

shap_values = shap.TreeExplainer(model).shap_values(X)

plt.figure()
shap.summary_plot(shap_values, X, show=False)
plt.tight_layout()
plt.savefig("artifacts/shap_summary.png", dpi=150)
plt.close()
print("Saved artifacts/shap_summary.png")