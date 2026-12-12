import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

OUT = "reports/eda"
COLS = [
    "default", "revolving_utilization", "age",
    "past_due_30_59", "debt_ratio", "monthly_income",
    "open_credit_lines", "past_due_90",
    "real_estate_loans", "past_due_60_89", "dependents",
]
df = pd.read_csv("data/raw/cs-training.csv", index_col=0)
df.columns = COLS

# 1. Basic info
print("Shape:", df.shape)
print("Duplicates:", df.duplicated().sum())
print("\nMissing values:\n", df.isna().sum()[df.isna().sum() > 0])
print("\nDefault rate: {:.2%}".format(df["default"].mean()))
print("\n", df.describe().T[["min", "50%", "max"]])

# 2. Target distribution
plt.figure(figsize=(5, 4))
df["default"].value_counts().plot(kind="bar", color=["#4c9", "#e55"])
plt.title("Target distribution (0 = repaid, 1 = default)")
plt.xticks(rotation=0)
plt.tight_layout(); plt.savefig(f"{OUT}/01_target.png", dpi=120); plt.close()

# 3. Missing values
miss = df.isna().mean().mul(100)
miss = miss[miss > 0]
plt.figure(figsize=(5, 4))
miss.plot(kind="bar", color="#e90")
plt.ylabel("% missing"); plt.title("Missing values")
plt.tight_layout(); plt.savefig(f"{OUT}/02_missing.png", dpi=120); plt.close()

# 4. Distributions
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for ax, col in zip(axes.ravel(),
                   ["age", "monthly_income", "debt_ratio",
                    "revolving_utilization", "open_credit_lines", "dependents"]):
    data = df[col].dropna()
    data = data[data <= data.quantile(0.99)]
    ax.hist(data, bins=40, color="#58a")
    ax.set_title(col)
plt.tight_layout(); plt.savefig(f"{OUT}/03_distributions.png", dpi=120); plt.close()

# 5. Default rate by age band
age = df[(df["age"] >= 18) & (df["age"] <= 100)].copy()
age["band"] = pd.cut(age["age"], [17, 25, 35, 45, 55, 65, 100])
rate = age.groupby("band", observed=True)["default"].mean().mul(100)
plt.figure(figsize=(6, 4))
rate.plot(kind="bar", color="#e55")
plt.ylabel("Default rate %"); plt.title("Default rate by age band")
plt.tight_layout(); plt.savefig(f"{OUT}/04_age_default.png", dpi=120); plt.close()

# 6. Default rate by late payments
plt.figure(figsize=(7, 4))
tmp = df[df["past_due_90"] <= 10]
tmp.groupby("past_due_90")["default"].mean().mul(100).plot(kind="bar", color="#e55")
plt.ylabel("Default rate %"); plt.title("Default rate by number of 90+ day late payments")
plt.tight_layout(); plt.savefig(f"{OUT}/05_late_default.png", dpi=120); plt.close()

# 7. Correlation
plt.figure(figsize=(9, 7))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation matrix")
plt.tight_layout(); plt.savefig(f"{OUT}/06_correlation.png", dpi=120); plt.close()

# 8. Data quality checks
print("\n--- Data quality ---")
print("Age < 18 or > 100:", ((df["age"] < 18) | (df["age"] > 100)).sum())
print("Utilization > 1.5:", (df["revolving_utilization"] > 1.5).sum())
print("Debt ratio > 10:", (df["debt_ratio"] > 10).sum())
for c in ["past_due_30_59", "past_due_60_89", "past_due_90"]:
    print(f"{c} values 96 or 98:", df[c].isin([96, 98]).sum())
print("\nCharts saved in", OUT)