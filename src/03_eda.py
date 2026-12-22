from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Project paths
project_path = Path(__file__).resolve().parents[1]
results_path = project_path / "results" / "eda"
results_path.mkdir(parents=True, exist_ok=True)

# Load training data only
df = pd.read_csv(project_path / "data" / "train.csv")

X = df.drop(columns=["class"])
y = df["class"]

sns.set_theme(style="whitegrid")

# ==========================================
# 1. CLASS DISTRIBUTION
# ==========================================

class_counts = y.value_counts().sort_index()

print("========== CLASS DISTRIBUTION ==========")
print(class_counts)

plt.figure(figsize=(8, 5))

ax = sns.countplot(
    data=df,
    x="class",
    hue="class",
    palette=["#2563eb", "#dc2626"],
    legend=False
)

ax.set_xticks([0, 1])
ax.set_xticklabels(["Non-Bankrupt", "Bankrupt"])

plt.title("Training Data Class Distribution")
plt.xlabel("Company Status")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig(results_path / "class_distribution.png", dpi=300)
plt.close()

# ==========================================
# 2. MISSING VALUES
# ==========================================

missing = X.isna().sum().sort_values(ascending=False)

print("\n========== MISSING VALUES ==========")
print(missing.head(10))

missing.to_csv(
    results_path / "missing_values.csv",
    header=["Missing Count"]
)

plt.figure(figsize=(10, 6))

missing.head(10).sort_values().plot(
    kind="barh",
    color="#e59a23"
)

plt.title("Top 10 Features with Missing Values")
plt.xlabel("Number of Missing Values")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig(results_path / "missing_values.png", dpi=300)
plt.close()

# ==========================================
# 3. OUTLIER ANALYSIS USING IQR
# ==========================================

Q1 = X.quantile(0.25)
Q3 = X.quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outliers = (
    (X.lt(lower_bound)) |
    (X.gt(upper_bound))
).sum().sort_values(ascending=False)

print("\n========== OUTLIER COUNTS ==========")
print(outliers.head(10))

outliers.to_csv(
    results_path / "outliers.csv",
    header=["Outlier Count"]
)

plt.figure(figsize=(10, 6))

outliers.head(10).sort_values().plot(
    kind="barh",
    color="#8b5cf6"
)

plt.title("Top 10 Features with IQR Outliers")
plt.xlabel("Number of Outliers")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig(results_path / "outliers.png", dpi=300)
plt.close()

# ==========================================
# 4. DESCRIPTIVE STATISTICS
# ==========================================

X.describe().T.to_csv(
    results_path / "descriptive_statistics.csv"
)

print("\nEDA completed successfully!")
print("Results saved in:", results_path)