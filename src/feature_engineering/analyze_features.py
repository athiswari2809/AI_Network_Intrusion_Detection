"""Day 4: feature analysis on the processed UNSW-NB15 training data."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
FIG.mkdir(parents=True, exist_ok=True)

data = np.load(PROC / "unsw_processed.npz")
X = data["X_train"]
y = data["y_train_multi"]
names = json.loads((MODELS / "feature_names.json").read_text())
df = pd.DataFrame(X, columns=names)
print(f"Loaded {df.shape[0]} rows x {df.shape[1]} features")

# 1. constant columns
print("\n1. CONSTANT COLUMNS (no variation)")
constant = df.columns[df.std() == 0].tolist()
print(constant if constant else "None")

# 2. highly correlated pairs
print("\n2. HIGHLY CORRELATED PAIRS (|r| > 0.95)")
corr = df.corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
pairs = upper.stack().dropna().sort_values(ascending=False)
high = pairs[pairs > 0.95]
print(f"{len(high)} pairs found")
print(high.head(20).round(3))

# 3. mutual information with the attack class (20k-row sample for speed)
print("\n3. MUTUAL INFORMATION WITH ATTACK CLASS (higher = more informative)")
sample = df.sample(20000, random_state=42)
mi = mutual_info_classif(sample, y[sample.index], random_state=42)
mi_series = pd.Series(mi, index=names).sort_values(ascending=False)
print("\nTop 15:")
print(mi_series.head(15).round(3))
print("\nBottom 10:")
print(mi_series.tail(10).round(3))

mi_series.to_csv(REPORTS / "feature_mutual_information.csv", header=["mutual_info"])

plt.figure(figsize=(8, 7))
mi_series.head(20)[::-1].plot(kind="barh", color="#2b6cb0")
plt.title("Top 20 features by mutual information (train)")
plt.xlabel("Mutual information")
plt.tight_layout()
out = FIG / "feature_mutual_information.png"
plt.savefig(out, dpi=120)
print(f"\nChart saved: {out}")
print("Table saved: reports/feature_mutual_information.csv")