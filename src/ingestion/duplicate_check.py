"""Day 2: deeper duplicate / leakage check for UNSW-NB15."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "unsw_nb15"

train = pd.read_csv(RAW / "UNSW_NB15_training-set.csv")
test = pd.read_csv(RAW / "UNSW_NB15_testing-set.csv")

targets = ["attack_cat", "label"]
features = [c for c in train.columns if c not in ["id"] + targets]

print("Train rows:", len(train), "| Test rows:", len(test))

print("\n1. EXACT DUPLICATE ROWS (features + labels)")
print("train:", train.duplicated(subset=features + targets).sum())
print("test :", test.duplicated(subset=features + targets).sum())


def conflicting(df: pd.DataFrame) -> int:
    uniq = df.drop_duplicates(subset=features + targets)
    return int(uniq.duplicated(subset=features, keep=False).sum())


print("\n2. SAME FEATURES BUT DIFFERENT LABELS (after removing exact dups)")
print("train:", conflicting(train))
print("test :", conflicting(test))

tr_feats = train[features].drop_duplicates()
te_uniq = test.drop_duplicates(subset=features + targets)
merged = te_uniq.merge(tr_feats, on=features, how="left", indicator=True)
leaked = (merged["_merge"] == "both").sum()
print("\n3. UNIQUE TEST ROWS THAT ALSO APPEAR IN TRAIN (leakage)")
print(f"{leaked} of {len(te_uniq)} unique test rows ({leaked / len(te_uniq) * 100:.1f}%)")

dup = train.duplicated(subset=features + targets)
summary = pd.DataFrame({
    "rows": train["attack_cat"].value_counts(),
    "duplicates": dup.groupby(train["attack_cat"]).sum(),
})
summary["unique_rows"] = summary["rows"] - summary["duplicates"]
summary["dup_%"] = (summary["duplicates"] / summary["rows"] * 100).round(1)
print("\n4. DUPLICATES PER CLASS (train)")
print(summary.sort_values("rows", ascending=False))