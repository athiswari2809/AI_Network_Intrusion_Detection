"""Day 2: first look at the UNSW-NB15 training/testing files."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "unsw_nb15"
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

TRAIN = RAW / "UNSW_NB15_training-set.csv"
TEST = RAW / "UNSW_NB15_testing-set.csv"
FEATURES = RAW / "NUSW-NB15_features.csv"


def section(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def main() -> None:
    for path in (TRAIN, TEST):
        if not path.exists():
            raise SystemExit(f"Missing file: {path}")

    train = pd.read_csv(TRAIN)
    test = pd.read_csv(TEST)

    section("1. SHAPE (expected: train 175,341 rows, test 82,332 rows)")
    print("train:", train.shape)
    print("test :", test.shape)

    section("2. COLUMNS")
    print(list(train.columns))
    print("Same columns in train and test:", list(train.columns) == list(test.columns))

    section("3. COLUMN TYPES")
    print(train.dtypes.value_counts())
    cat_cols = train.select_dtypes(exclude="number").columns.tolist()
    print("Text columns:", cat_cols)
    for col in cat_cols:
        print(f"  {col}: {train[col].nunique()} unique values")

    section("4. MISSING VALUES (train)")
    missing = train.isna().sum()
    print(missing[missing > 0] if missing.any() else "No missing values")

    section("5. DUPLICATE ROWS (ignoring id)")
    feature_cols = [c for c in train.columns if c != "id"]
    print("train duplicates:", train.duplicated(subset=feature_cols).sum())
    print("test duplicates :", test.duplicated(subset=feature_cols).sum())

    section("6. CLASS DISTRIBUTION")
    for name, df in (("train", train), ("test", test)):
        print(f"\n{name} - label (0 = normal, 1 = attack):")
        print(df["label"].value_counts())
        print(f"\n{name} - attack_cat:")
        print(df["attack_cat"].value_counts())

    section("7. DO WE HAVE IP / PORT / TIME COLUMNS?")
    wanted = ["srcip", "dstip", "sport", "dsport", "stime", "ltime"]
    for w in wanted:
        print(f"{w:8s}", "FOUND" if w in train.columns else "not present")

    section("8. QUICK STATS OF KEY TRAFFIC COLUMNS")
    key = [c for c in ["dur", "spkts", "dpkts", "sbytes", "dbytes", "rate"] if c in train.columns]
    print(train[key].describe().round(2))

    section("9. FEATURE DESCRIPTION FILE")
    if FEATURES.exists():
        feats = pd.read_csv(FEATURES, encoding="latin-1")
        print("Shape:", feats.shape)
        print(feats.head(10).to_string())
    else:
        print("Features file not found (optional)")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (name, df) in zip(axes, (("Train", train), ("Test", test))):
        df["attack_cat"].value_counts().plot(kind="bar", ax=ax, color="#2b6cb0")
        ax.set_title(f"{name} set - attack categories")
        ax.set_ylabel("Records")
    plt.tight_layout()
    out = FIG / "unsw_attack_distribution.png"
    plt.savefig(out, dpi=120)
    print(f"\nChart saved: {out}")


if __name__ == "__main__":
    main()