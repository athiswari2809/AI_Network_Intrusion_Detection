"""Day 3: clean UNSW-NB15 (duplicates, conflicting labels, train/test overlap)."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "unsw_nb15"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

TARGETS = ["attack_cat", "label"]
DROP_CONFLICTS_TRAIN = True  # same features, different labels -> ambiguous, drop from train


def main() -> None:
    train = pd.read_csv(RAW / "UNSW_NB15_training-set.csv").drop(columns=["id"])
    test = pd.read_csv(RAW / "UNSW_NB15_testing-set.csv").drop(columns=["id"])
    features = [c for c in train.columns if c not in TARGETS]

    # strip stray spaces in text columns
    for df in (train, test):
        for col in df.select_dtypes(exclude="number").columns:
            df[col] = df[col].str.strip()

    raw_counts = {
        "train_raw": train["attack_cat"].value_counts(),
        "test_raw": test["attack_cat"].value_counts(),
    }
    print(f"Raw rows -> train: {len(train)}, test: {len(test)}")

    # 1. exact duplicates (features + labels)
    train = train.drop_duplicates(subset=features + TARGETS).reset_index(drop=True)
    test = test.drop_duplicates(subset=features + TARGETS).reset_index(drop=True)
    print(f"After removing exact duplicates -> train: {len(train)}, test: {len(test)}")

    # 2. conflicting labels in train
    conflict_mask = train.duplicated(subset=features, keep=False)
    print(f"\nTrain rows with identical features but different labels: {conflict_mask.sum()}")
    if conflict_mask.any():
        print("\nConflicts per class:")
        print(train.loc[conflict_mask, "attack_cat"].value_counts())
        pairs = (
            train.loc[conflict_mask]
            .groupby(features)["attack_cat"]
            .agg(lambda s: " vs ".join(sorted(set(s))))
            .value_counts()
            .head(10)
        )
        print("\nMost common clashing class pairs (feature groups):")
        print(pairs)

    # remember every feature vector seen in train (before dropping conflicts)
    train_keys = train[features].drop_duplicates()

    if DROP_CONFLICTS_TRAIN:
        train = train.loc[~conflict_mask].reset_index(drop=True)
        print(f"\nAfter dropping train conflicts -> train: {len(train)}")

    # 3. test rows that also appear in train (leakage)
    merged = test.merge(train_keys, on=features, how="left", indicator=True)
    keep = (merged["_merge"] == "left_only").to_numpy()
    print(f"\nTest rows also present in train (removed): {(~keep).sum()}")
    test = test.loc[keep].reset_index(drop=True)
    print(f"After removing train/test overlap -> test: {len(test)}")

    # sanity check: zero overlap now
    overlap = test.merge(train[features].drop_duplicates(), on=features, how="inner")
    assert len(overlap) == 0, "Leakage still present!"

    # per-class summary
    summary = pd.DataFrame({
        "train_raw": raw_counts["train_raw"],
        "train_clean": train["attack_cat"].value_counts(),
        "test_raw": raw_counts["test_raw"],
        "test_clean": test["attack_cat"].value_counts(),
    }).fillna(0).astype(int)
    print("\nPER-CLASS SUMMARY")
    print(summary.sort_values("train_raw", ascending=False))

    train.to_csv(OUT / "train_clean.csv", index=False)
    test.to_csv(OUT / "test_clean.csv", index=False)
    print(f"\nSaved: {OUT / 'train_clean.csv'}")
    print(f"Saved: {OUT / 'test_clean.csv'}")


if __name__ == "__main__":
    main()