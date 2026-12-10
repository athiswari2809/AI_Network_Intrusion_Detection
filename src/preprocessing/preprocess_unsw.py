"""Day 3: encode + scale cleaned UNSW-NB15 and save a reusable preprocessor."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    LabelEncoder,
    OneHotEncoder,
    StandardScaler,
)

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)

CAT_COLS = ["proto", "service", "state"]
TARGETS = ["attack_cat", "label"]
SKEW_LIMIT = 5.0       # more skewed than this -> log transform
MIN_DISTINCT = 10      # ...but only for columns with more than this many distinct values
MIN_CATEGORY_ROWS = 50  # categories with fewer train rows are merged into 'infrequent'


def main() -> None:
    train = pd.read_csv(PROC / "train_clean.csv")
    test = pd.read_csv(PROC / "test_clean.csv")

    X_train = train.drop(columns=TARGETS)
    X_test = test.drop(columns=TARGETS)

    numeric_cols = [c for c in X_train.columns if c not in CAT_COLS]
    skewed = [
        c for c in numeric_cols
        if X_train[c].nunique() > MIN_DISTINCT
        and X_train[c].min() >= 0
        and X_train[c].skew() > SKEW_LIMIT
    ]
    other_num = [c for c in numeric_cols if c not in skewed]
    print(f"Numeric columns: {len(numeric_cols)} "
          f"({len(skewed)} log-transformed, {len(other_num)} scaled only)")
    print("Log-transformed:", skewed)

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                  min_frequency=MIN_CATEGORY_ROWS,
                                  sparse_output=False), CAT_COLS),
            ("skew", Pipeline([
                ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                ("scale", StandardScaler()),
            ]), skewed),
            ("num", StandardScaler(), other_num),
        ],
        verbose_feature_names_out=False,
    )

    # fit on TRAIN only, then apply to test
    Xtr = preprocessor.fit_transform(X_train).astype(np.float32)
    Xte = preprocessor.transform(X_test).astype(np.float32)
    feature_names = preprocessor.get_feature_names_out().tolist()

    ohe = preprocessor.named_transformers_["cat"]
    print("\nCategorical encoding:")
    for col, cats, infreq in zip(CAT_COLS, ohe.categories_, ohe.infrequent_categories_):
        merged = [] if infreq is None else list(infreq)
        kept = [c for c in cats if c not in merged]
        print(f"  {col}: {len(cats)} values -> {len(kept)} kept, {len(merged)} merged as 'infrequent'")
        print(f"     kept: {kept}")

    # labels
    le = LabelEncoder().fit(train["attack_cat"])
    y_tr_multi = le.transform(train["attack_cat"])
    y_te_multi = le.transform(test["attack_cat"])
    y_tr_bin = train["label"].to_numpy()
    y_te_bin = test["label"].to_numpy()

    print("\nClass encoding:")
    for i, name in enumerate(le.classes_):
        print(f"  {i} = {name}")

    # sanity checks
    assert np.isfinite(Xtr).all() and np.isfinite(Xte).all(), "NaN/inf found"
    assert Xtr.shape[1] == Xte.shape[1] == len(feature_names)
    print(f"\nX_train: {Xtr.shape} | X_test: {Xte.shape}")
    print("No NaN/inf values: OK")

    # save everything
    np.savez_compressed(
        PROC / "unsw_processed.npz",
        X_train=Xtr, X_test=Xte,
        y_train_multi=y_tr_multi, y_test_multi=y_te_multi,
        y_train_bin=y_tr_bin, y_test_bin=y_te_bin,
    )
    joblib.dump(preprocessor, MODELS / "preprocessor.joblib")
    joblib.dump(le, MODELS / "label_encoder.joblib")
    (MODELS / "feature_names.json").write_text(json.dumps(feature_names, indent=2))
    print("\nSaved: data/processed/unsw_processed.npz")
    print("Saved: models/preprocessor.joblib, label_encoder.joblib, feature_names.json")


if __name__ == "__main__":
    main()