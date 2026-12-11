"""Day 6: XGBoost attack classifier (Normal + 9 attack classes) for UNSW-NB15."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

SEED = 42
WEIGHT_POWER = 0.5  # 1.0 = fully balanced, 0.0 = no weighting


def main() -> None:
    data = np.load(PROC / "unsw_processed.npz")
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train_multi"], data["y_test_multi"]
    names = json.loads((MODELS / "feature_names.json").read_text())
    le = joblib.load(MODELS / "label_encoder.joblib")
    classes = list(le.classes_)
    normal_id = classes.index("Normal")

    # hold out 15% of train for early stopping (test set stays untouched)
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.15, stratify=y_train, random_state=SEED
    )
    w_fit = compute_sample_weight("balanced", y_fit) ** WEIGHT_POWER
    w_val = compute_sample_weight("balanced", y_val) ** WEIGHT_POWER
    print(f"Fit: {len(y_fit)} rows | Validation: {len(y_val)} rows | Test: {len(y_test)} rows")

    model = XGBClassifier(
        objective="multi:softprob",
        n_estimators=800,
        learning_rate=0.1,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        n_jobs=-1,
        eval_metric="mlogloss",
        early_stopping_rounds=30,
        random_state=SEED,
    )
    model.fit(
        X_fit, y_fit,
        sample_weight=w_fit,
        eval_set=[(X_val, y_val)],
        sample_weight_eval_set=[w_val],
        verbose=False,
    )
    print(f"Best iteration: {model.best_iteration} (stopped early if below 800)")

    # ---- final evaluation on TEST (used once)
    proba = model.predict_proba(X_test)
    pred = proba.argmax(axis=1)

    print("\n=== MULTI-CLASS RESULT ON TEST ===")
    print(f"accuracy   : {accuracy_score(y_test, pred):.4f}  (misleading with imbalance)")
    print(f"macro F1   : {f1_score(y_test, pred, average='macro'):.4f}")
    print(f"weighted F1: {f1_score(y_test, pred, average='weighted'):.4f}\n")
    print(classification_report(y_test, pred, target_names=classes, digits=3, zero_division=0))

    # ---- binary view: attack vs normal (comparable with Isolation Forest)
    y_bin = (y_test != normal_id).astype(int)
    attack_score = 1.0 - proba[:, normal_id]
    pred_bin = (attack_score > 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_bin, pred_bin, labels=[0, 1]).ravel()
    binary = {
        "roc_auc": float(roc_auc_score(y_bin, attack_score)),
        "pr_auc": float(average_precision_score(y_bin, attack_score)),
        "precision": float(precision_score(y_bin, pred_bin)),
        "recall": float(recall_score(y_bin, pred_bin)),
        "f1": float(f1_score(y_bin, pred_bin)),
        "fpr": float(fp / (fp + tn)),
    }
    print("=== BINARY VIEW (attack vs normal, same metrics as Isolation Forest) ===")
    print(f"ROC-AUC {binary['roc_auc']:.4f} | PR-AUC {binary['pr_auc']:.4f} "
          f"(useless = {y_bin.mean():.3f})")
    print(f"precision {binary['precision']:.3f} | recall {binary['recall']:.3f} "
          f"| F1 {binary['f1']:.3f} | false-positive rate {binary['fpr']:.3f}")
    print(f"confusion: TN {tn} FP {fp} FN {fn} TP {tp}")

    # ---- most important features
    imp = model.feature_importances_
    order = np.argsort(imp)[::-1][:15]
    print("\n=== TOP 15 FEATURES (gain importance) ===")
    for i in order:
        print(f"  {names[i]:22s} {imp[i]:.4f}")

    # ---- confusion matrix chart (each row sums to 100% of that true class)
    cm = confusion_matrix(y_test, pred, labels=range(len(classes)))
    cm_pct = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("XGBoost confusion matrix on test (% of each true class)")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm_pct[i, j] * 100:.0f}", ha="center", va="center",
                    color="white" if cm_pct[i, j] > 0.5 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    out = FIG / "xgb_confusion_matrix.png"
    plt.savefig(out, dpi=120)

    # ---- save model and metadata
    model.save_model(MODELS / "xgb_classifier.json")
    meta = {
        "model_file": "xgb_classifier.json",
        "classes": classes,
        "best_iteration": int(model.best_iteration),
        "weight_power": WEIGHT_POWER,
        "test_accuracy": float(accuracy_score(y_test, pred)),
        "test_macro_f1": float(f1_score(y_test, pred, average="macro")),
        "test_binary": binary,
        "test_report": classification_report(
            y_test, pred, target_names=classes, output_dict=True, zero_division=0
        ),
    }
    (MODELS / "xgb_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nSaved: models/xgb_classifier.json, models/xgb_meta.json")
    print(f"Chart: {out}")


if __name__ == "__main__":
    main()