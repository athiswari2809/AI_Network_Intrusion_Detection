"""Day 5: Isolation Forest anomaly detector for UNSW-NB15 (trained on Normal traffic only)."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

SEED = 42
TARGET_FPR = 0.05  # share of normal traffic we accept flagging as anomalous
REDUNDANT = ["ct_ftp_cmd", "swin", "dwin", "ct_flw_http_mthd", "proto_udp"]


def evaluate(scores, y, thr):
    pred = scores > thr
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y, scores)),
        "pr_auc": float(average_precision_score(y, scores)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred)),
        "f1": float(f1_score(y, pred)),
        "fpr": float(fp / (fp + tn)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def main() -> None:
    data = np.load(PROC / "unsw_processed.npz")
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train_bin"], data["y_test_bin"]
    y_test_multi = data["y_test_multi"]
    names = json.loads((MODELS / "feature_names.json").read_text())
    le = joblib.load(MODELS / "label_encoder.joblib")

    # ---- split: fit on Normal only; validation = held-out Normal + sampled attacks
    rng = np.random.default_rng(SEED)
    normal_idx = np.where(y_train == 0)[0]
    attack_idx = np.where(y_train == 1)[0]
    fit_idx, val_norm_idx = train_test_split(normal_idx, test_size=0.2, random_state=SEED)
    val_att_idx = rng.choice(attack_idx, size=len(val_norm_idx), replace=False)
    val_idx = np.concatenate([val_norm_idx, val_att_idx])
    y_val = y_train[val_idx]
    print(f"Fit (normal only): {len(fit_idx)} | Validation: {len(val_norm_idx)} normal + {len(val_att_idx)} attack")
    print(f"Test: {len(y_test)} rows, {y_test.mean() * 100:.1f}% attacks "
          f"(PR-AUC of a useless detector = {y_test.mean():.3f})")

    configs = {
        "all_features": list(names),
        "reduced_features": [n for n in names if n not in REDUNDANT],
    }

    results, models, extras = {}, {}, {}
    for cfg, cols in configs.items():
        ci = [names.index(c) for c in cols]
        model = IsolationForest(n_estimators=200, max_samples=256, random_state=SEED, n_jobs=-1)
        model.fit(X_train[fit_idx][:, ci])

        def score(X):  # higher = more anomalous
            return -model.score_samples(X[:, ci])

        s_val, s_test = score(X_train[val_idx]), score(X_test)
        s_val_normal = s_val[y_val == 0]
        thr = float(np.quantile(s_val_normal, 1 - TARGET_FPR))

        res = {"n_features": len(cols), "threshold": thr,
               "val_roc_auc": float(roc_auc_score(y_val, s_val)),
               "test": evaluate(s_test, y_test, thr)}
        results[cfg], models[cfg] = res, model
        extras[cfg] = {"s_test": s_test, "s_val_normal": s_val_normal, "cols": cols}

        t = res["test"]
        print(f"\n=== {cfg} ({len(cols)} features) ===")
        print(f"validation ROC-AUC : {res['val_roc_auc']:.4f}")
        print(f"test ROC-AUC       : {t['roc_auc']:.4f}")
        print(f"test PR-AUC        : {t['pr_auc']:.4f}")
        print(f"at threshold {thr:.4f}: precision {t['precision']:.3f} | recall {t['recall']:.3f} "
              f"| F1 {t['f1']:.3f} | false-positive rate {t['fpr']:.3f}")
        print(f"confusion: TN {t['tn']} FP {t['fp']} FN {t['fn']} TP {t['tp']}")

    # ---- pick the config using VALIDATION only
    best = max(results, key=lambda k: results[k]["val_roc_auc"])
    print(f"\nSelected on validation ROC-AUC: {best}")

    s_test, thr = extras[best]["s_test"], results[best]["threshold"]
    pred = s_test > thr
    print("\nPER-CLASS RESULT ON TEST (selected model)")
    print(f"{'class':16s}{'rows':>8s}{'flagged':>10s}   meaning")
    per_class = {}
    for i, cname in enumerate(le.classes_):
        mask = y_test_multi == i
        rate = float(pred[mask].mean())
        per_class[cname] = rate
        meaning = "false-positive rate" if cname == "Normal" else "detection rate"
        print(f"{cname:16s}{int(mask.sum()):8d}{rate * 100:9.1f}%   {meaning}")

    # ---- save model + metadata the backend will need
    s_norm = extras[best]["s_val_normal"]
    meta = {
        "model_file": "isolation_forest.joblib",
        "feature_columns": extras[best]["cols"],
        "threshold": thr,
        "target_fpr": TARGET_FPR,
        "normal_score_percentiles": {
            "p50": float(np.quantile(s_norm, 0.50)),
            "p95": float(np.quantile(s_norm, 0.95)),
            "p99": float(np.quantile(s_norm, 0.99)),
        },
        "selected_config": best,
        "results": results,
        "per_class_flag_rate_test": per_class,
        "trained_on": "Normal rows of cleaned UNSW-NB15 training split",
    }
    joblib.dump(models[best], MODELS / "isolation_forest.joblib")
    (MODELS / "isolation_forest_meta.json").write_text(json.dumps(meta, indent=2))

    # ---- chart
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.linspace(s_test.min(), s_test.max(), 80)
    ax.hist(s_test[y_test == 0], bins=bins, alpha=0.6, color="#2b6cb0", label="Normal")
    ax.hist(s_test[y_test == 1], bins=bins, alpha=0.6, color="#c53030", label="Attack")
    ax.axvline(thr, color="black", linestyle="--", label=f"threshold ({TARGET_FPR:.0%} FPR on validation)")
    ax.set_xlabel("Anomaly score (higher = more anomalous)")
    ax.set_ylabel("Test records")
    ax.set_title(f"Isolation Forest scores on test set ({best})")
    ax.legend()
    plt.tight_layout()
    out = FIG / "iforest_score_distribution.png"
    plt.savefig(out, dpi=120)
    print(f"\nSaved: models/isolation_forest.joblib, models/isolation_forest_meta.json")
    print(f"Chart: {out}")


if __name__ == "__main__":
    main()