"""Train, compare and save intrusion-detection models.

Usage:  python -m src.train            (full run, ~2-4 min)
        python -m src.train --quick    (smaller models, faster)
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score,
                             precision_recall_fscore_support, confusion_matrix)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from .data import CATEGORICAL, CLASSES, NUMERIC, load, split_xy

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)
SEED = 42


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])


def evaluate(name, y_true, y_pred, labels):
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(labels)), zero_division=0)
    return {
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "per_class": {l: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i])}
                      for i, l in enumerate(labels)},
        # binary view: attack vs normal
        "detection_rate": float(np.mean(
            (y_pred[y_true != 0] != 0))),
        "false_alarm_rate": float(np.mean(
            (y_pred[y_true == 0] != 0))),
    }


def main(quick: bool = False):
    train_df, test_df = load("train"), load("test")
    print(f"Train: {train_df.shape}  Test (KDDTest+): {test_df.shape}")
    print(train_df["attack_type"].value_counts().to_string(), "\n")

    X_full, y_full = split_xy(train_df)
    X_test, y_test = split_xy(test_df)

    le = LabelEncoder().fit(CLASSES)           # fixed class order
    y_full_e, y_test_e = le.transform(y_full), le.transform(y_test)
    labels = list(le.classes_)

    # Hold-out validation split from training data (random split -> "easy" benchmark)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_full, y_full_e, test_size=0.2, stratify=y_full_e, random_state=SEED)

    pre = build_preprocessor().fit(X_tr)
    Xtr, Xval, Xte = pre.transform(X_tr), pre.transform(X_val), pre.transform(X_test)
    feat_names = list(pre.get_feature_names_out())

    # Class imbalance: balanced sample weights (R2L/U2R are rare)
    sw = compute_sample_weight("balanced", y_tr)

    n_est = 100 if quick else 300
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=n_est, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED),
        "XGBoost": XGBClassifier(
            n_estimators=n_est, max_depth=8, learning_rate=0.1, subsample=0.9,
            colsample_bytree=0.8, objective="multi:softprob", tree_method="hist",
            n_jobs=-1, random_state=SEED, eval_metric="mlogloss"),
    }

    results = {"validation": [], "kddtest": []}
    fitted = {}
    for name, model in models.items():
        t0 = time.time()
        if name == "XGBoost":
            model.fit(Xtr, y_tr, sample_weight=sw)   # XGBoost has no class_weight arg
        else:
            model.fit(Xtr, y_tr)
        fit_s = time.time() - t0
        fitted[name] = model
        rv = evaluate(name, y_val, model.predict(Xval), labels)
        rt = evaluate(name, y_test_e, model.predict(Xte), labels)
        rv["fit_seconds"] = rt["fit_seconds"] = round(fit_s, 1)
        results["validation"].append(rv)
        results["kddtest"].append(rt)
        print(f"{name:20s} | val acc {rv['accuracy']:.4f} macroF1 {rv['macro_f1']:.4f} "
              f"| KDDTest+ acc {rt['accuracy']:.4f} macroF1 {rt['macro_f1']:.4f} "
              f"DR {rt['detection_rate']:.3f} FAR {rt['false_alarm_rate']:.3f}")

    # Pick best model by validation macro-F1 (never by the test set)
    best_name = max(results["validation"], key=lambda r: r["macro_f1"])["model"]
    best = fitted[best_name]
    print(f"\nBest on validation macro-F1: {best_name}")

    # Final report on KDDTest+
    y_pred = best.predict(Xte)
    print("\nKDDTest+ classification report")
    print(classification_report(y_test_e, y_pred, target_names=labels, zero_division=0))

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ConfusionMatrixDisplay(confusion_matrix(y_test_e, y_pred), display_labels=labels).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(f"{best_name} - KDDTest+")
    plt.tight_layout()
    fig.savefig(MODELS / "confusion_matrix.png", dpi=140)
    plt.close(fig)

    # Feature importance (tree models)
    if hasattr(best, "feature_importances_"):
        imp = pd.Series(best.feature_importances_, index=feat_names).sort_values(ascending=False)
        imp.head(20).to_csv(MODELS / "feature_importance.csv", header=["importance"])
        fig, ax = plt.subplots(figsize=(7, 6))
        imp.head(15)[::-1].plot.barh(ax=ax, color="#2b6cb0")
        ax.set_title("Top 15 features")
        plt.tight_layout()
        fig.savefig(MODELS / "feature_importance.png", dpi=140)
        plt.close(fig)

    # Persist artefacts
    joblib.dump({"preprocessor": pre, "model": best, "label_encoder": le,
                 "model_name": best_name, "feature_names": feat_names},
                MODELS / "nids_model.joblib", compress=3)
    results["best_model"] = best_name
    (MODELS / "metrics.json").write_text(json.dumps(results, indent=2))

    # A small demo file for the dashboard (stratified sample of KDDTest+)
    demo = pd.concat([g.sample(min(len(g), 200), random_state=SEED)
                      for _, g in test_df.groupby("attack_type")])
    demo.sample(frac=1, random_state=SEED).to_csv(ROOT / "data" / "sample_traffic.csv", index=False)
    print("\nSaved model, metrics and plots to", MODELS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
