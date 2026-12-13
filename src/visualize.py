"""Generate result images into ./images  (python -m src.visualize)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve, auc

from .data import CLASSES, load, split_xy
from .predict import load_bundle

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "images"
OUT.mkdir(exist_ok=True)
COL = {"Normal": "#2f9e44", "DoS": "#e03131", "Probe": "#f08c00", "R2L": "#7048e8", "U2R": "#c2255c"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)
    print("saved", name)


def main():
    train, test = load("train"), load("test")
    bundle = load_bundle()
    m = json.loads((ROOT / "models" / "metrics.json").read_text())
    labels = list(bundle["label_encoder"].classes_)

    # 1. Class distribution (train vs test)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, df, t in [(axes[0], train, "KDDTrain+"), (axes[1], test, "KDDTest+")]:
        c = df["attack_type"].value_counts().reindex(CLASSES)
        bars = ax.bar(c.index, c.values, color=[COL[k] for k in c.index])
        ax.set_title(f"Class distribution - {t}"); ax.set_ylabel("records")
        for b, v in zip(bars, c.values):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
    save(fig, "01_class_distribution.png")

    # 2. Model comparison (validation vs KDDTest+)
    names = [r["model"] for r in m["validation"]]
    x = np.arange(len(names)); w = 0.2
    fig, ax = plt.subplots(figsize=(10, 4.6))
    series = [("Val accuracy", [r["accuracy"] for r in m["validation"]], "#74c0fc"),
              ("Val macro-F1", [r["macro_f1"] for r in m["validation"]], "#1c7ed6"),
              ("KDDTest+ accuracy", [r["accuracy"] for r in m["kddtest"]], "#ffa94d"),
              ("KDDTest+ macro-F1", [r["macro_f1"] for r in m["kddtest"]], "#e8590c")]
    for i, (lbl, vals, c) in enumerate(series):
        bars = ax.bar(x + (i - 1.5) * w, vals, w, label=lbl, color=c)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylim(0, 1.12)
    ax.set_title("Model comparison: random split vs official test set"); ax.legend(ncol=2, frameon=False)
    save(fig, "02_model_comparison.png")

    # 3. Per-class metrics on KDDTest+ (best model)
    best = next(r for r in m["kddtest"] if r["model"] == m["best_model"])
    pc = pd.DataFrame(best["per_class"]).T.reindex(CLASSES)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    pc.plot.bar(ax=ax, color=["#1c7ed6", "#e8590c", "#2f9e44"], rot=0, width=0.75)
    ax.set_ylim(0, 1.1); ax.set_title(f"Per-class precision / recall / F1 - {m['best_model']} on KDDTest+")
    ax.legend(frameon=False, ncol=3)
    save(fig, "03_per_class_metrics.png")

    # 4. Confusion matrices (counts + row-normalised)
    X, y = split_xy(test)
    y_e = bundle["label_encoder"].transform(y)
    proba = bundle["model"].predict_proba(bundle["preprocessor"].transform(X))
    pred = proba.argmax(1)
    cm = confusion_matrix(y_e, pred)
    cmn = cm / cm.sum(1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    for ax, data, fmt, t in [(axes[0], cm, "{:d}", "Counts"), (axes[1], cmn, "{:.0%}", "Row-normalised (recall)")]:
        im = ax.imshow(data, cmap="Blues")
        ax.set_xticks(range(5)); ax.set_xticklabels(labels); ax.set_yticks(range(5)); ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"Confusion matrix - {t}")
        thr = data.max() / 2
        for i in range(5):
            for j in range(5):
                ax.text(j, i, fmt.format(data[i, j]), ha="center", va="center",
                        color="white" if data[i, j] > thr else "black", fontsize=9)
        ax.spines[:].set_visible(False)
    save(fig, "04_confusion_matrices.png")

    # 5. ROC curves one-vs-rest + binary attack-vs-normal
    fig, ax = plt.subplots(figsize=(6.8, 6))
    for i, c in enumerate(labels):
        fpr, tpr, _ = roc_curve(y_e == i, proba[:, i])
        ax.plot(fpr, tpr, color=COL[c], label=f"{c} (AUC {auc(fpr, tpr):.3f})")
    nidx = labels.index("Normal")
    fpr, tpr, _ = roc_curve(y_e != nidx, 1 - proba[:, nidx])
    ax.plot(fpr, tpr, "k--", lw=2, label=f"Attack vs Normal (AUC {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], color="#adb5bd", lw=1)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves on KDDTest+"); ax.legend(frameon=False, loc="lower right")
    save(fig, "05_roc_curves.png")

    # 6. Feature importance
    fi = pd.read_csv(ROOT / "models" / "feature_importance.csv", index_col=0)["importance"].head(15)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(fi.index[::-1], fi.values[::-1], color="#2b6cb0")
    ax.set_title("Top 15 features (XGBoost)")
    save(fig, "06_feature_importance.png")

    # 7. Confidence distribution
    fig, ax = plt.subplots(figsize=(8, 4.4))
    conf = proba.max(1); ok = pred == y_e
    ax.hist([conf[ok], conf[~ok]], bins=20, stacked=True, color=["#2f9e44", "#e03131"],
            label=["Correct", "Wrong"])
    ax.set_xlabel("Prediction confidence"); ax.set_ylabel("records")
    ax.set_title("Confidence of predictions on KDDTest+"); ax.legend(frameon=False)
    save(fig, "07_confidence_distribution.png")


if __name__ == "__main__":
    main()
