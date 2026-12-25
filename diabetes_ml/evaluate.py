"""Metrics, confidence intervals and post-selection model inspection."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, classification_report,
    RocCurveDisplay, PrecisionRecallDisplay, ConfusionMatrixDisplay,
)

from diabetes_ml.data import SEED


def decision_scores(model, X):
    """Use continuous scores (decision margin or positive-label probability)."""
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X))
    classes = list(model.classes_)
    return model.predict_proba(X)[:, classes.index(1)]


def auc_bootstrap(y, scores, seed=SEED, n_boot=1000):
    """Approximate percentile interval: sampling test rows with replacement."""
    y = np.asarray(y)
    scores = np.asarray(scores)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        ix = rng.integers(0, len(y), len(y))
        if len(np.unique(y[ix])) == 2:
            values.append(roc_auc_score(y[ix], scores[ix]))
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def evaluate_final(model, X_test, y_test, out, seed=SEED):
    """Evaluate only the CV-selected model, once the model choice is frozen."""
    pred = model.predict(X_test)
    scores = decision_scores(model, X_test)
    matrix = confusion_matrix(y_test, pred, labels=[0, 1])
    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, scores),
        "average_precision": average_precision_score(y_test, scores),
        "roc_auc_bootstrap_95_ci": auc_bootstrap(y_test, scores, seed),
        "confusion_matrix_labels_0_1": matrix.tolist(),
        "classification_report": classification_report(y_test, pred, output_dict=True, zero_division=0),
    }
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    ConfusionMatrixDisplay(matrix, display_labels=["0", "1"]).plot(ax=axes[0], cmap="Blues", colorbar=False)
    axes[0].set_title("Confusion matrix")
    RocCurveDisplay.from_predictions(y_test, scores, ax=axes[1], name="Selected model")
    axes[1].plot([0, 1], [0, 1], "--", color="gray", lw=1)
    axes[1].set_title("ROC curve")
    PrecisionRecallDisplay.from_predictions(y_test, scores, ax=axes[2], name="Selected model")
    axes[2].axhline(y_test.mean(), ls="--", color="gray", lw=1, label="Positive rate")
    axes[2].legend(loc="best", fontsize=8)
    axes[2].set_title("Precision-recall curve")
    fig.savefig(out / "test_performance.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    # Descriptive only: never re-select or tune using this test-set analysis.
    importance = permutation_importance(model, X_test, y_test, scoring="roc_auc", n_repeats=25,
                                        random_state=seed, n_jobs=1)
    imp = pd.DataFrame({"feature": X_test.columns, "mean_auc_decrease": importance.importances_mean,
                        "sd": importance.importances_std}).sort_values("mean_auc_decrease", ascending=False)
    imp.to_csv(out / "permutation_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    plot = imp.iloc[::-1]
    ax.barh(plot.feature, plot.mean_auc_decrease, xerr=plot.sd, color="#297c9b", alpha=.85)
    ax.axvline(0, color="black", lw=.8)
    ax.set_xlabel("Decrease in ROC-AUC after shuffling (mean ± SD)")
    ax.set_title("Held-out permutation importance (descriptive)")
    fig.savefig(out / "feature_importance.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return metrics
