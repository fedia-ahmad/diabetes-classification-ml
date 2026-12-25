"""Reproducible CLI; select a model with CV, then evaluate on held-out rows."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score

from diabetes_ml.data import load_dataset, split_dataset, FEATURES, ZERO_MISSING, SEED
from diabetes_ml.models import model_specs
from diabetes_ml.evaluate import evaluate_final

ROOT = Path(__file__).resolve().parents[1]
SCORING = {
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "diabetes.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--jobs", type=int, default=1, help="Grid-search parallel workers")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    args.model_dir.mkdir(exist_ok=True, parents=True)
    X, y = load_dataset(args.data)
    X_train, X_test, y_train, y_test = split_dataset(X, y, args.seed)
    assert set(X_train.index).isdisjoint(X_test.index)
    data_sha = hashlib.sha256(args.data.read_bytes()).hexdigest()
    audit = {
        "dataset_sha256": data_sha, "rows": len(X), "features": FEATURES,
        "class_counts": {str(k): int(v) for k, v in y.value_counts().items()},
        "missing_nan_counts": {k: int(v) for k, v in X.isna().sum().items()},
        "zero_as_missing_counts": {k: int((X[k] == 0).sum()) for k in ZERO_MISSING},
        "train_rows": len(X_train), "test_rows": len(X_test),
        "train_class_counts": {str(k): int(v) for k, v in y_train.value_counts().items()},
        "test_class_counts": {str(k): int(v) for k, v in y_test.value_counts().items()},
        "exact_feature_duplicates": int(X.duplicated().sum()),
        "seed": args.seed, "cv_folds": 5,
        "selection_metric": "roc_auc",
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                    "joblib": joblib.__version__},
    }
    (args.output / "data_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    rows, searches = [], {}
    print(f"Train: {len(X_train)} | Held-out test: {len(X_test)} | 5-fold stratified CV\n", flush=True)
    for name, (pipeline, grid) in model_specs(args.seed).items():
        started = time.perf_counter()
        search = GridSearchCV(pipeline, grid, scoring=SCORING, refit="roc_auc", cv=cv,
                              n_jobs=args.jobs, error_score="raise", return_train_score=False)
        search.fit(X_train, y_train)
        idx = search.best_index_
        row = {"model": name}
        for metric in SCORING:
            row[f"cv_{metric}_mean"] = float(search.cv_results_[f"mean_test_{metric}"][idx])
            row[f"cv_{metric}_std"] = float(search.cv_results_[f"std_test_{metric}"][idx])
        row["best_params"] = json.dumps(search.best_params_, sort_keys=True)
        row["search_seconds"] = round(time.perf_counter() - started, 3)
        rows.append(row)
        searches[name] = search
        print(f"{name:24s} | CV ROC-AUC {row['cv_roc_auc_mean']:.4f} ± {row['cv_roc_auc_std']:.4f} | {row['search_seconds']:.1f}s", flush=True)
    results = pd.DataFrame(rows).sort_values("cv_roc_auc_mean", ascending=False, kind="stable")
    results.to_csv(args.output / "cv_model_comparison.csv", index=False)
    chosen = str(results.iloc[0]["model"])
    model = searches[chosen].best_estimator_
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    order = results.iloc[::-1]
    ax.barh(order.model, order.cv_roc_auc_mean, xerr=order.cv_roc_auc_std, color="#297c9b")
    ax.axvline(.5, color="gray", ls="--", lw=1, label="Random ranking")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Cross-validation ROC-AUC (mean ± fold SD)")
    ax.set_title("Model comparison — training data only")
    ax.legend(loc="lower right")
    fig.savefig(args.output / "cv_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    metrics = evaluate_final(model, X_test, y_test, args.output, args.seed)
    metrics.update({"selected_model": chosen, "best_params": searches[chosen].best_params_,
                    "selection_cv_roc_auc": float(results.iloc[0]["cv_roc_auc_mean"]),
                    "test_n": len(X_test), "seed": args.seed, "dataset_sha256": data_sha,
                    "threshold": "estimator default; not clinically validated"})
    (args.output / "test_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    joblib.dump({"pipeline": model, "features": FEATURES, "model_name": chosen,
                 "seed": args.seed, "dataset_sha256": data_sha,
                 "scikit_learn_version": sklearn.__version__}, args.model_dir / "best_model.joblib")
    print(f"\nSelected: {chosen}\nTest ROC-AUC: {metrics['roc_auc']:.4f} | F1: {metrics['f1']:.4f} | Accuracy: {metrics['accuracy']:.4f}", flush=True)
    print(f"Saved model and results in {args.model_dir} and {args.output}", flush=True)


if __name__ == "__main__":
    main()
