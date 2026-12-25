"""Training-only exploratory data visualization (no test-driven feature decisions)."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from diabetes_ml.data import load_dataset, split_dataset, mark_missing_zero, ZERO_MISSING, SEED

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data" / "diabetes.csv")
    p.add_argument("--output", type=Path, default=ROOT / "results")
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    X, y = load_dataset(args.data)
    X_train, _, y_train, _ = split_dataset(X, y, args.seed)
    clean = mark_missing_zero(X_train)
    profile = clean.describe().T
    profile["missing_count"] = clean.isna().sum()
    profile.to_csv(args.output / "train_feature_profile.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    counts = y_train.value_counts().reindex([0, 1])
    axes[0].bar(["Outcome 0", "Outcome 1"], counts, color=["#297c9b", "#df9961"])
    axes[0].set_title("Training outcome counts")
    for i, value in enumerate(counts):
        axes[0].text(i, value + 4, str(value), ha="center")
    missing = clean[ZERO_MISSING].isna().sum().sort_values()
    axes[1].barh(missing.index, missing, color="#297c9b")
    axes[1].set_title("Missing measurements in training rows")
    axes[1].set_xlabel("Zero treated as unavailable")
    fig.savefig(args.output / "eda_overview.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(13, 7), layout="constrained")
    for ax, feature in zip(axes.flat, clean.columns):
        ax.hist(clean.loc[y_train == 0, feature].dropna(), bins=15, alpha=.65, label="Outcome 0", color="#297c9b")
        ax.hist(clean.loc[y_train == 1, feature].dropna(), bins=15, alpha=.6, label="Outcome 1", color="#df9961")
        ax.set_title(feature)
    axes.flat[0].legend(fontsize=8)
    fig.savefig(args.output / "train_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved training-only EDA in {args.output}")


if __name__ == "__main__":
    main()
