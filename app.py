"""Optional Streamlit demo showing aggregate results, not a clinical risk calculator."""
import json
from pathlib import Path
import hashlib
import joblib
import pandas as pd
import sklearn
import streamlit as st

from diabetes_ml.data import load_dataset, split_dataset

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MODEL = ROOT / "models" / "best_model.joblib"
DATA = ROOT / "data" / "diabetes.csv"

st.set_page_config(page_title="Diabetes Classification | ML Benchmark", layout="wide")
st.title("Diabetes Classification")
st.caption("Machine learning benchmark • Academic and educational demonstration")
st.warning("This model is not clinically validated. It is not a medical diagnosis, screening tool, or individual risk assessment.")

if not (RESULTS / "test_metrics.json").exists():
    st.info("Run python -m diabetes_ml.train to generate benchmark results.")
    st.stop()

metrics = json.loads((RESULTS / "test_metrics.json").read_text())
comparison = pd.read_csv(RESULTS / "cv_model_comparison.csv")
st.subheader(metrics["selected_model"])
cols = st.columns(4)
for col, key, title in zip(cols, ["roc_auc", "f1", "balanced_accuracy", "recall"],
                           ["Test ROC-AUC", "Test F1", "Balanced accuracy", "Recall"]):
    col.metric(title, f"{metrics[key]:.3f}")
tabs = st.tabs(["Model comparison", "Held-out evaluation", "Feature inspection", "Dataset demo"])
with tabs[0]:
    st.caption("Selection based on five-fold cross-validation on training rows only.")
    st.image(str(RESULTS / "cv_comparison.png"))
    st.dataframe(comparison[["model", "cv_roc_auc_mean", "cv_average_precision_mean",
                             "cv_accuracy_mean", "cv_f1_mean", "cv_recall_mean"]],
                 hide_index=True, width="stretch")
with tabs[1]:
    st.image(str(RESULTS / "test_performance.png"))
    interval = metrics["roc_auc_bootstrap_95_ci"]
    st.caption(f"Approximate test-row bootstrap 95% ROC-AUC interval: {interval[0]:.3f}–{interval[1]:.3f}. This is not external validation.")
with tabs[2]:
    st.image(str(RESULTS / "feature_importance.png"))
    st.caption("Post-selection permutation importance describes this dataset and model. It is not causal or medical advice.")
with tabs[3]:
    st.write("Select a held-out record to see the trained pipeline process data. No personal input is collected.")
    if not MODEL.exists() or not DATA.exists():
        st.info("Add the original permitted CSV and train locally to enable this demonstration.")
    else:
        @st.cache_resource
        def load_demo():
            # Load only a locally generated trusted artifact.
            bundle = joblib.load(MODEL)
            if bundle["scikit_learn_version"] != sklearn.__version__:
                raise ValueError("Model/scikit-learn version mismatch. Retrain locally.")
            if hashlib.sha256(DATA.read_bytes()).hexdigest() != bundle["dataset_sha256"]:
                raise ValueError("Dataset differs from the model's training dataset. Retrain locally.")
            X, y = load_dataset(DATA)
            _, test_x, _, test_y = split_dataset(X, y, bundle["seed"])
            return bundle, test_x.reset_index(drop=True), test_y.reset_index(drop=True)
        try:
            bundle, test_x, test_y = load_demo()
            row = st.slider("Held-out sample index", 0, len(test_x)-1, 0)
            sample = test_x.iloc[[row]]
            prediction = int(bundle["pipeline"].predict(sample)[0])
            st.dataframe(sample, hide_index=True, width="stretch")
            c1, c2 = st.columns(2)
            c1.metric("Observed dataset label", int(test_y.iloc[row]))
            c2.metric("Model-predicted label", prediction)
            st.caption("Labels are coded dataset outcomes (0 or 1), not a diagnosis for a person.")
        except (ValueError, OSError, KeyError) as exc:
            st.error(str(exc))
