"""Shared UI helpers: data controls, challenge tracking, and copyable Python code."""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

from utils.data import (
    _standardise,
    apply_broken_scaling,
    load_classic_dataset,
    make_classification_data,
)

CHALLENGE_KEYS = [
    "linear_regression",
    "regularized_linear",
    "decision_tree",
    "random_forest",
    "gradient_boosting",
    "kmeans",
    "dbscan",
    "knn",
    "logistic_regression",
    "svm",
    "neural_network",
    "pca",
    "evaluation_metrics",
]


def mark_challenge_complete(page_key):
    """Record a solved experiment challenge in session state."""
    completed = st.session_state.setdefault("completed_challenges", set())
    completed.add(page_key)


def get_completed_challenges():
    """Return the set of completed challenge keys."""
    return st.session_state.setdefault("completed_challenges", set())


def show_code_expander(code_str, title="Copy Python code (your current settings)"):
    """Render a collapsible runnable Python snippet matching the user's current sliders."""
    with st.expander(title):
        st.code(code_str.strip(), language="python")


def classification_data_ex(
    allow_break_scaling=False,
    allow_cv=False,
    allow_upload=True,
    extra_shapes=(),
    default_shape="Moons",
    key_prefix="cls",
):
    """Draw classification data controls and return a dict with train/test and options."""
    st.session_state.setdefault("sample", 0)
    st.markdown("#### The data")
    sources = ["Synthetic", "Classic (sklearn)"] + (["Upload CSV"] if allow_upload else [])
    source = st.radio("Data source", sources, horizontal=True, key=f"{key_prefix}_source")

    feature_names = ["Feature 1", "Feature 2"]
    dataset_desc = ""

    if source == "Synthetic":
        shapes = ["Moons", "Two blobs", "Circles"] + list(extra_shapes)
        idx = shapes.index(default_shape) if default_shape in shapes else 0
        kind = st.selectbox("Shape", shapes, index=idx)
        n_points = st.slider("Number of points", 60, 400, 200, 20)
        noise = st.slider("Noise", 0.0, 0.5, 0.25, 0.05)
        if st.button("New sample", icon=":material/refresh:"):
            st.session_state.sample += 1
        points, labels = make_classification_data(kind, n_points, noise, st.session_state.sample)
        dataset_desc = f"Synthetic {kind} ({n_points} pts, noise={noise})"
    elif source == "Classic (sklearn)":
        classic = st.selectbox("Dataset", ["Iris (2D)", "Breast Cancer (2D)", "Wine (2D)"])
        points, labels, feature_names = load_classic_dataset(classic)
        dataset_desc = classic
    else:
        uploaded = st.file_uploader("Upload CSV (2 numeric features + target)", type=["csv"])
        points = None
        if uploaded is not None:
            try:
                df = pd.read_csv(uploaded).dropna()
                num_cols = list(df.select_dtypes(include=[np.number]).columns)
                all_cols = list(df.columns)
                if len(num_cols) >= 2 and len(all_cols) >= 3:
                    f1 = st.selectbox("Feature 1 column", num_cols, index=0)
                    f2 = st.selectbox("Feature 2 column", num_cols, index=1)
                    target_candidates = [c for c in all_cols if c not in (f1, f2)] or all_cols
                    target_col = st.selectbox("Target column", target_candidates, index=len(target_candidates) - 1)
                    raw_x = df[[f1, f2]].to_numpy(dtype=float)
                    raw_y = df[target_col]
                    unique_vals = pd.unique(raw_y)
                    if len(unique_vals) >= 2:
                        labels = (raw_y == unique_vals[1]).astype(int).to_numpy()
                        points = _standardise(raw_x)
                        feature_names = [str(f1), str(f2)]
                        dataset_desc = f"CSV ({len(labels)} rows)"
                    else:
                        st.warning("Target column needs at least 2 distinct classes. Falling back to Moons.")
                else:
                    st.warning("CSV needs at least 2 numeric feature columns and 1 target column.")
            except Exception as exc:
                st.warning(f"Could not read CSV ({exc}). Falling back to Moons.")
        if points is None:
            st.caption("Upload a CSV above, or explore with the default Moons sample.")
            points, labels = make_classification_data("Moons", 200, 0.25, st.session_state.sample)
            dataset_desc = "Synthetic Moons (CSV fallback)"

    broken_scaling = False
    if allow_break_scaling:
        broken_scaling = st.toggle(
            "Break feature scaling (×100 on Feature 1)",
            value=False,
            help="Multiplies Feature 1 by 100 to show how unscaled features distort distance-based models.",
        )

    use_cv = False
    if allow_cv:
        use_cv = st.toggle(
            "Use 5-fold cross-validation",
            value=False,
            help="Evaluate hyperparameter curves with 5-fold CV on the training set (mean ± 1 std) instead of peeking at the test set.",
        )

    stratify = labels if (np.bincount(labels).min() >= 2) else None
    x_train, x_test, y_train, y_test = train_test_split(
        points, labels, test_size=0.3, stratify=stratify, random_state=0
    )
    if broken_scaling:
        x_train, x_test = apply_broken_scaling(x_train, x_test, factor=100.0)

    st.caption(
        f"{dataset_desc}: {len(y_train)} training (circles), {len(y_test)} test (diamonds)."
    )
    return {
        "train": (x_train, y_train),
        "test": (x_test, y_test),
        "feature_names": feature_names,
        "broken_scaling": broken_scaling,
        "use_cv": use_cv,
        "dataset_desc": dataset_desc,
    }


def classification_data():
    """Backward-compatible wrapper returning (train, test)."""
    bundle = classification_data_ex(allow_break_scaling=False, allow_cv=False, allow_upload=True)
    return bundle["train"], bundle["test"]
