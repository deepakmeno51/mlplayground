import streamlit as st

from utils.thumbnails import all_thumbnails
from utils.ui import (
    CHALLENGE_KEYS,
    get_completed_challenges,
    reset_completed_challenges,
)

completed = get_completed_challenges() & set(CHALLENGE_KEYS)

# Editorial Hero Header
hero_left, hero_right = st.columns([3.2, 1.1], vertical_alignment="bottom")
with hero_left:
    st.title("Understand the machine. Not just the output.")
    st.markdown(
        "Fourteen interactive machine learning labs where every slider, outlier, and scaling toggle "
        "changes the model live—on synthetic data, classic `scikit-learn` datasets, or your own CSV."
    )
with hero_right:
    if st.button("Open Model Arena", type="primary", icon=":material/compare:", use_container_width=True):
        st.switch_page("experiments/model_arena.py")

# Quick Stats Strip
m1, m2, m3 = st.columns(3)
m1.metric("Interactive Labs", "14", delta="Supervised · Unsupervised · Eval", delta_color="off", border=True)
m2.metric("Challenges Solved", f"{len(completed)} / {len(CHALLENGE_KEYS)}", delta="Persists in URL", delta_color="off", border=True)
m3.metric("Features", "Live Animations", delta="5-fold CV · Break Scaling · Code Export", delta_color="off", border=True)

prog_col, reset_col = st.columns([4.5, 1], vertical_alignment="center")
prog_col.progress(
    len(completed) / len(CHALLENGE_KEYS),
    text=f"**Course progress:** {len(completed)} of {len(CHALLENGE_KEYS)} challenges completed",
)
if completed and reset_col.button("Reset", icon=":material/restart_alt:", use_container_width=True):
    reset_completed_challenges()
    st.rerun()

EXPERIMENTS = [
    ("linear_regression", "Linear Regression", "Supervised", ["Animated", "Outliers"],
     "Fit a line by hand, inject outliers, and animate hand-written gradient descent."),
    ("regularized_linear", "Ridge & Lasso", "Supervised", ["Presets", "CV", "Scaling"],
     "Tame high-degree overfitting with L2/L1 penalties and inspect weight shrinkage paths."),
    ("decision_tree", "Decision Trees", "Supervised", ["Presets", "Click Path", "CV"],
     "Watch axis-aligned splits form—click any point on the chart to trace its exact decision path."),
    ("random_forest", "Random Forest", "Supervised", ["OOB Score", "CV"],
     "See how averaging bootstrapped trees cuts variance compared to a single deep tree."),
    ("gradient_boosting", "Gradient Boosting", "Supervised", ["XGBoost / LGB", "Animated"],
     "Compare level-wise XGBoost vs leaf-wise LightGBM and animate sequential boosting rounds."),
    ("knn", "K-Nearest Neighbours", "Supervised", ["Presets", "Scaling", "CV"],
     "Move a live query star to inspect neighbour votes and break feature scaling."),
    ("logistic_regression", "Logistic Regression", "Supervised", ["Sigmoid", "Threshold"],
     "Map linear scores through the sigmoid curve and trade precision for recall."),
    ("svm", "Support Vector Machines", "Supervised", ["Presets", "Kernels", "Scaling"],
     "Visualise maximum-margin boundaries, ±1 margin edges, and circled support vectors."),
    ("neural_network", "Mini Neural Network (MLP)", "Supervised", ["Presets", "Spiral / XOR"],
     "Stack 1–2 hidden layers and activations to bend space around Spirals and XOR."),
    ("kmeans", "K-Means", "Unsupervised", ["Animated", "Elbow"],
     "Animate Lloyd's centroid updates step by step and compare against a best-of-10 benchmark."),
    ("dbscan", "DBSCAN vs. K-Means", "Unsupervised", ["Density", "Noise"],
     "Trace curved clusters like Moons, isolate outliers as noise (-1), and tune eps."),
    ("pca", "Principal Component Analysis", "Unsupervised", ["3D", "Scaling"],
     "Compress 3D/6D clouds along maximum-variance axes and inspect reconstructions."),
    ("evaluation_metrics", "ROC & PR Curves", "Unsupervised", ["Imbalance", "AUROC / AP"],
     "See why accuracy misleads on rare classes and why Precision-Recall exposes false alarms."),
    ("model_arena", "Model Arena", "Comparison", ["Presets", "Head-to-Head"],
     "Pit 2–3 classifiers side by side on the exact same dataset, comparing accuracy and fit time."),
]

thumbnails = st.cache_data(all_thumbnails)()


def render_grid(items, tab_key):
    for row_start in range(0, len(items), 2):
        cols = st.columns(2, gap="medium")
        for col, (key, name, cat, tags, summary) in zip(cols, items[row_start:row_start + 2]):
            with col:
                with st.container(border=True):
                    pic_col, text_col = st.columns([1.05, 2.2], vertical_alignment="center")
                    pic_col.image(thumbnails[key], use_container_width=True)
                    with text_col:
                        title_suffix = " ✅" if key in completed else ""
                        st.markdown(f"**{name}{title_suffix}**")
                        tag_line = " ".join(f":blue-badge[{t}]" for t in tags)
                        st.markdown(tag_line)
                        st.caption(summary)
                        if st.button("Open lab", key=f"{tab_key}_{key}", type="primary", use_container_width=True):
                            st.switch_page(f"experiments/{key}.py")


tab_all, tab_sup, tab_unsup, tab_arena = st.tabs([
    f"All Labs ({len(EXPERIMENTS)})",
    "Supervised (9)",
    "Unsupervised & Eval (4)",
    "Model Arena (1)",
])

with tab_all:
    render_grid(EXPERIMENTS, "all")
with tab_sup:
    render_grid([e for e in EXPERIMENTS if e[2] == "Supervised"], "sup")
with tab_unsup:
    render_grid([e for e in EXPERIMENTS if e[2] == "Unsupervised"], "unsup")
with tab_arena:
    render_grid([e for e in EXPERIMENTS if e[2] == "Comparison"], "arena")
