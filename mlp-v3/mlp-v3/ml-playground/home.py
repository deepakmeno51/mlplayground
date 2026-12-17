import streamlit as st

from utils.thumbnails import all_thumbnails
from utils.ui import CHALLENGE_KEYS, get_completed_challenges

st.title("Understand the machine. Not just the output.")
st.markdown(
    "Fourteen interactive labs in which your decisions change the results. "
    "Each small picture below is computed live by the algorithm it describes."
)

completed = get_completed_challenges() & set(CHALLENGE_KEYS)
prog_col, reset_col = st.columns([4, 1], vertical_alignment="center")
prog_col.progress(
    len(completed) / len(CHALLENGE_KEYS),
    text=f"**Course progress:** {len(completed)} of {len(CHALLENGE_KEYS)} challenges completed",
)
if completed and reset_col.button("Reset progress", icon=":material/restart_alt:"):
    st.session_state["completed_challenges"] = set()
    st.rerun()

EXPERIMENTS = [
    ("linear_regression", "Linear Regression", "How machines learn relationships, react to outliers, and animate gradient descent"),
    ("regularized_linear", "Regularized Linear Models (Ridge & Lasso)", "How L1/L2 penalties tame overfitting, shrink weights, and react to feature scaling"),
    ("decision_tree", "Decision Trees", "How machines make axis-aligned decisions — click any point to trace its path"),
    ("random_forest", "Random Forest", "How many bootstrapped trees average into a lower-variance model"),
    ("gradient_boosting", "Gradient Boosting (XGBoost / LightGBM)", "How sequential trees correct each other's mistakes round by round"),
    ("kmeans", "K-Means", "How centroids iteratively discover round groups — animate Lloyd's algorithm"),
    ("dbscan", "DBSCAN vs. K-Means", "How density-based clustering traces curved shapes and isolates noise"),
    ("knn", "K-Nearest Neighbours", "How neighbours vote, and why broken feature scaling breaks distance metrics"),
    ("logistic_regression", "Logistic Regression", "How weighted scores become probabilities and thresholds trade precision for recall"),
    ("svm", "Support Vector Machines (SVM)", "How maximum margins, support vectors, and kernels separate classes"),
    ("neural_network", "Mini Neural Network (MLP)", "How stacked layers and non-linear activations solve Spirals, Circles, and XOR"),
    ("pca", "Principal Component Analysis (PCA)", "How machines compress dimensions while keeping variance"),
    ("evaluation_metrics", "Evaluation Metrics & Class Imbalance", "Why accuracy misleads on rare classes, and how ROC vs PR curves tell the truth"),
    ("model_arena", "Model Arena (Side-by-Side Comparison)", "Pit 2–3 classifiers head-to-head on synthetic, classic sklearn, or your own CSV data"),
]

thumbnails = st.cache_data(all_thumbnails)()

for number, (key, name, summary) in enumerate(EXPERIMENTS, start=1):
    badge = "  ✅" if key in completed else ""
    with st.container(border=True):
        picture, words, action = st.columns([1, 3, 1], vertical_alignment="center")
        picture.image(thumbnails[key], width=170)
        words.subheader(f"{number}. {name}{badge}", anchor=False)
        words.write(summary)
        if action.button("Start experiment", key=key, type="primary", width="stretch"):
            st.switch_page(f"experiments/{key}.py")
