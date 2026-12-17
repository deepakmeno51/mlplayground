import streamlit as st

from utils.ui import CHALLENGE_KEYS, get_completed_challenges

st.set_page_config(page_title="ML Playground", page_icon="🧠", layout="wide")

home = st.Page("home.py", title="Home", icon=":material/home:", default=True)
arena = st.Page("experiments/model_arena.py", title="Model Arena", icon=":material/compare:")

supervised = [
    st.Page("experiments/linear_regression.py", title="Linear Regression", icon=":material/show_chart:"),
    st.Page("experiments/regularized_linear.py", title="Ridge & Lasso", icon=":material/tune:"),
    st.Page("experiments/decision_tree.py", title="Decision Trees", icon=":material/account_tree:"),
    st.Page("experiments/random_forest.py", title="Random Forest", icon=":material/forest:"),
    st.Page("experiments/gradient_boosting.py", title="Gradient Boosting", icon=":material/bolt:"),
    st.Page("experiments/knn.py", title="K-Nearest Neighbours", icon=":material/hub:"),
    st.Page("experiments/logistic_regression.py", title="Logistic Regression", icon=":material/line_curve:"),
    st.Page("experiments/svm.py", title="Support Vector Machines", icon=":material/linear_scale:"),
    st.Page("experiments/neural_network.py", title="Mini Neural Network", icon=":material/neurology:"),
]

unsupervised_eval = [
    st.Page("experiments/kmeans.py", title="K-Means", icon=":material/scatter_plot:"),
    st.Page("experiments/dbscan.py", title="DBSCAN vs. K-Means", icon=":material/bubble_chart:"),
    st.Page("experiments/pca.py", title="PCA", icon=":material/compress:"),
    st.Page("experiments/evaluation_metrics.py", title="ROC & PR Curves", icon=":material/analytics:"),
]

page = st.navigation({
    "ML Playground": [home, arena],
    "Supervised": supervised,
    "Unsupervised & Evaluation": unsupervised_eval,
})

solved = len(get_completed_challenges() & set(CHALLENGE_KEYS))
st.sidebar.progress(solved / len(CHALLENGE_KEYS), text=f"Challenges solved: {solved} / {len(CHALLENGE_KEYS)}")
page.run()
