import warnings

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score

from utils.plots import COLOURS, INK, boundary_figure, style
from utils.ui import classification_data_ex, mark_challenge_complete, show_code_expander

THRESHOLDS = [round(t, 2) for t in np.arange(0.05, 0.96, 0.05)]

st.title("Logistic Regression")
st.markdown("It computes a weighted score for each point and squashes it into a probability between "
            "0 and 1. A threshold then turns that probability into a class.")

controls, results = st.columns([1, 2.6], gap="large")
with controls:
    st.markdown("#### The model")
    strength = st.select_slider("Regularisation strength", [0.001, 0.01, 0.1, 1, 10, 100, 1000], value=1,
                                help="Higher values pull the weights towards zero.")
    bundle = classification_data_ex(allow_break_scaling=False, allow_cv=False, key_prefix="logreg")

train, test = bundle["train"], bundle["test"]
feature_names = bundle["feature_names"]

warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)
model = LogisticRegression(C=1 / strength).fit(*train)
probabilities = model.predict_proba(test[0])[:, 1]
scores = model.decision_function(test[0])


def evaluate(cut):
    predicted = (probabilities >= cut).astype(int)
    return (
        predicted,
        precision_score(test[1], predicted, zero_division=0),
        recall_score(test[1], predicted, zero_division=0),
    )


target = max((p for _, p, r in map(evaluate, THRESHOLDS) if r >= 0.95), default=None)

with results:
    @st.fragment
    def threshold_panel():
        threshold = st.select_slider("Threshold", THRESHOLDS, value=0.5)
        predicted, precision, recall = evaluate(threshold)

        first, second, third = st.columns(3)
        first.metric("Test accuracy", f"{np.mean(predicted == test[1]):.1%}", border=True)
        second.metric("Precision", f"{precision:.1%}" if predicted.any() else "n/a", border=True,
                      help="Of the points called class 1, the share that really are.")
        third.metric("Recall", f"{recall:.1%}", border=True,
                     help="Of the real class 1 points, the share the model caught.")
        if target is None:
            st.info("No threshold here catches 95% of class 1. Try other settings.", icon=":material/flag:")
        elif recall >= 0.95 and precision >= target:
            mark_challenge_complete("logistic_regression")
            st.success("Challenge complete: 95% recall with the best precision available.",
                       icon=":material/check_circle:")
        else:
            st.info("Challenge: catch at least 95% of class 1 with precision as high as possible.",
                    icon=":material/flag:")
        st.plotly_chart(
            boundary_figure(model, train, test, probability=True, threshold=threshold, feature_names=feature_names),
            theme=None,
        )

        left, right = st.columns(2)
        with left:
            st.markdown("**Confusion matrix** (test set)")
            matrix = confusion_matrix(test[1], predicted, labels=[0, 1])
            figure = go.Figure(go.Heatmap(
                z=matrix, x=["Predicted 0", "Predicted 1"], y=["Actual 0", "Actual 1"],
                text=matrix, texttemplate="%{text}", textfont=dict(size=20), showscale=False,
                colorscale=[[0, "#eef4fc"], [1, "#86b3e8"]], hoverinfo="skip"))
            st.plotly_chart(style(figure, height=300, yaxis_autorange="reversed"), theme=None)
        with right:
            st.markdown("**From score to probability** (test points)")
            edge = max(4.0, float(np.abs(scores).max()) * 1.1)
            z = np.linspace(-edge, edge, 200)
            figure = go.Figure()
            figure.add_scatter(x=z, y=1 / (1 + np.exp(-np.clip(z, -500, 500))), mode="lines", name="Sigmoid",
                               line=dict(color=INK, width=2))
            for label in (0, 1):
                chosen = test[1] == label
                figure.add_scatter(x=scores[chosen], y=probabilities[chosen], mode="markers",
                                   name=f"Class {label}", marker=dict(color=COLOURS[label], size=8))
            figure.add_hline(y=threshold, line=dict(color=INK, width=1, dash="dot"))
            st.plotly_chart(style(figure, height=300, xaxis_title="Score z", yaxis_title="P(class 1)"), theme=None)

    threshold_panel()

with st.expander("The maths, with the learned weights"):
    (w1, w2), b = model.coef_[0], model.intercept_[0]
    st.latex(rf"z = {w1:.2f}\,x_1 {w2:+.2f}\,x_2 {b:+.2f} \qquad P(\text{{class 1}})=\frac{{1}}{{1+e^{{-z}}}}")
    st.markdown("Training minimises the log loss plus an L2 penalty on the two weights. Stronger "
                "regularisation shrinks the weights, which pushes probabilities towards the middle. "
                "The boundary is always a straight line, so it cannot wrap around **Circles**.")

show_code_expander(f"""
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(C={1 / strength:g}).fit(X_train, y_train)
probs = model.predict_proba(X_test)[:, 1]
preds = (probs >= 0.5).astype(int)
print("Test accuracy:", f"{{(preds == y_test).mean():.1%}}")
""")
