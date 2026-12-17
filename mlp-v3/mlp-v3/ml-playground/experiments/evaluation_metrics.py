import numpy as np
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from utils.data import make_imbalanced_data
from utils.plots import BLUE, INK, ORANGE, style
from utils.ui import mark_challenge_complete, show_code_expander

THRESHOLDS = [round(t, 2) for t in np.arange(0.05, 0.96, 0.05)]

st.title("Evaluation Metrics & Class Imbalance")
st.markdown(
    "When only 5–10% of examples are positive (like fraud or rare disease), predicting **always 0** "
    "gets 90–95% accuracy while catching **zero** real cases. Compare **ROC** vs **Precision-Recall** curves "
    "as you adjust imbalance and the decision threshold."
)
st.session_state.setdefault("eval_sample", 0)

controls, results = st.columns([1, 2.6], gap="large")
with controls:
    st.markdown("#### Class imbalance & data")
    pos_rate = st.slider("Positive class share", 0.05, 0.50, 0.10, 0.05,
                         help="Fraction of points belonging to Class 1 (the rare positive class).")
    separation = st.slider("Class separation", 0.4, 3.0, 1.5, 0.1)
    noise = st.slider("Scatter (noise)", 0.4, 1.6, 0.85, 0.05)
    model_name = st.radio("Classifier", ["Logistic Regression", "Random Forest"])
    if st.button("New sample", icon=":material/refresh:"):
        st.session_state.eval_sample += 1
    st.caption("Synthetic imbalanced data (400 pts, 70/30 stratified split).")

points, labels = make_imbalanced_data(400, pos_rate, separation, noise, st.session_state.eval_sample)
x_train, x_test, y_train, y_test = train_test_split(
    points, labels, test_size=0.3, stratify=labels, random_state=0
)

if model_name == "Logistic Regression":
    model = LogisticRegression().fit(x_train, y_train)
else:
    model = RandomForestClassifier(n_estimators=40, max_depth=5, random_state=0).fit(x_train, y_train)

probs = model.predict_proba(x_test)[:, 1]
auroc = float(roc_auc_score(y_test, probs))
ap = float(average_precision_score(y_test, probs))
fpr, tpr, _ = roc_curve(y_test, probs)
pr_prec, pr_rec, _ = precision_recall_curve(y_test, probs)
dummy_acc = float(np.mean(y_test == 0))

with results:
    @st.fragment
    def threshold_metrics_panel():
        threshold = st.select_slider("Decision threshold", THRESHOLDS, value=0.5)
        preds = (probs >= threshold).astype(int)

        acc = float(np.mean(preds == y_test))
        prec = float(precision_score(y_test, preds, zero_division=0))
        rec = float(recall_score(y_test, preds, zero_division=0))
        f1 = float(f1_score(y_test, preds, zero_division=0))
        tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
        cur_fpr = fp / max(fp + tn, 1)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{acc:.1%}", delta=f"Dummy: {dummy_acc:.1%}", delta_color="off", border=True)
        c2.metric("Precision", f"{prec:.1%}", border=True)
        c3.metric("Recall", f"{rec:.1%}", border=True)
        c4.metric("F1 score", f"{f1:.2f}", border=True)

        if pos_rate <= 0.15 and f1 >= 0.60:
            mark_challenge_complete("evaluation_metrics")
            st.success(
                f"Challenge complete: on an imbalanced dataset ({pos_rate:.0%} positive), you tuned the threshold to F1 = {f1:.2f}!",
                icon=":material/check_circle:",
            )
        else:
            st.info(
                "Challenge: with ≤15% positive class share, tune the threshold to reach F1 ≥ 0.60 (notice how 0.50 often under-detects the rare class).",
                icon=":material/flag:",
            )

        left, right = st.columns(2)
        with left:
            st.markdown(f"**ROC Curve** (AUROC = {auroc:.3f})")
            roc_fig = go.Figure()
            roc_fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random",
                                line=dict(color="#9aa4bf", width=1.5, dash="dash"))
            roc_fig.add_scatter(x=fpr, y=tpr, mode="lines", name="ROC",
                                line=dict(color=BLUE, width=2.5))
            roc_fig.add_scatter(x=[cur_fpr], y=[rec], mode="markers", name=f"t = {threshold:.2f}",
                                marker=dict(color=ORANGE, size=12, line=dict(color=INK, width=1.5)))
            st.plotly_chart(
                style(roc_fig, height=320, xaxis=dict(title="False Positive Rate", range=[-0.02, 1.02]),
                      yaxis=dict(title="True Positive Rate (Recall)", range=[-0.02, 1.04])),
                theme=None,
            )
        with right:
            st.markdown(f"**Precision-Recall Curve** (AP = {ap:.3f})")
            pr_fig = go.Figure()
            baseline = float(np.mean(y_test == 1))
            pr_fig.add_hline(y=baseline, line=dict(color="#9aa4bf", width=1.5, dash="dash"),
                             annotation_text=f"Baseline ({baseline:.0%})", annotation_position="bottom right")
            pr_fig.add_scatter(x=pr_rec, y=pr_prec, mode="lines", name="PR Curve",
                               line=dict(color=ORANGE, width=2.5))
            pr_fig.add_scatter(x=[rec], y=[prec], mode="markers", name=f"t = {threshold:.2f}",
                               marker=dict(color=BLUE, size=12, line=dict(color=INK, width=1.5)))
            st.plotly_chart(
                style(pr_fig, height=320, xaxis=dict(title="Recall", range=[-0.02, 1.02]),
                      yaxis=dict(title="Precision", range=[-0.02, 1.04])),
                theme=None,
            )

        st.markdown("**Confusion matrix** (test set)")
        cm = np.array([[tn, fp], [fn, tp]])
        cm_fig = go.Figure(go.Heatmap(
            z=cm, x=["Predicted 0", "Predicted 1"], y=["Actual 0", "Actual 1"],
            text=cm, texttemplate="%{text}", textfont=dict(size=20), showscale=False,
            colorscale=[[0, "#eef4fc"], [1, "#86b3e8"]], hoverinfo="skip",
        ))
        st.plotly_chart(style(cm_fig, height=240, yaxis_autorange="reversed"), theme=None)

    threshold_metrics_panel()

with st.expander("Why ROC can look optimistic when positives are rare"):
    st.markdown(
        "False Positive Rate divides false positives by *all* negatives: $\\text{FPR} = \\frac{\\text{FP}}{\\text{FP} + \\text{TN}}$. "
        "When negatives make up 95% of the dataset, even hundreds of false alarms barely budge FPR, so AUROC stays high. "
        "**Precision** ($\\frac{\\text{TP}}{\\text{TP} + \\text{FP}}$) ignores true negatives completely, so the **PR curve** "
        "exposes false-alarm pain immediately."
    )

show_code_expander(f"""
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

probs = model.predict_proba(X_test)[:, 1]
preds = (probs >= 0.30).astype(int)
print("AUROC:", round(roc_auc_score(y_test, probs), 3))
print("PR-AUC (AP):", round(average_precision_score(y_test, probs), 3))
print("F1:", round(f1_score(y_test, preds), 3))
""")
