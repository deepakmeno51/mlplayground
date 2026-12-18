import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from utils.plots import show_chart, boundary_figure, line_chart
from utils.ui import classification_data_ex, mark_challenge_complete, show_code_expander

DEPTHS = list(range(1, 11))

st.title("Decision Trees")
st.markdown(
    "A tree asks one yes-or-no question at a time, such as *is feature 2 at most 0.3?* "
    "Click any point on the chart below to trace its exact root-to-leaf decision path."
)

controls, results = st.columns([1, 2.6], gap="large")
st.session_state.setdefault("dt_depth", 2)


def _set_dt_preset(depth):
    st.session_state["dt_depth"] = depth


with controls:
    st.markdown("#### Quick presets")
    p1, p2, p3 = st.columns(3)
    p1.button("Underfit", on_click=_set_dt_preset, args=(1,), use_container_width=True)
    p2.button("Balanced", on_click=_set_dt_preset, args=(4,), use_container_width=True)
    p3.button("Overfit", on_click=_set_dt_preset, args=(10,), use_container_width=True)
    st.markdown("#### The tree")
    max_depth = st.slider("Maximum depth", 1, 10, key="dt_depth")
    criterion = st.radio("Split criterion", ["gini", "entropy"])
    bundle = classification_data_ex(allow_break_scaling=False, allow_cv=True, key_prefix="dt")

train, test = bundle["train"], bundle["test"]
feature_names = bundle["feature_names"]
use_cv = bundle["use_cv"]


@st.cache_data
def sweep_depths(x_tr, y_tr, x_te, y_te, crit, do_cv):
    tr_scores, te_scores, cv_means, cv_stds = [], [], [], []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for d in DEPTHS:
        m = DecisionTreeClassifier(max_depth=d, criterion=crit, random_state=0).fit(x_tr, y_tr)
        tr_scores.append(float(m.score(x_tr, y_tr)))
        te_scores.append(float(m.score(x_te, y_te)))
        if do_cv:
            sc = cross_val_score(
                DecisionTreeClassifier(max_depth=d, criterion=crit, random_state=0),
                x_tr, y_tr, cv=skf,
            )
            cv_means.append(float(sc.mean()))
            cv_stds.append(float(sc.std()))
    return tr_scores, te_scores, cv_means, cv_stds


model = DecisionTreeClassifier(max_depth=max_depth, criterion=criterion, random_state=0).fit(*train)
train_scores, test_scores, cv_means, cv_stds = sweep_depths(*train, *test, criterion, use_cv)
best = max(test_scores)
shallowest = DEPTHS[test_scores.index(best)]

with results:
    first, second, third = st.columns(3)
    first.metric("Training accuracy", f"{model.score(*train):.1%}", border=True)
    second.metric("Test accuracy", f"{model.score(*test):.1%}", border=True)
    third.metric("Leaves", model.get_n_leaves(), border=True)
    if model.score(*test) == best and max_depth == shallowest:
        mark_challenge_complete("decision_tree")
        st.success("Challenge complete: the best test accuracy with the shallowest tree.",
                   icon=":material/check_circle:")
    else:
        st.info("Challenge: find the shallowest tree with the highest test accuracy.", icon=":material/flag:")

    event = show_chart(
        boundary_figure(model, train, test, feature_names=feature_names),
        on_select="rerun",
        selection_mode="points",
        key="dt_boundary",
    )

    selected_pts = getattr(getattr(event, "selection", None), "points", None) or []
    if selected_pts:
        pt = selected_pts[0]
        qx, qy = float(pt["x"]), float(pt["y"])
        sample = np.array([[qx, qy]])
        node_indicator = model.decision_path(sample)
        leaf_id = model.apply(sample)[0]
        tree_ = model.tree_
        steps = []
        for node_id in node_indicator.indices[node_indicator.indptr[0]:node_indicator.indptr[1]]:
            if node_id == leaf_id:
                pred_cls = int(model.predict(sample)[0])
                proba = model.predict_proba(sample)[0][pred_cls]
                steps.append(f"**Leaf #{node_id}** → Predict **Class {pred_cls}** (confidence {proba:.0%})")
            else:
                feat_idx = tree_.feature[node_id]
                thresh = tree_.threshold[node_id]
                val = sample[0, feat_idx]
                op = "≤" if val <= thresh else ">"
                steps.append(f"`{feature_names[feat_idx]}` = {val:.2f} {op} {thresh:.2f}")
        st.info("**Selected point decision path:** " + " → ".join(steps), icon=":material/account_tree:")
    else:
        st.caption("Tip: click any circle or diamond in the chart above to inspect its exact decision path.")

    st.markdown("**Accuracy at every depth**: a widening gap between the lines is overfitting")
    series = {"Training": train_scores, "5-fold CV": cv_means} if use_cv else {"Training": train_scores, "Test": test_scores}
    bands = {"5-fold CV": (cv_means, cv_stds)} if use_cv else None
    show_chart(
        line_chart(DEPTHS, series, "Maximum depth", "Accuracy", mark=max_depth, bands=bands),
    )

st.subheader("The tree itself", anchor=False)
figure, axis = plt.subplots(figsize=(14, 6))
nodes = plot_tree(model, max_depth=3, feature_names=feature_names, class_names=["0", "1"],
                  rounded=True, fontsize=8, ax=axis)
for node in nodes:
    box = node.get_bbox_patch()
    if box and "class = " in node.get_text():
        box.set_facecolor("#bcd5f2" if node.get_text().endswith("class = 0") else "#f9cdb9")
st.pyplot(figure)
plt.close(figure)
if model.get_depth() > 3:
    st.caption("Only the top levels are drawn. The full tree is below as text.")

with st.expander("Full tree as text"):
    st.code(export_text(model, feature_names=feature_names), language=None)

with st.expander("How the tree chooses its questions"):
    st.markdown("At each node, scikit-learn looks for the feature and threshold whose two resulting "
                "groups are the least mixed. It does this one node at a time and never revisits a split.")
    st.latex(r"\text{Gini}=1-\sum_k p_k^2 \qquad \text{Entropy}=-\sum_k p_k\log_2 p_k")
    st.markdown("$p_k$ is the fraction of the node's points that belong to class $k$. Both are zero "
                "when a node holds a single class. Toggle **Use 5-fold cross-validation** to choose depth "
                "without peeking at the held-out test set.")

show_code_expander(f"""
from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier(max_depth={max_depth}, criterion="{criterion}", random_state=0)
model.fit(X_train, y_train)
print("Test accuracy:", f"{{model.score(X_test, y_test):.1%}}")
""")
