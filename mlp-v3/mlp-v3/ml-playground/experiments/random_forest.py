import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

from utils.plots import BLUE, INK, ORANGE, boundary_figure, line_chart, style
from utils.ui import classification_data_ex, mark_challenge_complete, show_code_expander

TREE_COUNTS = [1, 2, 5, 10, 20, 40, 60, 80, 100]

st.title("Random Forest")
st.markdown(
    "A single deep tree overfits noisy points. A Random Forest grows many trees on different "
    "random resamples of the data and averages their votes."
)

controls, results = st.columns([1, 2.6], gap="large")
with controls:
    st.markdown("#### The forest")
    n_trees = st.slider("Number of trees", 1, 100, 25)
    max_depth = st.slider("Maximum depth", 1, 12, 5)
    bootstrap = st.toggle("Bootstrap sampling", value=True,
                          help="Each tree trains on a random sample drawn with replacement.")
    bundle = classification_data_ex(allow_break_scaling=False, allow_cv=True, key_prefix="rf")

train, test = bundle["train"], bundle["test"]
feature_names = bundle["feature_names"]
use_cv = bundle["use_cv"]


def fit_forest(x_tr, y_tr, count, depth, use_boot):
    return RandomForestClassifier(
        n_estimators=count,
        max_depth=depth,
        bootstrap=use_boot,
        oob_score=use_boot and count >= 15,
        random_state=0,
    ).fit(x_tr, y_tr)


@st.cache_data
def sweep_forest(x_tr, y_tr, x_te, y_te, depth, use_boot, do_cv):
    tr_scores, te_scores, cv_means, cv_stds = [], [], [], []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for c in TREE_COUNTS:
        m = fit_forest(x_tr, y_tr, c, depth, use_boot)
        tr_scores.append(float(m.score(x_tr, y_tr)))
        te_scores.append(float(m.score(x_te, y_te)))
        if do_cv:
            sc = cross_val_score(
                RandomForestClassifier(n_estimators=c, max_depth=depth, bootstrap=use_boot, random_state=0),
                x_tr, y_tr, cv=skf,
            )
            cv_means.append(float(sc.mean()))
            cv_stds.append(float(sc.std()))
    return tr_scores, te_scores, cv_means, cv_stds


model = fit_forest(*train, n_trees, max_depth, bootstrap)
single_tree = DecisionTreeClassifier(max_depth=max_depth, random_state=0).fit(*train)

forest_test = model.score(*test)
tree_test = single_tree.score(*test)
oob_text = f"{model.oob_score_:.1%}" if getattr(model, "oob_score_", None) is not None else "n/a"

train_scores, test_scores, cv_means, cv_stds = sweep_forest(*train, *test, max_depth, bootstrap, use_cv)
best_test = max(test_scores)

with results:
    first, second, third = st.columns(3)
    first.metric(
        "Forest test accuracy",
        f"{forest_test:.1%}",
        delta=f"{forest_test - tree_test:+.1%} vs 1 tree",
        border=True,
    )
    second.metric("Single tree test accuracy", f"{tree_test:.1%}", border=True)
    third.metric("Out-of-bag score", oob_text, border=True,
                 help="Accuracy measured on the ~37% of training points left out of each tree's bootstrap sample.")

    if forest_test >= best_test and forest_test >= tree_test:
        mark_challenge_complete("random_forest")
        st.success(
            "Challenge complete: the forest matches the highest test accuracy across tree counts.",
            icon=":material/check_circle:",
        )
    else:
        st.info(
            "Challenge: tune the number of trees and depth to match the peak test accuracy.",
            icon=":material/flag:",
        )

    st.plotly_chart(boundary_figure(model, train, test, probability=True, feature_names=feature_names), theme=None)

    left, right = st.columns(2)
    with left:
        st.markdown("**Accuracy as trees are added**")
        series = {"Forest (train)": train_scores, "5-fold CV": cv_means} if use_cv else {"Forest (train)": train_scores, "Forest (test)": test_scores}
        bands = {"5-fold CV": (cv_means, cv_stds)} if use_cv else None
        curve_fig = line_chart(TREE_COUNTS, series, "Number of trees", "Accuracy", mark=n_trees, bands=bands)
        curve_fig.add_hline(y=tree_test, line=dict(color=INK, width=1, dash="dash"),
                            annotation_text="Single tree (test)", annotation_position="bottom right")
        st.plotly_chart(curve_fig, theme=None)
    with right:
        st.markdown("**Individual trees vs the forest** (test accuracy)")
        tree_accs = [est.score(*test) for est in model.estimators_]
        bar_fig = go.Figure()
        bar_fig.add_histogram(x=tree_accs, nbinsx=12, name="Individual trees",
                              marker=dict(color=BLUE, line=dict(color="white", width=1)))
        bar_fig.add_vline(x=forest_test, line=dict(color=ORANGE, width=2.5),
                          annotation_text=f"Forest ({forest_test:.1%})", annotation_position="top left")
        st.plotly_chart(
            style(bar_fig, height=280, xaxis_title="Test accuracy", yaxis_title="Trees", showlegend=False),
            theme=None,
        )

with st.expander("Why averaging trees works"):
    st.markdown(
        "Each tree in a Random Forest sees a slightly different **bootstrap sample** (drawn with replacement) "
        "and chooses each split from a random subset of features. Individual trees are noisy and make different "
        "mistakes; when their predicted probabilities are averaged, those independent errors cancel out, "
        "lowering variance without increasing bias."
    )
    st.latex(r"\hat P(y=1 \mid x) = \frac{1}{T}\sum_{t=1}^{T} \hat P_t(y=1 \mid x)")

show_code_expander(f"""
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators={n_trees},
    max_depth={max_depth},
    bootstrap={bootstrap},
    oob_score={bootstrap and n_trees >= 15},
    random_state=0,
)
model.fit(X_train, y_train)
print("Test accuracy:", f"{{model.score(X_test, y_test):.1%}}")
""")
