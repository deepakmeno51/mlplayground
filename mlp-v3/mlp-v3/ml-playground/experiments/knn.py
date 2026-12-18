import streamlit as st
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier

from utils.plots import show_chart, INK, boundary_figure, line_chart
from utils.ui import classification_data_ex, mark_challenge_complete, show_code_expander

NEIGHBOURS = list(range(1, 31))

st.title("K-Nearest Neighbours")
st.markdown(
    "KNN builds no formula. To classify a new point, it finds the *k* closest training points "
    "and lets them vote. Try **Break feature scaling** to see why distance-based models need standardisation."
)

controls, results = st.columns([1, 2.6], gap="large")
st.session_state.setdefault("knn_k", 5)


def _set_knn_preset(k_val, break_scale):
    st.session_state["knn_k"] = k_val
    st.session_state["knn_break_scaling"] = break_scale


with controls:
    st.markdown("#### Quick presets")
    p1, p2, p3 = st.columns(3)
    p1.button("Noisy k=1", on_click=_set_knn_preset, args=(1, False), use_container_width=True)
    p2.button("Balanced", on_click=_set_knn_preset, args=(7, False), use_container_width=True)
    p3.button("Break scale", on_click=_set_knn_preset, args=(5, True), use_container_width=True)
    st.markdown("#### The model")
    k = st.slider("Number of neighbours (k)", 1, 30, key="knn_k")
    metric = st.radio("Distance metric", ["euclidean", "manhattan", "chebyshev"])
    bundle = classification_data_ex(allow_break_scaling=True, allow_cv=True, key_prefix="knn")

train, test = bundle["train"], bundle["test"]
feature_names = bundle["feature_names"]
broken_scaling = bundle["broken_scaling"]
use_cv = bundle["use_cv"]


@st.cache_data
def sweep_knn(x_tr, y_tr, x_te, y_te, dist_metric, do_cv):
    tr_scores, te_scores, cv_means, cv_stds = [], [], [], []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for n in NEIGHBOURS:
        m = KNeighborsClassifier(n_neighbors=n, metric=dist_metric).fit(x_tr, y_tr)
        tr_scores.append(float(m.score(x_tr, y_tr)))
        te_scores.append(float(m.score(x_te, y_te)))
        if do_cv:
            sc = cross_val_score(KNeighborsClassifier(n_neighbors=n, metric=dist_metric), x_tr, y_tr, cv=skf)
            cv_means.append(float(sc.mean()))
            cv_stds.append(float(sc.std()))
    return tr_scores, te_scores, cv_means, cv_stds


model = KNeighborsClassifier(n_neighbors=k, metric=metric).fit(*train)
train_scores, test_scores, cv_means, cv_stds = sweep_knn(*train, *test, metric, use_cv)
test_acc = model.score(*test)

with results:
    @st.fragment
    def query_point_panel():
        x_scale = 100.0 if broken_scaling else 1.0
        q1, q2 = st.columns(2)
        new_x = q1.slider(f"Query {feature_names[0]}", -3.0 * x_scale, 3.0 * x_scale, 0.0, 0.1 * x_scale)
        new_y = q2.slider(f"Query {feature_names[1]}", -3.0, 3.0, 0.0, 0.1)

        new_point = [[new_x, new_y]]
        nearest = model.kneighbors(new_point, return_distance=False)[0]
        ones = int(train[1][nearest].sum())
        prediction = model.predict(new_point)[0]

        first, second, third = st.columns(3)
        first.metric("Test accuracy", f"{test_acc:.1%}", border=True)
        second.metric("Votes, class 0 to class 1", f"{k - ones} to {ones}", border=True)
        third.metric("Prediction", f"Class {prediction}", border=True)
        if broken_scaling:
            st.warning(
                "Feature 1 is ×100 larger than Feature 2, so distances almost ignore Feature 2 "
                "and boundaries collapse into vertical stripes.",
                icon=":material/warning:",
            )
        elif ones * 2 == k:
            st.warning("A tied vote. scikit-learn picks class 0. An odd k avoids ties with two classes.")
        elif test_acc >= max(test_scores) - 1e-9:
            mark_challenge_complete("knn")
            st.success("This k gets the best test accuracy of any from 1 to 30.", icon=":material/check_circle:")
        else:
            st.info("Challenge: find a k with the highest test accuracy.", icon=":material/flag:")

        figure = boundary_figure(model, train, test, extra_points=new_point, feature_names=feature_names)
        for neighbour in train[0][nearest]:
            figure.add_scatter(x=[new_x, neighbour[0]], y=[new_y, neighbour[1]], mode="lines",
                               line=dict(color=INK, width=1), showlegend=False, hoverinfo="skip")
        figure.add_scatter(x=[new_x], y=[new_y], mode="markers", name="New point",
                           marker=dict(symbol="star", size=18, color=INK, line=dict(color="white", width=1)))
        if not broken_scaling:
            figure.update_yaxes(scaleanchor="x")
            figure.update_xaxes(constrain="domain")
        show_chart(figure)

    query_point_panel()

    st.markdown("**Accuracy for every k**")
    series = {"Training": train_scores, "5-fold CV": cv_means} if use_cv else {"Training": train_scores, "Test": test_scores}
    bands = {"5-fold CV": (cv_means, cv_stds)} if use_cv else None
    show_chart(line_chart(NEIGHBOURS, series, "k", "Accuracy", mark=k, bands=bands))

with st.expander("What k, the metric, and scaling change"):
    st.markdown("A small k follows every point, including noisy ones. A large k smooths the boundary and "
                "can miss real detail. **euclidean** is straight-line distance, **manhattan** adds axis "
                "differences, and **chebyshev** takes only the largest axis difference. Always standardise "
                "features before KNN so one large-scale column doesn't dominate distance.")

show_code_expander(f"""
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors={k}, metric="{metric}"))
model.fit(X_train, y_train)
print("Test accuracy:", f"{{model.score(X_test, y_test):.1%}}")
""")
