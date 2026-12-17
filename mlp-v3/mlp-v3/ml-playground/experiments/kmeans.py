import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans

from utils.data import make_cluster_data
from utils.plots import COLOURS, INK, line_chart, style
from utils.ui import mark_challenge_complete, show_code_expander

st.title("K-Means")
st.markdown(
    "No labels this time. K-Means repeats two steps: assign each point to its nearest centroid, "
    "then move each centroid to the average of its points. Hit **Play** to watch it converge."
)
st.session_state.setdefault("cluster_sample", 0)
st.session_state.setdefault("start", 0)
st.session_state.setdefault("km_playing", False)
st.session_state.setdefault("km_step", 1)

controls, results = st.columns([1, 2.6], gap="large")
with controls:
    st.markdown("#### The algorithm")
    k = st.slider("Number of clusters (k)", 1, 8, 3)
    init = st.radio("Initialisation", ["k-means++", "random"],
                    help="k-means++ tends to spread the starting centroids out; random picks any points.")
    if st.button("New starting centroids", icon=":material/casino:"):
        st.session_state.start += 1
        st.session_state.km_step = 1
    st.markdown("#### The data")
    kind = st.selectbox("Shape", ["Three groups", "Overlapping groups", "Stretched groups", "Moons"])
    n_points = st.slider("Number of points", 60, 500, 200, 20)
    if st.button("New sample", icon=":material/refresh:"):
        st.session_state.cluster_sample += 1
        st.session_state.km_step = 1
    st.caption("Synthetic data.")

points = make_cluster_data(kind, n_points, st.session_state.cluster_sample)


def fit_km(clusters, **options):
    options.setdefault("init", init)
    options.setdefault("random_state", st.session_state.start)
    return KMeans(n_clusters=clusters, **options).fit(points)


@st.cache_data
def elbow_references(pts):
    return [float(KMeans(n_clusters=n, init="k-means++", n_init=10, random_state=0).fit(pts).inertia_) for n in range(1, 9)]


total = max(1, int(fit_km(k, n_init=1).n_iter_))
references = elbow_references(points)
if st.session_state.km_step > total:
    st.session_state.km_step = total

with results:
    @st.fragment(run_every=0.35 if st.session_state.km_playing else None)
    def km_player():
        if st.session_state.km_playing:
            if st.session_state.km_step < total:
                st.session_state.km_step += 1
            else:
                st.session_state.km_playing = False
                st.rerun()

        b1, b2, b3 = st.columns([1, 1, 3], vertical_alignment="bottom")
        if b1.button("Pause" if st.session_state.km_playing else "Play",
                     icon=":material/pause:" if st.session_state.km_playing else ":material/play_arrow:",
                     key="km_play_btn"):
            if not st.session_state.km_playing and st.session_state.km_step >= total:
                st.session_state.km_step = 1
            st.session_state.km_playing = not st.session_state.km_playing
            st.rerun()
        if b2.button("Reset", icon=":material/replay:", key="km_reset_btn"):
            st.session_state.km_playing = False
            st.session_state.km_step = 1
            st.rerun()
        step = b3.slider("Stop after iteration", 1, total, key="km_step") if total > 1 else 1

        model = fit_km(k, n_init=1, max_iter=step)

        first, second, third = st.columns(3)
        first.metric("Inertia", f"{model.inertia_:.1f}", border=True,
                     help="Sum of squared distances from each point to its centroid. Lower is tighter.")
        second.metric("Best of 10 starts", f"{references[k - 1]:.1f}", border=True)
        third.metric("Iterations to converge", f"{step} / {total}", border=True)
        if model.inertia_ <= references[k - 1] * 1.01:
            mark_challenge_complete("kmeans")
            st.success("This start reached a result within 1% of the best of 10.", icon=":material/check_circle:")
        else:
            st.info("Challenge: match the best of 10. Play to convergence, or try new starting centroids.",
                    icon=":material/flag:")

        figure = go.Figure()
        for cluster in range(k):
            chosen = points[model.labels_ == cluster]
            figure.add_scatter(x=chosen[:, 0], y=chosen[:, 1], mode="markers", name=f"Cluster {cluster + 1}",
                               marker=dict(color=COLOURS[cluster], size=8, line=dict(color="white", width=1)))
        centres = model.cluster_centers_
        figure.add_scatter(x=centres[:, 0], y=centres[:, 1], mode="markers+text", name="Centroids",
                           text=[str(i + 1) for i in range(k)], textposition="top center",
                           textfont=dict(size=16, color=INK),
                           marker=dict(symbol="x", size=14, color=INK))
        st.plotly_chart(style(figure, height=460, xaxis_title="Feature 1",
                              yaxis=dict(title="Feature 2", scaleanchor="x")), theme=None)

        st.markdown("**Elbow chart**: inertia for each k (best of 10 k-means++ starts)")
        st.plotly_chart(line_chart(range(1, 9), {"Inertia": references}, "k", "Inertia", mark=k), theme=None)

    km_player()

with st.expander("Reading the results"):
    st.markdown("Inertia nearly always falls as k grows, so the lowest value does not pick k. Look for "
                "the *elbow*, where adding clusters stops helping much. K-Means assumes compact, roughly "
                "round groups: try **Moons** or compare it with **DBSCAN**.")

show_code_expander(f"""
from sklearn.cluster import KMeans

model = KMeans(n_clusters={k}, init="{init}", n_init=10, random_state={st.session_state.start})
labels = model.fit_predict(X)
print("Inertia:", round(float(model.inertia_), 2), "Iterations:", model.n_iter_)
""")
