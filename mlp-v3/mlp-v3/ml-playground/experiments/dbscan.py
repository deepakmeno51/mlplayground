import numpy as np
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

from utils.data import make_cluster_data
from utils.plots import COLOURS, INK, line_chart, style
from utils.ui import mark_challenge_complete, show_code_expander

st.title("DBSCAN vs. K-Means")
st.markdown(
    "K-Means forces every point into a round cluster. **DBSCAN** groups dense neighbourhoods instead, "
    "so it can trace curved shapes like *Moons* and label isolated outliers as **noise**."
)
st.session_state.setdefault("db_sample", 0)

controls, results = st.columns([1, 2.6], gap="large")
with controls:
    st.markdown("#### DBSCAN")
    eps = st.slider("Neighbourhood radius (eps)", 0.08, 1.2, 0.30, 0.02,
                    help="Maximum distance between two points to be considered neighbours.")
    min_samples = st.slider("Minimum points (min_samples)", 2, 20, 5,
                            help="Minimum neighbours inside radius eps for a point to be a core point.")
    st.markdown("#### K-Means comparison")
    km_k = st.slider("K-Means clusters (k)", 2, 6, 2)
    st.markdown("#### The data")
    kind = st.selectbox("Shape", ["Moons", "Moons + outliers", "Circles", "Three groups", "Stretched groups"])
    n_points = st.slider("Number of points", 80, 400, 220, 20)
    if st.button("New sample", icon=":material/refresh:"):
        st.session_state.db_sample += 1
    st.caption("Synthetic standardised data.")

points = make_cluster_data(kind, n_points, st.session_state.db_sample)
db = DBSCAN(eps=eps, min_samples=min_samples).fit(points)
db_labels = db.labels_
unique_clusters = [c for c in sorted(set(db_labels)) if c != -1]
n_clusters = len(unique_clusters)
n_noise = int(np.sum(db_labels == -1))
noise_pct = n_noise / len(points)

km = KMeans(n_clusters=km_k, init="k-means++", n_init=10, random_state=0).fit(points)

non_noise_mask = db_labels != -1
if n_clusters >= 2 and np.sum(non_noise_mask) > n_clusters:
    db_sil = f"{silhouette_score(points[non_noise_mask], db_labels[non_noise_mask]):.2f}"
else:
    db_sil = "n/a"

# k-distance plot for picking eps
nn = NearestNeighbors(n_neighbors=min_samples).fit(points)
k_dists = np.sort(nn.kneighbors(points)[0][:, -1])

with results:
    first, second, third = st.columns(3)
    first.metric("DBSCAN clusters found", n_clusters, border=True)
    second.metric("Noise points", f"{n_noise} ({noise_pct:.0%})", border=True,
                  help="Points not reachable from any dense core point (label = -1).")
    third.metric("Silhouette (non-noise)", db_sil, border=True,
                 help="Measures cluster cohesion vs separation from -1 to +1.")

    if kind in ("Moons", "Circles") and n_clusters == 2 and noise_pct <= 0.05:
        mark_challenge_complete("dbscan")
        st.success(
            f"Challenge complete: DBSCAN cleanly separated {kind} into 2 clusters with ≤5% noise!",
            icon=":material/check_circle:",
        )
    elif kind == "Moons + outliers" and n_clusters == 2 and n_noise >= 5:
        mark_challenge_complete("dbscan")
        st.success(
            "Challenge complete: DBSCAN found the 2 moons AND isolated the background outliers as noise!",
            icon=":material/check_circle:",
        )
    else:
        st.info(
            "Challenge: tune eps and min_samples to separate Moons or Circles into 2 clean clusters (≤5% noise).",
            icon=":material/flag:",
        )

    left, right = st.columns(2)
    with left:
        st.markdown("**DBSCAN** (density-based)")
        fig_db = go.Figure()
        for idx, cid in enumerate(unique_clusters):
            chosen = points[db_labels == cid]
            fig_db.add_scatter(
                x=chosen[:, 0], y=chosen[:, 1], mode="markers", name=f"Cluster {cid + 1}",
                marker=dict(color=COLOURS[idx % len(COLOURS)], size=8, line=dict(color="white", width=1)),
            )
        if n_noise > 0:
            noise_pts = points[db_labels == -1]
            fig_db.add_scatter(
                x=noise_pts[:, 0], y=noise_pts[:, 1], mode="markers", name="Noise (-1)",
                marker=dict(color="#8b95b0", symbol="x", size=9),
            )
        st.plotly_chart(style(fig_db, height=400, xaxis_title="Feature 1",
                              yaxis=dict(title="Feature 2", scaleanchor="x")), theme=None)

    with right:
        st.markdown(f"**K-Means** (k = {km_k})")
        fig_km = go.Figure()
        for cid in range(km_k):
            chosen = points[km.labels_ == cid]
            fig_km.add_scatter(
                x=chosen[:, 0], y=chosen[:, 1], mode="markers", name=f"Cluster {cid + 1}",
                marker=dict(color=COLOURS[cid % len(COLOURS)], size=8, line=dict(color="white", width=1)),
            )
        centres = km.cluster_centers_
        fig_km.add_scatter(
            x=centres[:, 0], y=centres[:, 1], mode="markers", name="Centroids",
            marker=dict(symbol="x", size=13, color=INK),
        )
        st.plotly_chart(style(fig_km, height=400, xaxis_title="Feature 1",
                              yaxis=dict(title="Feature 2", scaleanchor="x")), theme=None)

    st.markdown(f"**{min_samples}-distance elbow plot**: the sharp upward knee hints at a good `eps`")
    kd_fig = line_chart(range(len(k_dists)), {f"{min_samples}th neighbour distance": k_dists},
                        "Points sorted by distance", "Distance")
    kd_fig.add_hline(y=eps, line=dict(color=INK, width=1.5, dash="dot"),
                     annotation_text=f"eps = {eps:.2f}", annotation_position="top left")
    st.plotly_chart(kd_fig, theme=None)

with st.expander("How DBSCAN differs from K-Means"):
    st.markdown(
        "A point is a **core point** if at least `min_samples` points lie within distance `eps`. "
        "Connected core points form a cluster of *arbitrary shape*; points near a core point join its cluster; "
        "all remaining points are flagged as **noise (`-1`)**. Unlike K-Means, you never specify the number of clusters $k$."
    )

show_code_expander(f"""
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

X_scaled = StandardScaler().fit_transform(X)
labels = DBSCAN(eps={eps}, min_samples={min_samples}).fit_predict(X_scaled)
print("Clusters:", len(set(labels) - {{-1}}), "Noise points:", int((labels == -1).sum()))
""")
