import numpy as np
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA

from utils.data import make_pca_data
from utils.plots import BLUE, COLOURS, GRID, INK, ORANGE, style
from utils.ui import mark_challenge_complete, show_code_expander

st.title("Principal Component Analysis (PCA)")
st.markdown(
    "PCA finds the perpendicular directions along which the data spreads out the most. "
    "Keeping only the top components compresses the data while retaining as much variance as possible."
)
st.session_state.setdefault("pca_sample", 0)

controls, results = st.columns([1, 2.6], gap="large")
with controls:
    st.markdown("#### The data")
    kind = st.selectbox(
        "Dataset",
        ["Correlated 3D cloud", "Flat pancake in 3D", "Three 3D clusters", "Noisy 6D features"],
    )
    n_points = st.slider("Number of points", 60, 400, 180, 20)
    noise = st.slider("Noise", 0.05, 1.0, 0.25, 0.05)
    break_scaling = st.toggle(
        "Break feature scaling (×100 on Feature 1)",
        value=False,
        help="Without standardising, Feature 1's variance swamps every other axis so PC1 just copies Feature 1.",
    )
    if st.button("New sample", icon=":material/refresh:"):
        st.session_state.pca_sample += 1
    st.markdown("#### Compression")
    max_dim = 6 if kind == "Noisy 6D features" else 3
    k = st.slider("Components to keep (k)", 1, max_dim, min(2, max_dim))
    show_reconstructed = st.toggle("Show reconstructed points (3D)", value=True)
    st.caption("Synthetic data. Colours are for visual tracking only—PCA never sees them.")

points, labels = make_pca_data(kind, n_points, noise, st.session_state.pca_sample)
if break_scaling:
    points = points.copy()
    points[:, 0] *= 100.0
n_features = points.shape[1]

full_pca = PCA(n_components=n_features).fit(points)
ratios = full_pca.explained_variance_ratio_
cumulative = np.cumsum(ratios)

pca = PCA(n_components=k).fit(points)
projected = pca.transform(points)
reconstructed = pca.inverse_transform(projected)
retained = float(cumulative[k - 1])
recon_mse = float(np.mean((points - reconstructed) ** 2))

min_k_90 = int(np.searchsorted(cumulative, 0.90) + 1)

with results:
    first, second, third = st.columns(3)
    first.metric("Variance retained", f"{retained:.1%}", border=True)
    second.metric("Reconstruction MSE", f"{recon_mse:.3f}", border=True,
                 help="Average squared error between the original points and their reconstruction from k components.")
    third.metric("Dimensions", f"{n_features}D → {k}D", border=True)

    if break_scaling:
        st.warning(
            f"Feature 1 is ×100 larger, so PC1 alone captures {ratios[0]:.1%} of total variance just by pointing "
            f"along Feature 1—hiding the real multi-feature structure!",
            icon=":material/warning:",
        )
    elif retained >= 0.90 and k == min_k_90:
        mark_challenge_complete("pca")
        st.success(
            f"Challenge complete: {k} component{'s' if k > 1 else ''} is the fewest needed to retain at least 90% of the variance.",
            icon=":material/check_circle:",
        )
    else:
        st.info(
            "Challenge: retain at least 90% of the variance using the fewest components possible.",
            icon=":material/flag:",
        )

    if n_features == 3:
        fig_3d = go.Figure()
        for lbl in np.unique(labels):
            mask = labels == lbl
            fig_3d.add_trace(go.Scatter3d(
                x=points[mask, 0], y=points[mask, 1], z=points[mask, 2],
                mode="markers", name=f"Group {lbl + 1}",
                marker=dict(size=4.5, color=COLOURS[int(lbl) % len(COLOURS)], opacity=0.8),
            ))
        if show_reconstructed and k < 3:
            fig_3d.add_trace(go.Scatter3d(
                x=reconstructed[:, 0], y=reconstructed[:, 1], z=reconstructed[:, 2],
                mode="markers", name=f"Reconstructed ({k}D)",
                marker=dict(size=3.5, color=INK, symbol="diamond", opacity=0.55),
            ))
        mean = full_pca.mean_
        for idx in range(3):
            vec = full_pca.components_[idx] * (2.2 * np.sqrt(full_pca.explained_variance_[idx]))
            active = idx < k
            fig_3d.add_trace(go.Scatter3d(
                x=[mean[0], mean[0] + vec[0]],
                y=[mean[1], mean[1] + vec[1]],
                z=[mean[2], mean[2] + vec[2]],
                mode="lines",
                name=f"PC{idx + 1} ({ratios[idx]:.0%})",
                line=dict(color=ORANGE if active else "#9aa4bf", width=7 if active else 3,
                          dash="solid" if active else "dot"),
            ))
        fig_3d.update_layout(
            height=450, margin=dict(l=0, r=0, t=35, b=0),
            paper_bgcolor="white", font=dict(color=INK),
            legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0),
            scene=dict(
                xaxis=dict(title="Feature 1", gridcolor=GRID, backgroundcolor="white"),
                yaxis=dict(title="Feature 2", gridcolor=GRID, backgroundcolor="white"),
                zaxis=dict(title="Feature 3", gridcolor=GRID, backgroundcolor="white"),
            ),
        )
        st.plotly_chart(fig_3d, theme=None)

    left, right = st.columns(2)
    with left:
        st.markdown("**Explained variance (scree plot)**")
        pcs = [f"PC{i + 1}" for i in range(n_features)]
        scree = go.Figure()
        scree.add_bar(x=pcs, y=ratios * 100, name="Individual %",
                      marker=dict(color=[BLUE if i < k else "#cbd3e6" for i in range(n_features)]))
        scree.add_scatter(x=pcs, y=cumulative * 100, mode="lines+markers", name="Cumulative %",
                          line=dict(color=ORANGE, width=2.5))
        scree.add_hline(y=90, line=dict(color=INK, width=1, dash="dash"),
                        annotation_text="90% target", annotation_position="bottom right")
        st.plotly_chart(
            style(scree, height=300, xaxis_title="Principal component",
                  yaxis=dict(title="Variance (%)", range=[0, 108])),
            theme=None,
        )
    with right:
        if k == 1:
            st.markdown("**1D projection onto PC1**")
            proj_fig = go.Figure()
            for lbl in np.unique(labels):
                mask = labels == lbl
                proj_fig.add_histogram(x=projected[mask, 0], name=f"Group {lbl + 1}",
                                       opacity=0.7, marker_color=COLOURS[int(lbl) % len(COLOURS)])
            st.plotly_chart(
                style(proj_fig, height=300, barmode="overlay", xaxis_title="PC1", yaxis_title="Count"),
                theme=None,
            )
        else:
            st.markdown("**2D projection (PC1 vs PC2)**")
            proj_fig = go.Figure()
            for lbl in np.unique(labels):
                mask = labels == lbl
                proj_fig.add_scatter(
                    x=projected[mask, 0], y=projected[mask, 1], mode="markers",
                    name=f"Group {lbl + 1}",
                    marker=dict(color=COLOURS[int(lbl) % len(COLOURS)], size=7,
                                line=dict(color="white", width=1)),
                )
            st.plotly_chart(
                style(proj_fig, height=300, xaxis_title=f"PC1 ({ratios[0]:.0%})",
                      yaxis=dict(title=f"PC2 ({ratios[1]:.0%})")),
                theme=None,
            )

with st.expander("How PCA finds the principal components"):
    st.markdown(
        "After centring the data matrix $X$ to mean zero, PCA finds unit vectors $v_1, v_2, \\dots$ "
        "that maximise the variance of the projections $Xv_j$ while staying mutually perpendicular:"
    )
    st.latex(r"\Sigma v_j = \lambda_j v_j, \qquad \Sigma = \frac{1}{n-1} X^\top X")
    st.markdown(
        "PCA maximises variance, so if one feature is measured in metres and another in millimetres, "
        "the larger-scale feature hijacks PC1. Always run `StandardScaler` before `PCA`."
    )

show_code_expander(f"""
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

pipe = make_pipeline(StandardScaler(), PCA(n_components={k}))
X_reduced = pipe.fit_transform(X)
print("Explained variance:", pipe.named_steps["pca"].explained_variance_ratio_.sum())
""")
