import numpy as np
import plotly.graph_objects as go
import streamlit as st
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.svm import SVC

from utils.plots import show_chart, COLOURS, INK, line_chart, style
from utils.ui import classification_data_ex, mark_challenge_complete, show_code_expander

C_VALUES = [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 100.0]
GAMMA_VALUES = [0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]

st.title("Support Vector Machines (SVM)")
st.markdown(
    "An SVM searches for the boundary with the **widest margin** between classes. "
    "Only the points on or inside that margin—the *support vectors*—hold the boundary in place."
)

controls, results = st.columns([1, 2.6], gap="large")
st.session_state.setdefault("svm_kernel", "rbf")
st.session_state.setdefault("svm_c", 1.0)
st.session_state.setdefault("svm_gamma", 1.0)


def _set_svm_preset(kern, c_val, g_val):
    st.session_state["svm_kernel"] = kern
    st.session_state["svm_c"] = c_val
    st.session_state["svm_gamma"] = g_val
    st.session_state["svm_break_scaling"] = False


with controls:
    st.markdown("#### Quick presets")
    p1, p2, p3 = st.columns(3)
    p1.button("Linear", on_click=_set_svm_preset, args=("linear", 1.0, 1.0), use_container_width=True)
    p2.button("RBF sweet", on_click=_set_svm_preset, args=("rbf", 1.0, 1.0), use_container_width=True)
    p3.button("Overfit", on_click=_set_svm_preset, args=("rbf", 100.0, 10.0), use_container_width=True)
    st.markdown("#### The model")
    kernel = st.radio("Kernel", ["rbf", "linear", "poly"], key="svm_kernel",
                      help="Linear draws a straight boundary; RBF and Poly bend it in higher dimensions.")
    c_value = st.select_slider(
        "C (margin strictness)",
        C_VALUES,
        key="svm_c",
        help="Small C allows a wider, softer margin; large C penalises every misclassified point.",
    )
    gamma = "scale"
    degree = 3
    if kernel == "rbf":
        gamma = st.select_slider(
            "Gamma (reach)",
            GAMMA_VALUES,
            key="svm_gamma",
            help="Higher gamma makes each training point influence a tighter neighbourhood.",
        )
    elif kernel == "poly":
        degree = st.slider("Polynomial degree", 2, 5, 3)
    bundle = classification_data_ex(allow_break_scaling=True, allow_cv=True, key_prefix="svm")

train, test = bundle["train"], bundle["test"]
feature_names = bundle["feature_names"]
broken_scaling = bundle["broken_scaling"]
use_cv = bundle["use_cv"]


@st.cache_data
def sweep_svm_c(x_tr, y_tr, x_te, y_te, kern, gam, deg, do_cv):
    tr_scores, te_scores, cv_means, cv_stds = [], [], [], []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for c in C_VALUES:
        m = SVC(kernel=kern, C=c, gamma=gam, degree=deg, random_state=0).fit(x_tr, y_tr)
        tr_scores.append(float(m.score(x_tr, y_tr)))
        te_scores.append(float(m.score(x_te, y_te)))
        if do_cv:
            sc = cross_val_score(
                SVC(kernel=kern, C=c, gamma=gam, degree=deg, random_state=0),
                x_tr, y_tr, cv=skf,
            )
            cv_means.append(float(sc.mean()))
            cv_stds.append(float(sc.std()))
    return tr_scores, te_scores, cv_means, cv_stds


model = SVC(kernel=kernel, C=c_value, gamma=gamma, degree=degree, random_state=0).fit(*train)
train_acc = model.score(*train)
test_acc = model.score(*test)
n_sv = int(len(model.support_vectors_))

train_scores, test_scores, cv_means, cv_stds = sweep_svm_c(*train, *test, kernel, gamma, degree, use_cv)
best_test = max(test_scores)

# Precompute decision grid once per model fit
everything = np.vstack([train[0], test[0]])
span = np.maximum(everything.max(axis=0) - everything.min(axis=0), 1e-3)
pad = np.maximum(0.4, 0.12 * span)
low, high = everything.min(axis=0) - pad, everything.max(axis=0) + pad
xs, ys = np.linspace(low[0], high[0], 160), np.linspace(low[1], high[1], 160)
xx, yy = np.meshgrid(xs, ys)
grid = np.c_[xx.ravel(), yy.ravel()]
decision = model.decision_function(grid).reshape(len(ys), len(xs))
shaded = 1.0 / (1.0 + np.exp(-np.clip(decision, -10, 10)))

with results:
    first, second, third = st.columns(3)
    first.metric("Training accuracy", f"{train_acc:.1%}", border=True)
    second.metric("Test accuracy", f"{test_acc:.1%}", border=True)
    third.metric("Support vectors", f"{n_sv} ({n_sv / len(train[1]):.0%})", border=True,
                 help="Training points that lie on or inside the margin and define the boundary.")

    if broken_scaling:
        st.warning(
            "Feature 1 is ×100 larger than Feature 2—watch how the RBF kernel or margin distorts "
            "without StandardScaler!",
            icon=":material/warning:",
        )
    elif test_acc >= best_test - 1e-9:
        mark_challenge_complete("svm")
        st.success(
            "Challenge complete: you matched the highest test accuracy across C for this kernel.",
            icon=":material/check_circle:",
        )
    else:
        st.info(
            "Challenge: choose a kernel and C that reach the highest test accuracy.",
            icon=":material/flag:",
        )

    @st.fragment
    def svm_boundary_panel():
        show_margin = st.toggle("Show margin (±1) & support vectors", value=True)
        figure = go.Figure()
        figure.add_heatmap(
            x=xs, y=ys, z=shaded, zmin=0, zmax=1, hoverinfo="skip",
            colorscale=[[0, "#bcd5f2"], [0.5, "#ffffff"], [1, "#f9cdb9"]],
            showscale=False,
        )
        figure.add_contour(
            x=xs, y=ys, z=decision, showscale=False, hoverinfo="skip",
            name="Decision boundary",
            contours=dict(start=0, end=0, size=1, coloring="none"),
            line=dict(color=INK, width=2.2),
        )
        if show_margin:
            for level in (-1.0, 1.0):
                figure.add_contour(
                    x=xs, y=ys, z=decision, showscale=False, hoverinfo="skip",
                    contours=dict(start=level, end=level, size=1, coloring="none"),
                    line=dict(color=INK, width=1.2, dash="dash"),
                )
        for points, labels, part, symbol in [(*train, "train", "circle"), (*test, "test", "diamond")]:
            for label in (0, 1):
                chosen = points[labels == label]
                figure.add_scatter(
                    x=chosen[:, 0], y=chosen[:, 1], mode="markers",
                    name=f"Class {label} ({part})",
                    marker=dict(color=COLOURS[label], symbol=symbol, size=8,
                                line=dict(color="white" if part == "train" else INK, width=1)),
                )
        if show_margin:
            sv = model.support_vectors_
            figure.add_scatter(
                x=sv[:, 0], y=sv[:, 1], mode="markers", name="Support vectors",
                marker=dict(symbol="circle-open", size=14, color=INK, line=dict(width=1.8, color=INK)),
                hoverinfo="skip",
            )
        show_chart(
            style(figure, height=460, xaxis=dict(title=feature_names[0], range=[low[0], high[0]]),
                  yaxis=dict(title=feature_names[1], range=[low[1], high[1]])),
            )

    svm_boundary_panel()

    st.markdown("**Accuracy across C** (log scale)")
    series = {"Training": train_scores, "5-fold CV": cv_means} if use_cv else {"Training": train_scores, "Test": test_scores}
    bands = {"5-fold CV": (cv_means, cv_stds)} if use_cv else None
    show_chart(
        line_chart(C_VALUES, series, "C", "Accuracy", mark=c_value, log_x=True, bands=bands),
    )

with st.expander("Margins, support vectors, and the kernel trick"):
    st.markdown(
        "A linear soft-margin SVM balances maximising the margin width $2/\\|w\\|$ against "
        "penalising margin violations $\\xi_i$:"
    )
    st.latex(r"\min_{w, b, \xi} \;\frac{1}{2}\|w\|^2 + C \sum_{i=1}^n \xi_i \quad \text{subject to } y_i(w^\top x_i + b) \ge 1 - \xi_i,\; \xi_i \ge 0")
    st.markdown(
        "The dashed lines mark $f(x) = \\pm 1$ (the margin edges). Circled points are **support vectors**. "
        "Because SVMs rely on dot products and squared distances, always wrap `SVC` with `StandardScaler`."
    )

gam_str = repr(gamma)
show_code_expander(f"""
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

model = make_pipeline(
    StandardScaler(),
    SVC(kernel="{kernel}", C={c_value}, gamma={gam_str}, degree={degree}, random_state=0),
)
model.fit(X_train, y_train)
print("Test accuracy:", f"{{model.score(X_test, y_test):.1%}}")
""")
