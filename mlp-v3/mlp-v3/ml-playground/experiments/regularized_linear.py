import warnings

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from utils.data import make_polynomial_data
from utils.plots import show_chart, BLUE, INK, ORANGE, line_chart, style
from utils.ui import mark_challenge_complete, show_code_expander

ALPHAS = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0]

st.title("Regularized Linear Models (Ridge & Lasso)")
st.markdown(
    "A flexible polynomial can bend through every noisy training point and fail on new data. "
    "Regularisation penalises large weights: **Ridge (L2)** shrinks them smoothly; "
    "**Lasso (L1)** can zero them out completely."
)
st.session_state.setdefault("reg_sample", 0)

controls, results = st.columns([1, 2.6], gap="large")
st.session_state.setdefault("reg_penalty", "Ridge (L2)")
st.session_state.setdefault("reg_alpha", 0.1)
st.session_state.setdefault("reg_degree", 9)


def _set_reg_preset(pen, a, deg):
    st.session_state["reg_penalty"] = pen
    st.session_state["reg_alpha"] = a
    st.session_state["reg_degree"] = deg


with controls:
    st.markdown("#### Quick presets")
    p1, p2, p3 = st.columns(3)
    p1.button("OLS wiggle", on_click=_set_reg_preset, args=("None (OLS)", 0.1, 11), use_container_width=True)
    p2.button("Smooth L2", on_click=_set_reg_preset, args=("Ridge (L2)", 1.0, 11), use_container_width=True)
    p3.button("Sparse L1", on_click=_set_reg_preset, args=("Lasso (L1)", 0.1, 11), use_container_width=True)
    st.markdown("#### The model")
    penalty = st.radio("Regularisation", ["Ridge (L2)", "Lasso (L1)", "None (OLS)"], key="reg_penalty")
    alpha = st.select_slider(
        "Regularisation strength (α)",
        ALPHAS,
        key="reg_alpha",
        help="Larger α penalises weight size more strongly (ignored for OLS).",
    )
    degree = st.slider("Polynomial degree", 1, 12, key="reg_degree")
    break_scaling = st.toggle(
        "Break feature scaling (skip StandardScaler)",
        value=False,
        help="Without scaling, x^9 is orders of magnitude larger than x, distorting the penalty.",
    )
    use_cv = st.toggle(
        "Use 5-fold cross-validation",
        value=False,
        help="Plot 5-fold CV MSE (mean ± 1 std) on the training set instead of tuning directly on test.",
    )
    st.markdown("#### The data")
    kind = st.selectbox("True curve", ["Sine wave", "Cubic", "Line"])
    n_points = st.slider("Number of points", 20, 150, 40, 10)
    noise = st.slider("Noise", 0.0, 1.5, 0.35, 0.05)
    add_outlier = st.toggle("Inject extreme outlier", value=False)
    if st.button("New sample", icon=":material/refresh:"):
        st.session_state.reg_sample += 1
    st.caption("Synthetic data: 70% training (circles), 30% test (diamonds).")


def build_model(kind_name, reg_alpha, deg, skip_scaler):
    if kind_name == "Ridge (L2)":
        estimator = Ridge(alpha=reg_alpha)
    elif kind_name == "Lasso (L1)":
        estimator = Lasso(alpha=reg_alpha, max_iter=20000)
    else:
        estimator = LinearRegression()
    steps = [("poly", PolynomialFeatures(degree=deg, include_bias=False))]
    if not skip_scaler:
        steps.append(("scale", StandardScaler()))
    steps.append(("reg", estimator))
    return Pipeline(steps)


@st.cache_data
def run_alpha_sweep(x_tr, y_tr, x_te, y_te, sweep_kind, deg, skip_scaler, do_cv):
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    train_mses, test_mses, cv_means, cv_stds, coef_paths = [], [], [], [], []
    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    for a in ALPHAS:
        m = build_model(sweep_kind, a, deg, skip_scaler).fit(x_tr[:, None], y_tr)
        train_mses.append(float(mean_squared_error(y_tr, m.predict(x_tr[:, None]))))
        test_mses.append(float(mean_squared_error(y_te, m.predict(x_te[:, None]))))
        coef_paths.append(np.asarray(m.named_steps["reg"].coef_, dtype=float).tolist())
        if do_cv:
            scores = -cross_val_score(
                build_model(sweep_kind, a, deg, skip_scaler),
                x_tr[:, None], y_tr, cv=kf, scoring="neg_mean_squared_error",
            )
            cv_means.append(float(scores.mean()))
            cv_stds.append(float(scores.std()))
    return train_mses, test_mses, cv_means, cv_stds, coef_paths


x, y, true_fn = make_polynomial_data(kind, n_points, noise, st.session_state.reg_sample)
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=0)
if add_outlier:
    x_train = np.append(x_train, 2.2)
    y_train = np.append(y_train, -3.5)

warnings.filterwarnings("ignore", category=ConvergenceWarning)
model = build_model(penalty, alpha, degree, break_scaling).fit(x_train[:, None], y_train)
ols_model = build_model("None (OLS)", 0.0, degree, break_scaling).fit(x_train[:, None], y_train)

train_mse = float(mean_squared_error(y_train, model.predict(x_train[:, None])))
test_mse = float(mean_squared_error(y_test, model.predict(x_test[:, None])))
ols_test_mse = float(mean_squared_error(y_test, ols_model.predict(x_test[:, None])))

coefs = np.asarray(model.named_steps["reg"].coef_, dtype=float)
non_zero = int(np.sum(np.abs(coefs) > 1e-4))

sweep_kind = "Ridge (L2)" if penalty == "None (OLS)" else penalty
sweep_train, sweep_test, cv_means, cv_stds, coef_paths = run_alpha_sweep(
    x_train, y_train, x_test, y_test, sweep_kind, degree, break_scaling, use_cv
)
best_test = min(sweep_test)

with results:
    first, second, third = st.columns(3)
    first.metric("Training MSE", f"{train_mse:.3f}", border=True)
    second.metric(
        "Test MSE",
        f"{test_mse:.3f}",
        delta=f"{test_mse - ols_test_mse:+.3f} vs OLS" if penalty != "None (OLS)" else None,
        delta_color="inverse",
        border=True,
    )
    third.metric("Non-zero weights", f"{non_zero} / {degree}", border=True,
                 help="Weights with |w| > 0.0001.")

    if penalty != "None (OLS)" and test_mse <= best_test * 1.05 + 1e-4:
        mark_challenge_complete("regularized_linear")
        st.success(
            "Challenge complete: you found an α within 5% of the lowest test MSE for this degree.",
            icon=":material/check_circle:",
        )
    else:
        st.info(
            "Challenge: use Ridge or Lasso to reach within 5% of the lowest test MSE across α.",
            icon=":material/flag:",
        )

    grid_x = np.linspace(-3.0, 3.0, 250)
    y_true_grid = true_fn(grid_x)
    y_pred_grid = model.predict(grid_x[:, None])
    y_all = np.concatenate([y, y_true_grid])
    pad = max(0.8, 0.25 * (y_all.max() - y_all.min()))
    y_bounds = [float(y_all.min() - pad), float(y_all.max() + pad)]

    figure = go.Figure()
    figure.add_scatter(x=grid_x, y=y_true_grid, mode="lines", name="True curve",
                       line=dict(color=INK, width=2, dash="dash"))
    if penalty != "None (OLS)":
        figure.add_scatter(x=grid_x, y=ols_model.predict(grid_x[:, None]), mode="lines",
                           name="OLS (no penalty)", line=dict(color="#9aa4bf", width=1.6, dash="dot"))
    figure.add_scatter(x=grid_x, y=y_pred_grid, mode="lines", name=penalty,
                       line=dict(color=ORANGE, width=3))
    figure.add_scatter(x=x_train, y=y_train, mode="markers", name="Training",
                       marker=dict(color=BLUE, size=8, line=dict(color="white", width=1)))
    figure.add_scatter(x=x_test, y=y_test, mode="markers", name="Test",
                       marker=dict(color=ORANGE, symbol="diamond", size=8, line=dict(color=INK, width=1)))
    show_chart(
        style(figure, height=430, xaxis=dict(title="x", range=[-3.15, 3.15]),
              yaxis=dict(title="y", range=y_bounds)),
    )

    left, right = st.columns(2)
    with left:
        st.markdown(f"**MSE across α** ({sweep_kind}, log scale)")
        mse_series = {"Training": sweep_train, "5-fold CV": cv_means} if use_cv else {"Training": sweep_train, "Test": sweep_test}
        bands = {"5-fold CV": (cv_means, cv_stds)} if use_cv else None
        show_chart(
            line_chart(ALPHAS, mse_series, "α", "MSE",
                       mark=None if penalty == "None (OLS)" else alpha,
                       log_x=True, log_y=True, bands=bands),
            )
    with right:
        st.markdown(f"**Weight paths across α** ({sweep_kind})")
        path_series = {f"x^{j + 1}": [row[j] for row in coef_paths] for j in range(degree)}
        show_chart(
            line_chart(ALPHAS, path_series, "α", "Weight",
                       mark=None if penalty == "None (OLS)" else alpha, log_x=True),
            )

with st.expander("How Ridge and Lasso shrink weights"):
    st.markdown("Both add a penalty on the weights $w_1, \\dots, w_d$ to the ordinary squared error:")
    st.latex(
        r"\text{Ridge (L2): }\frac{1}{n}\sum (y_i - \hat y_i)^2 + \alpha \sum_{j=1}^d w_j^2"
        r"\qquad"
        r"\text{Lasso (L1): }\frac{1}{n}\sum (y_i - \hat y_i)^2 + \alpha \sum_{j=1}^d |w_j|"
    )
    st.markdown(
        "Standardising polynomial features ($x, x^2, \\dots, x^d$) lets the penalty treat every term fairly. "
        "Try toggling **Break feature scaling** to see how unscaled high-degree powers distort the fit."
    )

reg_cls = "Ridge(alpha=" + str(alpha) + ")" if penalty == "Ridge (L2)" else ("Lasso(alpha=" + str(alpha) + ", max_iter=20000)" if penalty == "Lasso (L1)" else "LinearRegression()")
scaler_line = "" if break_scaling else '    ("scale", StandardScaler()),\n'
show_code_expander(f"""
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

model = Pipeline([
    ("poly", PolynomialFeatures(degree={degree}, include_bias=False)),
{scaler_line}    ("reg", {reg_cls}),
])
model.fit(X_train, y_train)
print("Test R^2:", model.score(X_test, y_test))
""")
