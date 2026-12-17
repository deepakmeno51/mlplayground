import inspect

import pandas as pd
import streamlit as st

from utils.data import make_regression_data
from utils.gradient_descent import gradient_descent, largest_stable_learning_rate
from utils.metrics import best_fit_line, mean_squared_error
from utils.plots import line_chart, regression_figure
from utils.ui import mark_challenge_complete, show_code_expander

st.title("Linear Regression")
st.markdown(
    "A model that *learns* a line is searching for the slope and intercept with the smallest error. "
    "Do that search by hand, inject outliers to test sensitivity, then animate gradient descent."
)

st.session_state.setdefault("seed", 0)
st.session_state.setdefault("lr_outliers", [])
st.session_state.setdefault("gd_playing", False)
st.session_state.setdefault("gd_step", 100)

with st.expander("Data settings (synthetic data & outliers)"):
    first, second = st.columns(2, gap="large")
    n_points = first.slider("Number of points", 20, 200, 60, 10)
    noise = first.slider("Noise", 0.0, 8.0, 2.0, 0.5, help="Standard deviation of the random scatter.")
    true_slope = second.slider("True slope", -3.0, 3.0, 2.0, 0.1)
    true_intercept = second.slider("True intercept", 0.0, 20.0, 5.0, 0.5)
    b1, b2, b3 = first.columns(3)
    if b1.button("New sample", icon=":material/refresh:"):
        st.session_state.seed += 1
        st.session_state.lr_outliers = []
    if b2.button("Add outlier", icon=":material/add_circle:",
                 help="Drops an extreme point at x=9.5 to show how squared error pulls the OLS line."):
        st.session_state.lr_outliers.append((9.5, true_intercept - 12.0))
    if b3.button("Clear outliers", disabled=not st.session_state.lr_outliers):
        st.session_state.lr_outliers = []
    reveal = second.toggle("Reveal the true line")

base_data = make_regression_data(n_points, true_slope, true_intercept, noise, st.session_state.seed)
if st.session_state.lr_outliers:
    out_df = pd.DataFrame(st.session_state.lr_outliers, columns=["x", "y"])
    data = pd.concat([base_data, out_df], ignore_index=True)
else:
    data = base_data

x, y = data["x"], data["y"]
best_m, best_b = best_fit_line(x, y)
lowest_mse = mean_squared_error(x, y, best_m, best_b)
true_line = (true_slope, true_intercept) if reveal else None

by_hand, automatic = st.tabs(["1. Fit by hand", "2. Gradient descent"])

with by_hand:
    controls, results = st.columns([1, 2.6], gap="large")
    with controls:
        slope = st.slider("Slope", -5.0, 5.0, 0.0, 0.1)
        intercept = st.slider("Intercept", -10.0, 30.0, 10.0, 0.1)
        show_errors = st.toggle("Show errors", value=True)
        if st.session_state.lr_outliers:
            st.caption(f"Active outliers: {len(st.session_state.lr_outliers)}. Notice how the best-fit MSE jumps.")
    your_mse = mean_squared_error(x, y, slope, intercept)
    with results:
        left, middle, right = st.columns(3)
        left.metric("Your MSE", f"{your_mse:.2f}", border=True)
        middle.metric("Lowest possible MSE", f"{lowest_mse:.2f}", border=True,
                      help="The best any straight line can do on these points (least squares).")
        right.metric("Still to gain", f"{your_mse - lowest_mse:.2f}", border=True)
        if your_mse <= lowest_mse * 1.05 + 0.05:
            mark_challenge_complete("linear_regression")
            st.success("You are within touching distance of the best line.", icon=":material/check_circle:")
        else:
            st.info("Move the slope and intercept to bring your MSE down.", icon=":material/tune:")
        st.plotly_chart(
            regression_figure(base_data, slope, intercept, true_line, show_errors,
                              outliers=st.session_state.lr_outliers),
            theme=None,
        )

with automatic:
    controls, results = st.columns([1, 2.6], gap="large")
    with controls:
        learning_rate = st.select_slider(
            "Learning rate", [0.0005, 0.001, 0.003, 0.01, 0.02, 0.025, 0.028, 0.03, 0.035],
            value=0.01, help="How big a step to take downhill.")
        iterations = st.slider("Iterations", 1, 2000, 100)
    history = gradient_descent(x, y, learning_rate, iterations)
    max_step = len(history) - 1
    if st.session_state.gd_step > max_step:
        st.session_state.gd_step = max_step

    @st.fragment(run_every=0.2 if st.session_state.gd_playing else None)
    def gd_player():
        if st.session_state.gd_playing:
            stride = max(1, max_step // 40)
            if st.session_state.gd_step < max_step:
                st.session_state.gd_step = min(max_step, st.session_state.gd_step + stride)
            else:
                st.session_state.gd_playing = False
                st.rerun()

        p_col, r_col = st.columns([1, 2.6], gap="large")
        with p_col:
            c1, c2 = st.columns(2)
            if c1.button("Pause" if st.session_state.gd_playing else "Play",
                         icon=":material/pause:" if st.session_state.gd_playing else ":material/play_arrow:",
                         key="gd_play_btn"):
                if not st.session_state.gd_playing and st.session_state.gd_step >= max_step:
                    st.session_state.gd_step = 0
                st.session_state.gd_playing = not st.session_state.gd_playing
                st.rerun()
            if c2.button("Reset", icon=":material/replay:", key="gd_reset_btn"):
                st.session_state.gd_playing = False
                st.session_state.gd_step = 0
                st.rerun()
            step = st.slider("Show the model after iteration", 0, max_step,
                             key="gd_step") if max_step > 0 else 0
        model = history.iloc[step]

        with r_col:
            first, second, third, fourth = st.columns(4)
            first.metric("MSE", f"{model.mse:.3g}", border=True)
            second.metric("Lowest possible", f"{lowest_mse:.2f}", border=True)
            third.metric("Slope", f"{model.slope:.3g}", border=True)
            fourth.metric("Intercept", f"{model.intercept:.3g}", border=True)

            limit = largest_stable_learning_rate(x)
            if learning_rate > limit:
                st.error(f"Diverging: each step overshoots further. For this data the learning rate "
                         f"must stay below {limit:.4f}.", icon=":material/warning:")
            elif model.mse <= lowest_mse * 1.01 + 0.01:
                mark_challenge_complete("linear_regression")
                st.success("Converged: within 1% of the best line.", icon=":material/check_circle:")
            else:
                st.info("Still on the way down. Press Play, or try more iterations or a larger learning rate.",
                        icon=":material/trending_down:")

            st.plotly_chart(
                regression_figure(base_data, model.slope, model.intercept, true_line,
                                  name="Model's line", outliers=st.session_state.lr_outliers),
                theme=None,
            )
            st.markdown("**Loss curve**: MSE after each iteration (log scale)")
            st.plotly_chart(line_chart(history.index, {"MSE": history.mse}, "Iteration", "MSE",
                                       mark=step, log_y=True), theme=None)

    gd_player()

with st.expander("How gradient descent works"):
    st.markdown("The gradient says which way the MSE rises fastest, so we step the opposite way:")
    st.latex(r"\frac{\partial\,\text{MSE}}{\partial m}=\frac{2}{n}\sum (\hat y_i-y_i)\,x_i \qquad "
             r"\frac{\partial\,\text{MSE}}{\partial b}=\frac{2}{n}\sum (\hat y_i-y_i)")
    st.markdown("The intercept usually settles more slowly than the slope here, because every x is "
                "positive, so changing one partly undoes the other. This is the code that just ran:")
    st.code(inspect.getsource(gradient_descent), language="python")

with st.expander("The data"):
    st.markdown(f"`y = {true_slope} * x + {true_intercept} + noise`, where the noise is random with "
                f"standard deviation {noise}. So even the best line has some error.")
    st.dataframe(data, height=220, hide_index=True)
    st.download_button("Download CSV", data.to_csv(index=False), "regression.csv", "text/csv")

show_code_expander(f"""
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

rng = np.random.default_rng({st.session_state.seed})
x = rng.uniform(0, 10, {n_points})
y = {true_slope} * x + {true_intercept} + {noise} * rng.standard_normal({n_points})

model = LinearRegression().fit(x[:, None], y)
print("Slope:", round(float(model.coef_[0]), 3), "Intercept:", round(float(model.intercept_), 3))
print("MSE:", round(float(mean_squared_error(y, model.predict(x[:, None]))), 3))
""")
