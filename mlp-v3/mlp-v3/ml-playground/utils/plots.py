import numpy as np
import plotly.graph_objects as go
import streamlit as st

BLUE, ORANGE, INK, SLATE, GRID = "#2a78d6", "#eb6834", "#17203A", "#64748b", "rgba(128,128,128,0.18)"
COLOURS = [BLUE, ORANGE, "#1baf7a", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#e34948"]
PLOT_CONFIG = {"displayModeBar": False}


def show_chart(figure, **kwargs):
    """Render a Plotly figure with Streamlit's light/dark theme and clean chrome."""
    kwargs.setdefault("theme", "streamlit")
    kwargs.setdefault("config", PLOT_CONFIG)
    return st.plotly_chart(figure, **kwargs)


def regression_figure(data, slope, intercept, true_line=None, show_errors=True,
                      name="Your line", outliers=None):
    """Scatter plot of the data with the user's line and, optionally, its errors and outliers."""
    x, y = data["x"].to_numpy(), data["y"].to_numpy()
    ends = np.array([0.0, 10.0])
    figure = go.Figure()

    if show_errors:
        error_x, error_y = [], []
        for xi, yi in zip(x, y):
            error_x += [xi, xi, None]
            error_y += [yi, slope * xi + intercept, None]
        figure.add_scatter(x=error_x, y=error_y, mode="lines", name="Errors",
                           line=dict(color="rgba(235,104,52,0.45)", width=1.5), hoverinfo="skip")

    figure.add_scatter(x=x, y=y, mode="markers", name="Data (synthetic)",
                       marker=dict(color=BLUE, size=9, line=dict(color="white", width=1.5)),
                       hovertemplate="x = %{x:.2f}<br>y = %{y:.2f}<extra></extra>")
    if outliers:
        ox = [p[0] for p in outliers]
        oy = [p[1] for p in outliers]
        figure.add_scatter(x=ox, y=oy, mode="markers", name="Added outliers",
                           marker=dict(color="#e34948", symbol="x", size=12,
                                       line=dict(color="#e34948", width=1.5)))
    figure.add_scatter(x=ends, y=slope * ends + intercept, mode="lines", name=name,
                       line=dict(color=ORANGE, width=3))

    if true_line:
        figure.add_scatter(x=ends, y=true_line[0] * ends + true_line[1], mode="lines",
                           name="True line", line=dict(color=SLATE, width=2, dash="dash"))

    pad = max(2.0, 0.15 * (y.max() - y.min()))
    figure.update_layout(
        height=430, margin=dict(l=60, r=15, t=40, b=50),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0),
        xaxis=dict(title="x", range=[-0.2, 10.2], gridcolor=GRID, zeroline=False),
        yaxis=dict(title="y", range=[y.min() - pad, y.max() + pad], gridcolor=GRID, zeroline=False),
    )
    return figure


def style(figure, height=430, **layout):
    """Shared light/dark-compatible Plotly layout."""
    figure.update_layout(height=height, margin=dict(l=60, r=15, t=40, b=50),
                         paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                         legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
    figure.update_layout(**layout)
    figure.update_xaxes(gridcolor=GRID, zeroline=False)
    figure.update_yaxes(gridcolor=GRID, zeroline=False)
    return figure


def line_chart(x, series, x_title, y_title, mark=None, log_x=False, log_y=False, bands=None):
    """One or more lines over x; optional `bands` maps name -> (mean, std) for shaded ±1 std bands."""
    figure = go.Figure()
    x_list = list(x)
    if bands:
        for b_idx, (b_name, (mean_vals, std_vals)) in enumerate(bands.items()):
            mean_arr = np.asarray(mean_vals, dtype=float)
            std_arr = np.asarray(std_vals, dtype=float)
            upper = mean_arr + std_arr
            lower = mean_arr - std_arr
            if log_y:
                lower = np.maximum(lower, 1e-8)
            figure.add_scatter(
                x=x_list + x_list[::-1],
                y=list(upper) + list(lower[::-1]),
                fill="toself",
                fillcolor="rgba(27,175,122,0.18)" if b_idx == 0 else "rgba(42,120,214,0.16)",
                line=dict(color="rgba(0,0,0,0)"),
                name=f"{b_name} (±1 std)",
                hoverinfo="skip",
            )
    for index, (name, values) in enumerate(series.items()):
        colour = COLOURS[index % len(COLOURS)]
        figure.add_scatter(x=x_list, y=list(values), mode="lines", name=name,
                           line=dict(color=colour, width=2.2))
    if mark is not None:
        figure.add_vline(x=mark, line=dict(color=SLATE, width=1.4, dash="dot"))
    if log_y:
        every = np.concatenate([np.asarray(v, dtype=float) for v in series.values()])
        positive = every[np.isfinite(every) & (every > 0)]
        if len(positive) > 0 and positive.max() / max(positive.min(), 1e-12) < 1e4:
            ticks = [m * 10.0 ** e for e in range(-8, 13) for m in (1, 2, 5)]
            figure.update_yaxes(tickvals=ticks, ticktext=[f"{t:g}" for t in ticks])
        else:
            figure.update_yaxes(dtick=1, exponentformat="power")
    return style(figure, height=280, hovermode="x unified",
                 showlegend=(len(series) + (len(bands) if bands else 0)) > 1,
                 xaxis_title=x_title, yaxis_title=y_title,
                 xaxis_type="log" if log_x else "linear",
                 yaxis_type="log" if log_y else "linear")


def boundary_figure(model, train, test, probability=False, threshold=0.5,
                    extra_points=None, feature_names=("Feature 1", "Feature 2"),
                    height=470, show_legend=True):
    """Shade the plane by what the model predicts, then draw the points on top."""
    parts = [train[0], test[0]]
    if extra_points is not None:
        parts.append(np.atleast_2d(extra_points))
    everything = np.vstack(parts)
    span = np.maximum(everything.max(axis=0) - everything.min(axis=0), 1e-3)
    pad = np.maximum(0.4, 0.12 * span)
    low, high = everything.min(axis=0) - pad, everything.max(axis=0) + pad
    xs, ys = np.linspace(low[0], high[0], 160), np.linspace(low[1], high[1], 160)
    xx, yy = np.meshgrid(xs, ys)
    grid = np.c_[xx.ravel(), yy.ravel()]
    z = model.predict_proba(grid)[:, 1] if probability else model.predict(grid)
    z = z.reshape(len(ys), len(xs))

    figure = go.Figure()
    figure.add_heatmap(x=xs, y=ys, z=z, zmin=0, zmax=1, hoverinfo="skip",
                       colorscale=[[0, "#bcd5f2"], [0.5, "#ffffff"], [1, "#f9cdb9"]],
                       showscale=probability, colorbar=dict(title="P(class 1)"))
    if probability:
        figure.add_contour(x=xs, y=ys, z=z, showscale=False, hoverinfo="skip",
                           name="Decision boundary",
                           contours=dict(start=threshold, end=threshold, size=1, coloring="none"),
                           line=dict(color=INK, width=2))
    for points, labels, part, symbol in [(*train, "train", "circle"), (*test, "test", "diamond")]:
        for label in (0, 1):
            chosen = points[labels == label]
            figure.add_scatter(x=chosen[:, 0], y=chosen[:, 1], mode="markers",
                               name=f"Class {label} ({part})",
                               hovertemplate=f"{feature_names[0]}=%{{x:.2f}}<br>{feature_names[1]}=%{{y:.2f}}<extra>Class {label} ({part})</extra>",
                               marker=dict(color=COLOURS[label], symbol=symbol, size=8,
                                           line=dict(color="white" if part == "train" else INK, width=1)))
    return style(figure, height=height, showlegend=show_legend,
                 xaxis=dict(title=feature_names[0], range=[low[0], high[0]]),
                 yaxis=dict(title=feature_names[1], range=[low[1], high[1]]))
