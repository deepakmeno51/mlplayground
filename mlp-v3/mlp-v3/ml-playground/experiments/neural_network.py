import warnings

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier

from utils.plots import show_chart, BLUE, INK, ORANGE, boundary_figure, line_chart, style
from utils.ui import classification_data_ex, mark_challenge_complete, show_code_expander

st.title("Mini Neural Network (MLP)")
st.markdown(
    "A Multi-Layer Perceptron stacks weighted sums with non-linear **activations** (`relu`, `tanh`, `sigmoid`), "
    "allowing it to bend space and solve shapes like **Spiral**, **Circles**, and **XOR**."
)

controls, results = st.columns([1, 2.6], gap="large")
st.session_state.setdefault("mlp_layers", 2)
st.session_state.setdefault("mlp_units", 12)
st.session_state.setdefault("mlp_act", "tanh")
st.session_state.setdefault("mlp_lr", 0.01)
st.session_state.setdefault("mlp_epochs", 300)


def _set_mlp_preset(layers, units, act, lrate, epochs):
    st.session_state["mlp_layers"] = layers
    st.session_state["mlp_units"] = units
    st.session_state["mlp_act"] = act
    st.session_state["mlp_lr"] = lrate
    st.session_state["mlp_epochs"] = epochs


with controls:
    st.markdown("#### Quick presets")
    p1, p2, p3 = st.columns(3)
    p1.button("Underfit", on_click=_set_mlp_preset, args=(1, 3, "relu", 0.01, 120), use_container_width=True)
    p2.button("Spiral tanh", on_click=_set_mlp_preset, args=(2, 16, "tanh", 0.01, 400), use_container_width=True)
    p3.button("Deep ReLU", on_click=_set_mlp_preset, args=(2, 24, "relu", 0.01, 400), use_container_width=True)
    st.markdown("#### The architecture")
    n_layers = st.radio("Hidden layers", [1, 2], horizontal=True, key="mlp_layers")
    n_units = st.slider("Neurons per hidden layer", 2, 32, key="mlp_units")
    activation = st.radio("Activation function", ["relu", "tanh", "logistic"], horizontal=True, key="mlp_act")
    lr = st.select_slider("Learning rate", [0.001, 0.003, 0.01, 0.03, 0.1], key="mlp_lr")
    max_iter = st.slider("Training epochs", 20, 600, step=20, key="mlp_epochs")
    bundle = classification_data_ex(
        allow_break_scaling=False,
        allow_cv=False,
        extra_shapes=("Spiral", "XOR"),
        default_shape="Spiral",
        key_prefix="mlp",
    )

train, test = bundle["train"], bundle["test"]
feature_names = bundle["feature_names"]
hidden_layers = (n_units,) if n_layers == 1 else (n_units, n_units)


@st.cache_data
def train_mlp(x_tr, y_tr, layers, act, learning_rate, epochs):
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    clf = MLPClassifier(
        hidden_layer_sizes=layers,
        activation=act,
        learning_rate_init=learning_rate,
        max_iter=epochs,
        random_state=0,
    ).fit(x_tr, y_tr)
    return clf


model = train_mlp(*train, hidden_layers, activation, lr, max_iter)
train_acc = model.score(*train)
test_acc = model.score(*test)
n_params = sum(w.size for w in model.coefs_) + sum(b.size for b in model.intercepts_)

with results:
    first, second, third = st.columns(3)
    first.metric("Training accuracy", f"{train_acc:.1%}", border=True)
    second.metric("Test accuracy", f"{test_acc:.1%}", border=True)
    third.metric("Learned parameters", n_params, border=True,
                 help="Total weights + biases across all layers.")

    if test_acc >= 0.92:
        mark_challenge_complete("neural_network")
        st.success(
            f"Challenge complete: your network reached {test_acc:.1%} test accuracy!",
            icon=":material/check_circle:",
        )
    else:
        st.info(
            "Challenge: tune layers, neurons, activation, and epochs to reach at least 92% test accuracy.",
            icon=":material/flag:",
        )

    show_chart(
        boundary_figure(model, train, test, probability=True, feature_names=feature_names),
    )

    left, right = st.columns(2)
    with left:
        st.markdown("**Training loss curve** (log loss per epoch)")
        show_chart(
            line_chart(range(1, len(model.loss_curve_) + 1), {"Loss": model.loss_curve_},
                       "Epoch", "Log loss"),
            )
    with right:
        st.markdown("**Network topology** (edge colour = learned weight sign)")
        layer_sizes = [2] + [min(sz, 10) for sz in hidden_layers] + [1]
        net_fig = go.Figure()
        positions = []
        for l_idx, size in enumerate(layer_sizes):
            ys = np.linspace(0.15, 0.85, size) if size > 1 else np.array([0.5])
            positions.append([(l_idx, float(y_pos)) for y_pos in ys])

        # Draw edges using the learned weights (subsampled to visible nodes if >10)
        for l_idx in range(len(layer_sizes) - 1):
            w_mat = model.coefs_[l_idx]
            max_w = max(float(np.abs(w_mat).max()), 1e-6)
            for i, (x0, y0) in enumerate(positions[l_idx]):
                for j, (x1, y1) in enumerate(positions[l_idx + 1]):
                    weight = float(w_mat[i, j])
                    width = 0.6 + 2.6 * abs(weight) / max_w
                    colour = "rgba(42,120,214,0.55)" if weight >= 0 else "rgba(235,104,52,0.55)"
                    net_fig.add_scatter(
                        x=[x0, x1], y=[y0, y1], mode="lines",
                        line=dict(color=colour, width=width),
                        hoverinfo="skip", showlegend=False,
                    )

        layer_names = ["Input"] + [f"Hidden {i + 1}" for i in range(n_layers)] + ["Output"]
        for l_idx, coords in enumerate(positions):
            net_fig.add_scatter(
                x=[c[0] for c in coords], y=[c[1] for c in coords],
                mode="markers", name=layer_names[l_idx],
                marker=dict(size=14, color=INK if l_idx in (0, len(positions) - 1) else BLUE,
                            line=dict(color="white", width=1.5)),
                hoverinfo="skip",
            )
        net_fig.update_layout(
            height=280, margin=dict(l=20, r=20, t=35, b=35),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False,
            xaxis=dict(tickvals=list(range(len(layer_names))), ticktext=layer_names,
                       showgrid=False, zeroline=False),
            yaxis=dict(visible=False, range=[0, 1]),
        )
        st.plotly_chart(net_fig)

with st.expander("How layers and activations create curved boundaries"):
    st.markdown(
        "Each hidden neuron computes a linear score $z = w^\\top x + b$ and passes it through a non-linear "
        "activation $a = \\sigma(z)$. Stacking two hidden layers lets the second layer combine straight folds "
        "from the first layer into spirals, rings, and islands."
    )
    st.latex(r"\text{ReLU}(z)=\max(0,z) \qquad \tanh(z)=\frac{e^z-e^{-z}}{e^z+e^{-z}} \qquad \sigma(z)=\frac{1}{1+e^{-z}}")

show_code_expander(f"""
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

model = make_pipeline(
    StandardScaler(),
    MLPClassifier(
        hidden_layer_sizes={hidden_layers},
        activation="{activation}",
        learning_rate_init={lr},
        max_iter={max_iter},
        random_state=0,
    ),
)
model.fit(X_train, y_train)
print("Test accuracy:", f"{{model.score(X_test, y_test):.1%}}")
""")
