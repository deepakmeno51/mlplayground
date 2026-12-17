import importlib.util

import numpy as np
import streamlit as st
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.metrics import log_loss

from utils.plots import boundary_figure, line_chart
from utils.ui import classification_data_ex, mark_challenge_complete, show_code_expander

HAS_XGB = importlib.util.find_spec("xgboost") is not None
HAS_LGB = importlib.util.find_spec("lightgbm") is not None

if HAS_XGB:
    from xgboost import XGBClassifier
if HAS_LGB:
    from lightgbm import LGBMClassifier

LEARNING_RATES = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
ROUNDS_GRID = [1, 5, 10, 20, 40, 60, 90, 120, 150]

st.title("Gradient Boosting (XGBoost & LightGBM)")
st.markdown(
    "Instead of growing independent trees in parallel, Gradient Boosting builds shallow trees "
    "**one after another**, each focusing on the mistakes left behind by the previous ones."
)
st.session_state.setdefault("gb_playing", False)
st.session_state.setdefault("gb_rounds", 30)

controls, results = st.columns([1, 2.6], gap="large")
with controls:
    st.markdown("#### The booster")
    engine = st.radio(
        "Library",
        ["XGBoost", "LightGBM"],
        help="XGBoost grows trees level-by-level; LightGBM grows the single leaf that reduces loss most.",
    )
    learning_rate = st.select_slider(
        "Learning rate",
        LEARNING_RATES,
        value=0.1,
        help="Shrinks each new tree's contribution. Smaller values need more rounds but overfit less.",
    )
    max_depth = st.slider("Maximum depth", 1, 8, 3)
    subsample = st.slider("Row subsample", 0.5, 1.0, 1.0, 0.1,
                          help="Fraction of training points used to fit each tree.")
    bundle = classification_data_ex(allow_break_scaling=False, allow_cv=False, key_prefix="gb")

train, test = bundle["train"], bundle["test"]
feature_names = bundle["feature_names"]


def fit_booster(x_tr, y_tr, eng, rounds, lr, depth, sub):
    if eng == "XGBoost":
        if HAS_XGB:
            return XGBClassifier(
                n_estimators=rounds, learning_rate=lr, max_depth=depth,
                subsample=sub, eval_metric="logloss", random_state=0, n_jobs=1,
            ).fit(x_tr, y_tr), "XGBoost"
        return GradientBoostingClassifier(
            n_estimators=rounds, learning_rate=lr, max_depth=depth,
            subsample=sub, random_state=0,
        ).fit(x_tr, y_tr), "scikit-learn GradientBoosting (install xgboost for native XGBoost)"

    if HAS_LGB:
        return LGBMClassifier(
            n_estimators=rounds, learning_rate=lr, max_depth=depth,
            num_leaves=min(2 ** depth, 63), subsample=sub,
            subsample_freq=1 if sub < 1.0 else 0, min_child_samples=5,
            verbose=-1, random_state=0, n_jobs=1,
        ).fit(x_tr, y_tr), "LightGBM"
    return HistGradientBoostingClassifier(
        max_iter=rounds, learning_rate=lr, max_depth=depth,
        min_samples_leaf=5, random_state=0,
    ).fit(x_tr, y_tr), "scikit-learn HistGradientBoosting (install lightgbm for native LightGBM)"


@st.cache_data
def sweep_rounds(x_tr, y_tr, x_te, y_te, eng, lr, depth, sub):
    tr_scores, te_scores = [], []
    for r in ROUNDS_GRID:
        m, _ = fit_booster(x_tr, y_tr, eng, r, lr, depth, sub)
        tr_scores.append(float(m.score(x_tr, y_tr)))
        te_scores.append(float(m.score(x_te, y_te)))
    return tr_scores, te_scores


train_scores, test_scores = sweep_rounds(*train, *test, engine, learning_rate, max_depth, subsample)
best_test = max(test_scores)

with results:
    @st.fragment(run_every=0.35 if st.session_state.gb_playing else None)
    def gb_player():
        if st.session_state.gb_playing:
            if st.session_state.gb_rounds < 150:
                st.session_state.gb_rounds = min(150, st.session_state.gb_rounds + 5)
            else:
                st.session_state.gb_playing = False
                st.rerun()

        b1, b2, b3 = st.columns([1, 1, 3], vertical_alignment="bottom")
        if b1.button("Pause" if st.session_state.gb_playing else "Animate rounds",
                     icon=":material/pause:" if st.session_state.gb_playing else ":material/play_arrow:",
                     key="gb_play_btn"):
            if not st.session_state.gb_playing and st.session_state.gb_rounds >= 150:
                st.session_state.gb_rounds = 1
            st.session_state.gb_playing = not st.session_state.gb_playing
            st.rerun()
        if b2.button("Reset", icon=":material/replay:", key="gb_reset_btn"):
            st.session_state.gb_playing = False
            st.session_state.gb_rounds = 1
            st.rerun()
        n_rounds = b3.slider("Boosting rounds (trees)", 1, 150, key="gb_rounds")

        model, backend_label = fit_booster(*train, engine, n_rounds, learning_rate, max_depth, subsample)
        train_acc = model.score(*train)
        test_acc = model.score(*test)
        test_probs = np.clip(model.predict_proba(test[0])[:, 1], 1e-7, 1 - 1e-7)
        test_loss = float(log_loss(test[1], test_probs, labels=[0, 1]))

        if backend_label not in ("XGBoost", "LightGBM"):
            st.caption(f"Using fallback backend: {backend_label}.")
        first, second, third = st.columns(3)
        first.metric("Training accuracy", f"{train_acc:.1%}", border=True)
        second.metric("Test accuracy", f"{test_acc:.1%}", border=True)
        third.metric("Test log loss", f"{test_loss:.3f}", border=True,
                     help="Penalises confident wrong predictions heavily. Lower is better.")

        if test_acc >= best_test - 1e-9:
            mark_challenge_complete("gradient_boosting")
            st.success(
                "Challenge complete: you reached the highest test accuracy for these settings.",
                icon=":material/check_circle:",
            )
        else:
            st.info(
                "Challenge: balance rounds, learning rate, and depth to hit the highest test accuracy.",
                icon=":material/flag:",
            )

        st.plotly_chart(boundary_figure(model, train, test, probability=True, feature_names=feature_names), theme=None)

        st.markdown("**Accuracy across boosting rounds**: watch for test accuracy plateauing or slipping")
        st.plotly_chart(
            line_chart(ROUNDS_GRID, {"Training": train_scores, "Test": test_scores},
                       "Boosting rounds", "Accuracy", mark=n_rounds),
            theme=None,
        )

    gb_player()

with st.expander("How Gradient Boosting works (XGBoost vs LightGBM)"):
    st.markdown(
        "Gradient Boosting builds an additive model one small tree $h_m$ at a time, scaled by the "
        "learning rate $\\eta$:"
    )
    st.latex(r"F_m(x) = F_{m-1}(x) + \eta \, h_m(x)")
    st.markdown(
        "**XGBoost** expands trees *level-wise* (symmetric depth growth), while **LightGBM** expands "
        "*leaf-wise* (splitting whichever single leaf cuts loss the most)."
    )

if engine == "XGBoost":
    snippet = f"""
from xgboost import XGBClassifier

model = XGBClassifier(
    n_estimators={st.session_state.gb_rounds},
    learning_rate={learning_rate},
    max_depth={max_depth},
    subsample={subsample},
    eval_metric="logloss",
    random_state=0,
)
model.fit(X_train, y_train)
print("Test accuracy:", f"{{model.score(X_test, y_test):.1%}}")
"""
else:
    snippet = f"""
from lightgbm import LGBMClassifier

model = LGBMClassifier(
    n_estimators={st.session_state.gb_rounds},
    learning_rate={learning_rate},
    max_depth={max_depth},
    num_leaves={min(2 ** max_depth, 63)},
    subsample={subsample},
    random_state=0,
)
model.fit(X_train, y_train)
print("Test accuracy:", f"{{model.score(X_test, y_test):.1%}}")
"""
show_code_expander(snippet)
