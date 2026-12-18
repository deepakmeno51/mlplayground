import time
import warnings

import pandas as pd
import streamlit as st
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from utils.plots import show_chart, boundary_figure
from utils.ui import classification_data_ex, show_code_expander

MODEL_ZOO = {
    "Logistic Regression": lambda: LogisticRegression(),
    "Decision Tree (depth 5)": lambda: DecisionTreeClassifier(max_depth=5, random_state=0),
    "KNN (k=7)": lambda: KNeighborsClassifier(n_neighbors=7),
    "Random Forest (40 trees)": lambda: RandomForestClassifier(n_estimators=40, max_depth=6, random_state=0),
    "Gradient Boosting": lambda: GradientBoostingClassifier(n_estimators=40, max_depth=3, random_state=0),
    "RBF SVM (C=1)": lambda: SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=0),
    "Mini Neural Net (12, 12)": lambda: MLPClassifier(hidden_layer_sizes=(12, 12), max_iter=350, random_state=0),
}

st.title("Model Arena — Side-by-Side Comparison")
st.markdown(
    "Put 2 or 3 classifiers head-to-head on the exact same dataset. Toggle **Break feature scaling** "
    "to see which models collapse (KNN, SVM) and which stay rock-solid (Trees, Forests, Boosting)."
)

controls, results = st.columns([1, 2.8], gap="large")
st.session_state.setdefault(
    "arena_models",
    ["Logistic Regression", "RBF SVM (C=1)", "Random Forest (40 trees)"],
)


def _set_arena_preset(models, shape, break_scale):
    st.session_state["arena_models"] = models
    st.session_state["arena_source"] = "Synthetic"
    st.session_state["arena_shape"] = shape
    st.session_state["arena_break_scaling"] = break_scale


with controls:
    st.markdown("#### Quick presets")
    p1, p2, p3 = st.columns(3)
    p1.button(
        "Moons",
        on_click=_set_arena_preset,
        args=(["Logistic Regression", "RBF SVM (C=1)", "Random Forest (40 trees)"], "Moons", False),
        use_container_width=True,
    )
    p2.button(
        "Break scale",
        on_click=_set_arena_preset,
        args=(["KNN (k=7)", "RBF SVM (C=1)", "Random Forest (40 trees)"], "Moons", True),
        use_container_width=True,
    )
    p3.button(
        "Spiral",
        on_click=_set_arena_preset,
        args=(["Logistic Regression", "RBF SVM (C=1)", "Mini Neural Net (12, 12)"], "Spiral", False),
        use_container_width=True,
    )
    st.markdown("#### Contenders")
    selected = st.multiselect(
        "Choose 2 or 3 models",
        list(MODEL_ZOO.keys()),
        key="arena_models",
        max_selections=3,
    )
    bundle = classification_data_ex(
        allow_break_scaling=True,
        allow_cv=False,
        extra_shapes=("Spiral", "XOR"),
        key_prefix="arena",
    )

train, test = bundle["train"], bundle["test"]
feature_names = bundle["feature_names"]

with results:
    if len(selected) < 2:
        st.info("Pick at least 2 models on the left to compare them side by side.")
    else:
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        cols = st.columns(len(selected))
        rows = []
        for col, name in zip(cols, selected):
            t0 = time.perf_counter()
            clf = MODEL_ZOO[name]().fit(*train)
            fit_ms = (time.perf_counter() - t0) * 1000.0
            tr_acc = float(clf.score(*train))
            te_acc = float(clf.score(*test))
            rows.append({
                "Model": name,
                "Train Accuracy": f"{tr_acc:.1%}",
                "Test Accuracy": f"{te_acc:.1%}",
                "Overfit Gap": f"{tr_acc - te_acc:+.1%}",
                "Fit Time (ms)": round(fit_ms, 1),
            })
            with col:
                st.markdown(f"**{name}**")
                st.caption(f"Train: {tr_acc:.1%} · Test: {te_acc:.1%} · {fit_ms:.1f} ms")
                show_chart(
                    boundary_figure(clf, train, test, probability=True,
                                    feature_names=feature_names, height=340, show_legend=False),
                            )

        st.markdown("#### Scoreboard")
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

show_code_expander(f"""
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

models = {{
    "Logistic Regression": LogisticRegression(),
    "RBF SVM": SVC(kernel="rbf", C=1.0),
    "Random Forest": RandomForestClassifier(n_estimators=40, max_depth=6, random_state=0),
}}
for name, clf in models.items():
    clf.fit(X_train, y_train)
    print(f"{{name:22s}} train={{clf.score(X_train, y_train):.1%}}  test={{clf.score(X_test, y_test):.1%}}")
""")
