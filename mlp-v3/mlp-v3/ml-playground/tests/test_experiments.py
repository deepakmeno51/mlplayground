from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression
from streamlit.testing.v1 import AppTest

from utils.data import (
    _standardise,
    apply_broken_scaling,
    load_classic_dataset,
    make_imbalanced_data,
    make_pca_data,
    make_polynomial_data,
    make_regression_data,
    make_spiral_data,
    make_xor_data,
)
from utils.gradient_descent import gradient_descent, largest_stable_learning_rate
from utils.metrics import best_fit_line, mean_squared_error
from utils.plots import line_chart
from utils.thumbnails import all_thumbnails

APP = str(Path(__file__).resolve().parent.parent / "app.py")
PAGES = [
    "linear_regression",
    "regularized_linear",
    "decision_tree",
    "random_forest",
    "gradient_boosting",
    "kmeans",
    "dbscan",
    "knn",
    "logistic_regression",
    "svm",
    "neural_network",
    "pca",
    "evaluation_metrics",
    "model_arena",
]


def test_data_without_noise_lies_on_the_true_line():
    data = make_regression_data(slope=2, intercept=5, noise=0)
    assert np.allclose(data["y"], 2 * data["x"] + 5)


def test_same_seed_gives_same_data():
    assert make_regression_data(seed=7).equals(make_regression_data(seed=7))


def test_standardise_handles_constant_feature():
    points = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    scaled = _standardise(points)
    assert np.all(np.isfinite(scaled))
    assert np.allclose(scaled[:, 1], 0.0)


def test_new_data_generators_and_broken_scaling():
    x, y, true_fn = make_polynomial_data("Sine wave", n_points=50, noise=0.0, seed=4)
    assert np.allclose(y, true_fn(x))
    assert make_pca_data("Flat pancake in 3D", n_points=80, noise=0.1, seed=2)[0].shape == (80, 3)
    assert make_pca_data("Noisy 6D features", n_points=80, noise=0.1, seed=2)[0].shape == (80, 6)
    assert make_spiral_data(100)[0].shape == (100, 2)
    assert make_xor_data(100)[0].shape == (100, 2)
    ix, iy = make_imbalanced_data(200, positive_rate=0.1)
    assert ix.shape == (200, 2) and iy.sum() == 20
    for ds in ("Iris (2D)", "Breast Cancer (2D)", "Wine (2D)"):
        pts, lbls, names = load_classic_dataset(ds)
        assert pts.shape[1] == 2 and len(names) == 2 and set(lbls) == {0, 1}
    a = np.ones((5, 2))
    b, c = apply_broken_scaling(a, a, factor=100.0)
    assert np.allclose(b[:, 0], 100.0) and np.allclose(c[:, 1], 1.0)


def test_line_chart_supports_more_than_eight_series_and_bands():
    series = {f"s{i}": [i, i + 1] for i in range(12)}
    fig = line_chart([0, 1], series, "x", "y", bands={"CV": ([0.5, 0.6], [0.1, 0.1])})
    assert len(fig.data) == 13


def test_all_thumbnails_cover_all_pages():
    thumbs = all_thumbnails()
    assert set(thumbs.keys()) == set(PAGES)
    assert all(svg.startswith("<svg") and svg.endswith("</svg>") for svg in thumbs.values())


def test_mean_squared_error_by_hand():
    assert mean_squared_error([1, 2], [2, 5], slope=1, intercept=0) == 5


def test_best_fit_matches_scikit_learn():
    data = make_regression_data()
    model = LinearRegression().fit(data[["x"]], data["y"])
    assert best_fit_line(data["x"], data["y"]) == pytest.approx((model.coef_[0], model.intercept_))


def test_home_page_loads():
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception


@pytest.mark.parametrize("page", PAGES)
def test_experiment_page_loads(page):
    app = AppTest.from_file(APP, default_timeout=45).run()
    app.switch_page(f"experiments/{page}.py").run()
    assert not app.exception


def test_gradient_descent_reaches_the_least_squares_line():
    data = make_regression_data()
    history = gradient_descent(data["x"], data["y"], learning_rate=0.02, iterations=3000)
    final = history.iloc[-1]
    assert (final.slope, final.intercept) == pytest.approx(best_fit_line(data["x"], data["y"]), abs=1e-3)
    assert (history.mse.diff().dropna() <= 1e-9).all()


def test_gradient_descent_stops_before_non_finite_overflow():
    data = make_regression_data()
    history = gradient_descent(data["x"], data["y"], learning_rate=10.0, iterations=50)
    assert np.all(np.isfinite(history["mse"]))


def test_learning_rate_limit_separates_converging_from_diverging():
    data = make_regression_data()
    limit = largest_stable_learning_rate(data["x"])
    below = gradient_descent(data["x"], data["y"], 0.95 * limit, 200)
    above = gradient_descent(data["x"], data["y"], 1.05 * limit, 200)
    assert below.mse.iloc[-1] < below.mse.iloc[0]
    assert above.mse.iloc[-1] > above.mse.iloc[0]
