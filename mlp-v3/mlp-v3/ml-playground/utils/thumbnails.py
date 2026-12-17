"""Small SVG pictures for the home page, each produced by running the real algorithm."""
import warnings

import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from utils.data import make_imbalanced_data, make_polynomial_data, make_regression_data
from utils.metrics import best_fit_line

BLUE, ORANGE, AQUA, INK = "#2a78d6", "#eb6834", "#1baf7a", "#17203A"
COLOURS = [BLUE, ORANGE, AQUA]


def _svg(body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 70">'
            f'<rect width="100" height="70" rx="4" fill="white"/>{body}</svg>')


def _scale(values, low, high, start, end):
    return start + (np.asarray(values) - low) / (high - low) * (end - start)


def _dots(px, py, colours, radius=2):
    return "".join(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="{radius}" fill="{c}"/>'
                   for a, b, c in zip(px, py, colours))


def _regions(points, labels, model, x_start=0, x_end=100, cols=40):
    """Shade a rectangle by the class the fitted model predicts in each cell."""
    low, high = points.min(axis=0) - 0.5, points.max(axis=0) + 0.5
    rows = 28
    width = (x_end - x_start) / cols
    height = 70 / rows
    xs = low[0] + (np.arange(cols) + 0.5) / cols * (high[0] - low[0])
    ys = high[1] - (np.arange(rows) + 0.5) / rows * (high[1] - low[1])
    xx, yy = np.meshgrid(xs, ys)
    grid = np.c_[xx.ravel(), yy.ravel()]
    cells = "".join(
        f'<rect x="{x_start + (k % cols) * width:.2f}" y="{(k // cols) * height:.2f}" '
        f'width="{width + 0.15:.2f}" height="{height + 0.15:.2f}" fill="{COLOURS[c]}"/>'
        for k, c in enumerate(model.predict(grid))
    )
    px = _scale(points[:, 0], low[0], high[0], x_start, x_end)
    py = _scale(points[:, 1], low[1], high[1], 70, 0)
    return f'<g opacity="0.18">{cells}</g>' + _dots(px, py, [COLOURS[c] for c in labels], radius=1.8)


def all_thumbnails():
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    # 1. Linear regression
    data = make_regression_data(30, 2.0, 5.0, 2.5, seed=3)
    slope, intercept = best_fit_line(data["x"], data["y"])
    ends = np.array([0.0, 10.0])
    low, high = data["y"].min() - 1, data["y"].max() + 1
    line_x = _scale(ends, 0, 10, 6, 94)
    line_y = _scale(slope * ends + intercept, low, high, 64, 6)
    regression = _dots(_scale(data["x"], 0, 10, 6, 94), _scale(data["y"], low, high, 64, 6), [BLUE] * 30)
    regression += (f'<line x1="{line_x[0]:.1f}" y1="{line_y[0]:.1f}" x2="{line_x[1]:.1f}" '
                   f'y2="{line_y[1]:.1f}" stroke="{ORANGE}" stroke-width="2"/>')

    # 2-4. Decision tree, KNN, K-Means
    points, labels = make_blobs(n_samples=60, centers=3, cluster_std=1.8, random_state=4)
    tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(points, labels)
    knn = KNeighborsClassifier(n_neighbors=5).fit(points, labels)

    kmeans = KMeans(n_clusters=3, n_init=10, random_state=0).fit(points)
    low_p, high_p = points.min(axis=0) - 0.5, points.max(axis=0) + 0.5
    groups = _dots(_scale(points[:, 0], low_p[0], high_p[0], 0, 100),
                   _scale(points[:, 1], low_p[1], high_p[1], 70, 0),
                   [COLOURS[c] for c in kmeans.labels_])
    for cx, cy in kmeans.cluster_centers_:
        px, py = _scale(cx, low_p[0], high_p[0], 0, 100), _scale(cy, low_p[1], high_p[1], 70, 0)
        groups += f'<path d="M{px-3:.1f} {py-3:.1f}l6 6m0-6l-6 6" stroke="{INK}" stroke-width="1.8"/>'

    # 5. Logistic regression
    rng = np.random.default_rng(1)
    feature = np.concatenate([rng.normal(3, 1.3, 20), rng.normal(7, 1.3, 20)])
    classes = np.repeat([0, 1], 20)
    logistic = LogisticRegression().fit(feature[:, None], classes)
    xs = np.linspace(0, 10, 50)
    probabilities = logistic.predict_proba(xs[:, None])[:, 1]
    path = " ".join(f"{a:.1f},{b:.1f}" for a, b in
                    zip(_scale(xs, 0, 10, 6, 94), _scale(probabilities, 0, 1, 62, 8)))
    curve = f'<polyline points="{path}" fill="none" stroke="{INK}" stroke-width="1.6"/>'
    curve += _dots(_scale(feature, 0, 10, 6, 94), _scale(classes, 0, 1, 62, 8),
                   [COLOURS[c] for c in classes])

    # 6. Regularized linear models
    px_raw, py_raw, _ = make_polynomial_data("Sine wave", n_points=26, noise=0.25, seed=2)
    grid_x = np.linspace(-3.0, 3.0, 60)
    unreg = make_pipeline(PolynomialFeatures(9, include_bias=False), StandardScaler(), Ridge(alpha=1e-6))
    ridge = make_pipeline(PolynomialFeatures(9, include_bias=False), StandardScaler(), Ridge(alpha=1.0))
    unreg.fit(px_raw[:, None], py_raw)
    ridge.fit(px_raw[:, None], py_raw)
    y_unreg = np.clip(unreg.predict(grid_x[:, None]), -2.2, 2.2)
    y_ridge = ridge.predict(grid_x[:, None])
    y_lo, y_hi = -1.9, 1.9
    pts_unreg = " ".join(f"{a:.1f},{b:.1f}" for a, b in
                         zip(_scale(grid_x, -3, 3, 6, 94), _scale(y_unreg, y_lo, y_hi, 64, 6)))
    pts_ridge = " ".join(f"{a:.1f},{b:.1f}" for a, b in
                         zip(_scale(grid_x, -3, 3, 6, 94), _scale(y_ridge, y_lo, y_hi, 64, 6)))
    regularized = (
        f'<polyline points="{pts_unreg}" fill="none" stroke="#9aa4bf" stroke-width="1.2" stroke-dasharray="2,2"/>'
        + _dots(_scale(px_raw, -3, 3, 6, 94), _scale(np.clip(py_raw, y_lo, y_hi), y_lo, y_hi, 64, 6),
                [BLUE] * len(px_raw), radius=1.8)
        + f'<polyline points="{pts_ridge}" fill="none" stroke="{ORANGE}" stroke-width="2"/>'
    )

    # 7-9. Random Forest, Gradient Boosting, SVM
    moons_x, moons_y = make_moons(n_samples=70, noise=0.2, random_state=3)
    forest = RandomForestClassifier(n_estimators=25, max_depth=5, random_state=0).fit(moons_x, moons_y)
    boosting = GradientBoostingClassifier(n_estimators=30, max_depth=3, random_state=0).fit(moons_x, moons_y)
    svm_model = SVC(kernel="rbf", C=2.0, gamma=1.0).fit(moons_x, moons_y)
    svm_body = _regions(moons_x, moons_y, svm_model)
    low_m, high_m = moons_x.min(axis=0) - 0.5, moons_x.max(axis=0) + 0.5
    sv_x = _scale(svm_model.support_vectors_[:, 0], low_m[0], high_m[0], 0, 100)
    sv_y = _scale(svm_model.support_vectors_[:, 1], low_m[1], high_m[1], 70, 0)
    svm_body += "".join(
        f'<circle cx="{a:.1f}" cy="{b:.1f}" r="3.4" fill="none" stroke="{INK}" stroke-width="0.9"/>'
        for a, b in zip(sv_x, sv_y)
    )

    # 10. PCA
    rng_pca = np.random.default_rng(5)
    t = rng_pca.normal(0, 1.5, 45)
    cloud = np.column_stack([t, 0.72 * t + rng_pca.normal(0, 0.45, 45)])
    pca = PCA(n_components=2).fit(cloud)
    low_c, high_c = cloud.min(axis=0) - 0.7, cloud.max(axis=0) + 0.7
    cx0, cy0 = pca.mean_
    px0 = _scale(cx0, low_c[0], high_c[0], 6, 94)
    py0 = _scale(cy0, low_c[1], high_c[1], 64, 6)
    pca_body = _dots(_scale(cloud[:, 0], low_c[0], high_c[0], 6, 94),
                     _scale(cloud[:, 1], low_c[1], high_c[1], 64, 6), [BLUE] * len(cloud), radius=1.7)
    for comp, var, colour in zip(pca.components_, pca.explained_variance_, [ORANGE, INK]):
        scale_len = 2.0 * np.sqrt(var)
        tx = _scale(cx0 + comp[0] * scale_len, low_c[0], high_c[0], 6, 94)
        ty = _scale(cy0 + comp[1] * scale_len, low_c[1], high_c[1], 64, 6)
        pca_body += (f'<line x1="{px0:.1f}" y1="{py0:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" '
                     f'stroke="{colour}" stroke-width="2.2" stroke-linecap="round"/>')

    # 11. DBSCAN (moons + noise points)
    db_moons, _ = make_moons(n_samples=64, noise=0.06, random_state=2)
    db_noise = np.array([[-1.2, 1.1], [2.1, 0.9], [0.5, -1.0], [-0.9, -0.8]])
    db_pts = np.vstack([db_moons, db_noise])
    db_lbls = DBSCAN(eps=0.28, min_samples=4).fit_predict(db_pts)
    low_d, high_d = db_pts.min(axis=0) - 0.3, db_pts.max(axis=0) + 0.3
    db_x = _scale(db_pts[:, 0], low_d[0], high_d[0], 6, 94)
    db_y = _scale(db_pts[:, 1], low_d[1], high_d[1], 64, 6)
    db_body = ""
    for a, b, lbl in zip(db_x, db_y, db_lbls):
        if lbl == -1:
            db_body += f'<path d="M{a-2:.1f} {b-2:.1f}l4 4m0-4l-4 4" stroke="#8b95b0" stroke-width="1.3"/>'
        else:
            db_body += f'<circle cx="{a:.1f}" cy="{b:.1f}" r="2" fill="{COLOURS[lbl % len(COLOURS)]}"/>'

    # 12. Mini Neural Network (MLP on circles)
    circ_x, circ_y = make_circles(n_samples=70, noise=0.1, factor=0.45, random_state=0)
    mlp = MLPClassifier(hidden_layer_sizes=(12, 8), max_iter=500, random_state=0).fit(circ_x, circ_y)
    mlp_body = _regions(circ_x, circ_y, mlp)

    # 13. Evaluation Metrics (ROC & PR curves)
    imb_x, imb_y = make_imbalanced_data(n_points=260, positive_rate=0.15, separation=1.4, noise=0.85, seed=0)
    imb_scores = LogisticRegression().fit(imb_x, imb_y).predict_proba(imb_x)[:, 1]
    fpr, tpr, _ = roc_curve(imb_y, imb_scores)
    prec, rec, _ = precision_recall_curve(imb_y, imb_scores)
    roc_pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(_scale(fpr, 0, 1, 8, 92), _scale(tpr, 0, 1, 62, 8)))
    pr_pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(_scale(rec, 0, 1, 8, 92), _scale(prec, 0, 1, 62, 8)))
    eval_body = (
        f'<line x1="8" y1="62" x2="92" y2="8" stroke="#cbd3e6" stroke-width="1" stroke-dasharray="2,2"/>'
        f'<polyline points="{roc_pts}" fill="none" stroke="{BLUE}" stroke-width="2"/>'
        f'<polyline points="{pr_pts}" fill="none" stroke="{ORANGE}" stroke-width="2"/>'
    )

    # 14. Model Arena (side-by-side linear vs RBF SVM on moons)
    lin_m = LogisticRegression().fit(moons_x, moons_y)
    arena_body = (
        _regions(moons_x, moons_y, lin_m, x_start=0, x_end=48, cols=20)
        + _regions(moons_x, moons_y, svm_model, x_start=52, x_end=100, cols=20)
        + f'<line x1="50" y1="4" x2="50" y2="66" stroke="{INK}" stroke-width="1.5"/>'
    )

    return {
        "linear_regression": _svg(regression),
        "regularized_linear": _svg(regularized),
        "decision_tree": _svg(_regions(points, labels, tree)),
        "random_forest": _svg(_regions(moons_x, moons_y, forest)),
        "gradient_boosting": _svg(_regions(moons_x, moons_y, boosting)),
        "kmeans": _svg(groups),
        "dbscan": _svg(db_body),
        "knn": _svg(_regions(points, labels, knn)),
        "logistic_regression": _svg(curve),
        "svm": _svg(svm_body),
        "neural_network": _svg(mlp_body),
        "pca": _svg(pca_body),
        "evaluation_metrics": _svg(eval_body),
        "model_arena": _svg(arena_body),
    }
