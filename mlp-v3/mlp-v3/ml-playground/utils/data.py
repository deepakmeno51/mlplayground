"""Synthetic and classic datasets for ML Playground."""
import numpy as np
import pandas as pd
from sklearn.datasets import (
    load_breast_cancer,
    load_iris,
    load_wine,
    make_blobs,
    make_circles,
    make_moons,
)
from sklearn.decomposition import PCA


def make_regression_data(n_points=60, slope=2.0, intercept=5.0, noise=2.0, seed=0):
    """y = slope * x + intercept + random noise, with x between 0 and 10."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 10, n_points)
    y = slope * x + intercept + noise * rng.standard_normal(n_points)
    return pd.DataFrame({"x": x, "y": y})


def _standardise(points):
    """Give all features mean 0 and standard deviation 1, so distances treat them equally."""
    points = np.asarray(points, dtype=float)
    std = points.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    return (points - points.mean(axis=0)) / std


def apply_broken_scaling(x_train, x_test, factor=100.0):
    """Multiply Feature 1 by `factor` to demonstrate sensitivity to feature scaling."""
    x_tr = np.asarray(x_train, dtype=float).copy()
    x_te = np.asarray(x_test, dtype=float).copy()
    x_tr[:, 0] *= factor
    x_te[:, 0] *= factor
    return x_tr, x_te


def make_classification_data(kind="Moons", n_points=200, noise=0.25, seed=0):
    """Two features and two classes (0 and 1)."""
    if kind == "Two blobs":
        points, labels = make_blobs(
            n_points, centers=[[-1.5, 0], [1.5, 0]],
            cluster_std=0.5 + 3 * noise, random_state=seed,
        )
    elif kind == "Moons":
        points, labels = make_moons(n_points, noise=noise, random_state=seed)
    elif kind == "Circles":
        points, labels = make_circles(n_points, noise=0.6 * noise, factor=0.45, random_state=seed)
    elif kind == "Spiral":
        return make_spiral_data(n_points=n_points, noise=noise, seed=seed)
    elif kind == "XOR":
        return make_xor_data(n_points=n_points, noise=noise, seed=seed)
    else:
        points, labels = make_moons(n_points, noise=noise, random_state=seed)
    return _standardise(points), labels.astype(int)


def make_spiral_data(n_points=240, noise=0.2, seed=0):
    """Two interleaved spirals in 2D—hard for linear models, great for MLPs & RBF SVMs."""
    rng = np.random.default_rng(seed)
    half = n_points // 2
    n0, n1 = half, n_points - half
    t0 = np.linspace(0.3, 3.0 * np.pi, n0) + rng.normal(0, 0.15, n0)
    t1 = np.linspace(0.3, 3.0 * np.pi, n1) + rng.normal(0, 0.15, n1)
    r0 = t0 / (3.0 * np.pi)
    r1 = t1 / (3.0 * np.pi)
    c0 = np.column_stack([r0 * np.cos(t0), r0 * np.sin(t0)])
    c1 = np.column_stack([-r1 * np.cos(t1), -r1 * np.sin(t1)])
    points = np.vstack([c0, c1]) + rng.normal(0, noise * 0.35, size=(n_points, 2))
    labels = np.concatenate([np.zeros(n0, dtype=int), np.ones(n1, dtype=int)])
    return _standardise(points), labels


def make_xor_data(n_points=200, noise=0.25, seed=0):
    """Four Gaussian quadrants arranged in an XOR checkerboard."""
    rng = np.random.default_rng(seed)
    centers = np.array([[-1.2, -1.2], [1.2, 1.2], [-1.2, 1.2], [1.2, -1.2]])
    center_labels = np.array([0, 0, 1, 1])
    idx = rng.integers(0, 4, size=n_points)
    points = centers[idx] + rng.normal(0, 0.35 + noise, size=(n_points, 2))
    return _standardise(points), center_labels[idx]


def load_classic_dataset(name):
    """Load a classic scikit-learn dataset projected to 2D with binary labels."""
    if name == "Iris (2D)":
        raw = load_iris()
        # Versicolor vs Virginica/Setosa -> Setosa (0) vs non-Setosa or Versicolor (1) vs Virginica (0)
        mask = raw.target != 0
        x = _standardise(raw.data[mask])
        y = (raw.target[mask] == 2).astype(int)
        proj = PCA(n_components=2, random_state=0).fit_transform(x)
        return _standardise(proj), y, ["PC1 (Iris)", "PC2 (Iris)"]
    if name == "Breast Cancer (2D)":
        raw = load_breast_cancer()
        x = _standardise(raw.data)
        y = (raw.target == 0).astype(int)  # 1 = malignant, 0 = benign
        proj = PCA(n_components=2, random_state=0).fit_transform(x)
        return _standardise(proj), y, ["PC1 (Cancer)", "PC2 (Cancer)"]
    # Wine (2D)
    raw = load_wine()
    x = _standardise(raw.data)
    y = (raw.target == 0).astype(int)
    proj = PCA(n_components=2, random_state=0).fit_transform(x)
    return _standardise(proj), y, ["PC1 (Wine)", "PC2 (Wine)"]


def make_cluster_data(kind="Three groups", n_points=200, seed=0):
    """Two features and no labels for clustering experiments."""
    if kind == "Moons":
        points, _ = make_moons(n_points, noise=0.07, random_state=seed)
    elif kind == "Circles":
        points, _ = make_circles(n_points, noise=0.05, factor=0.48, random_state=seed)
    elif kind == "Moons + outliers":
        rng = np.random.default_rng(seed)
        n_out = max(8, n_points // 12)
        moons, _ = make_moons(n_points - n_out, noise=0.06, random_state=seed)
        moons = _standardise(moons)
        outliers = rng.uniform(-2.6, 2.6, size=(n_out, 2))
        return np.vstack([moons, outliers])
    else:
        spread = 2.2 if kind == "Overlapping groups" else 0.8
        points, _ = make_blobs(n_points, centers=3, cluster_std=spread, random_state=seed)
        if kind == "Stretched groups":
            points = points @ np.array([[0.6, -0.6], [-0.4, 0.85]])
    return _standardise(points)


def make_polynomial_data(kind="Sine wave", n_points=40, noise=0.35, seed=0):
    """1D regression data with a known smooth true curve on [-3, 3]."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-3.0, 3.0, n_points)

    def true_fn(values):
        values = np.asarray(values, dtype=float)
        if kind == "Sine wave":
            return np.sin(1.2 * values)
        if kind == "Cubic":
            return 0.15 * values ** 3 - 0.6 * values
        return 0.5 * values + 0.3

    y = true_fn(x) + noise * rng.standard_normal(n_points)
    return x, y, true_fn


def make_pca_data(kind="Correlated 3D cloud", n_points=180, noise=0.25, seed=0):
    """Synthetic 3D or 6D data with structured variance for PCA."""
    rng = np.random.default_rng(seed)
    if kind == "Correlated 3D cloud":
        t = rng.normal(0, 1.5, n_points)
        u = rng.normal(0, 0.5, n_points)
        raw = np.column_stack([
            t + noise * rng.standard_normal(n_points),
            0.8 * t + u + noise * rng.standard_normal(n_points),
            -0.6 * t + 0.5 * u + noise * rng.standard_normal(n_points),
        ])
        labels = (t > 0).astype(int)
    elif kind == "Flat pancake in 3D":
        u = rng.normal(0, 1.5, n_points)
        v = rng.normal(0, 1.0, n_points)
        raw = np.column_stack([
            u + 0.2 * v,
            -0.3 * u + v,
            0.4 * u + 0.35 * v + noise * 0.4 * rng.standard_normal(n_points),
        ])
        labels = (u + v > 0).astype(int)
    elif kind == "Three 3D clusters":
        raw, labels = make_blobs(
            n_points,
            n_features=3,
            centers=[[-2.5, -1.5, 1.0], [2.5, 1.5, -0.5], [0.0, 2.5, 2.0]],
            cluster_std=0.4 + 1.4 * noise,
            random_state=seed,
        )
    else:  # Noisy 6D features
        z = rng.normal(0, 1.4, size=(n_points, 2))
        mixing = np.array([
            [1.0, 0.2, -0.8, 0.7, 0.1, -0.5],
            [0.1, 1.0, 0.6, -0.4, 0.9, 0.5],
        ])
        raw = z @ mixing + noise * rng.standard_normal((n_points, 6))
        labels = (z[:, 0] > 0).astype(int)
    return _standardise(raw), labels


def make_imbalanced_data(n_points=400, positive_rate=0.10, separation=1.4, noise=0.8, seed=0):
    """2D binary classification dataset with tunable class imbalance."""
    rng = np.random.default_rng(seed)
    n_pos = max(10, int(round(n_points * positive_rate)))
    n_neg = n_points - n_pos
    neg = rng.normal(loc=[-separation / 2, -0.2], scale=noise, size=(n_neg, 2))
    pos = rng.normal(loc=[separation / 2, 0.3], scale=noise, size=(n_pos, 2))
    points = np.vstack([neg, pos])
    labels = np.concatenate([np.zeros(n_neg, dtype=int), np.ones(n_pos, dtype=int)])
    order = rng.permutation(n_points)
    return _standardise(points[order]), labels[order]
