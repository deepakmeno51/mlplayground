# ML Playground

> **Understand the machine. Not just the output.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.50%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/)

**ML Playground** is an interactive web application with **14 hands-on machine learning labs** built on synthetic data, classic `scikit-learn` datasets, and user-uploaded CSVs. Every thumbnail on the home screen and every chart inside each lab is computed live by the underlying algorithm.

**[Launch Live Demo](https://ml-playground.streamlit.app)** *(update with your Streamlit Community Cloud URL)*

---

## Highlights

* **Live Algorithm Animations:** Play, pause, and step through hand-written **Gradient Descent** iterations, **K-Means** centroid updates, and **Gradient Boosting** rounds using `@st.fragment(run_every=...)`.
* **Break Feature Scaling Demos:** Toggle `×100` scaling on Feature 1 in **KNN**, **SVM**, **PCA**, **Ridge/Lasso**, and **Model Arena** to watch distance-, margin-, and variance-based models break while tree ensembles stay unaffected.
* **Proper Evaluation Discipline:** Switch hyperparameter curves from test-set tuning to **5-fold cross-validation** with shaded `mean ± 1 std` bands, or explore **ROC vs. Precision-Recall** curves under severe class imbalance.
* **Interactive Point Inspection & Outliers:** Click any point in **Decision Trees** to trace its exact root-to-leaf split path, and inject extreme outliers in **Linear Regression** and **Ridge/Lasso** to observe OLS sensitivity.
* **Your Own Data:** Run classification labs and **Model Arena** on synthetic shapes (`Moons`, `Circles`, `Two blobs`, `Spiral`, `XOR`), classic 2D-projected datasets (`Iris`, `Breast Cancer`, `Wine`), or any uploaded CSV.
* **Built-In Challenges & Copyable Code:** Solve 13 guided tuning challenges tracked by a live progress bar, and expand the **Copy Python code** panel in any lab to grab a standalone snippet reflecting your exact slider settings.
* **Responsive Architecture:** Expensive hyperparameter sweeps are cached via `@st.cache_data`, and display/query controls are isolated with `@st.fragment` to avoid redundant model refits.

---

## The 14 Interactive Labs

### Supervised Learning

| # | Lab | What You Explore |
| :-: | :--- | :--- |
| 1 | **Linear Regression** | Fit a line by hand, inject outliers, and animate hand-written gradient descent with stability-limit warnings. |
| 2 | **Ridge & Lasso** | Fit polynomials (degree 1–12), compare L2 vs. L1 shrinkage, watch Lasso zero out weights, and inspect weight paths across $\alpha$. |
| 3 | **Decision Trees** | Compare Gini vs. Entropy, visualize the tree structure, and click any point on the boundary plot to trace its exact decision path. |
| 4 | **Random Forest** | Compare an ensemble against a single tree, inspect out-of-bag (OOB) accuracy, and view the accuracy distribution across individual trees. |
| 5 | **Gradient Boosting** | Switch between **XGBoost** (level-wise) and **LightGBM** (leaf-wise), animate boosting rounds, and monitor test log loss. |
| 6 | **K-Nearest Neighbours** | Test Euclidean, Manhattan, and Chebyshev metrics, drag a live query star to see neighbour votes, and break feature scaling. |
| 7 | **Logistic Regression** | Tune L2 regularisation and decision thresholds with an instant confusion matrix and score-to-sigmoid probability plot. |
| 8 | **Support Vector Machines** | Switch between `rbf`, `linear`, and `poly` kernels, toggle $\pm 1$ margin contours and circled support vectors, and sweep $C$. |
| 9 | **Mini Neural Network (MLP)** | Configure 1–2 hidden layers, neuron counts, and activations (`relu`, `tanh`, `logistic`) on `Spiral` and `XOR`, with a loss curve and learned-weight topology graph. |

### Unsupervised Learning & Evaluation

| # | Lab | What You Explore |
| :-: | :--- | :--- |
| 10 | **K-Means** | Animate Lloyd's algorithm step-by-step, compare `k-means++` vs. `random` starts against a best-of-10 benchmark, and read the Elbow chart. |
| 11 | **DBSCAN vs. K-Means** | Contrast density-based clustering against K-Means on `Moons` and `Circles`, isolate `-1` noise points, and pick `eps` with a $k$-distance knee plot. |
| 12 | **Principal Component Analysis** | Compress 3D and 6D clouds, inspect interactive 3D principal axes and reconstructions, and target 90% explained variance on the scree plot. |
| 13 | **ROC & PR Curves** | Vary positive-class prevalence from 5% to 50% to see why accuracy and AUROC can mislead while Precision-Recall exposes false positives. |

### Head-to-Head Comparison

| # | Lab | What You Explore |
| :-: | :--- | :--- |
| 14 | **Model Arena** | Pit 2 or 3 classifiers side by side on the exact same dataset, comparing decision boundaries, train/test overfit gap, and fit time (ms). |

---

## Project Structure

```text
ml-playground/
├── app.py                        # Multi-page Streamlit navigation & sidebar challenge tracker
├── home.py                       # Landing page with live algorithm-computed SVG thumbnails
├── requirements.txt              # Python dependencies
├── pytest.ini                    # Pytest configuration
├── .streamlit/
│   └── config.toml               # Custom light/navy theme & minimal toolbar config
├── experiments/
│   ├── linear_regression.py      # Hand-written GD + outlier injection + Play/Pause
│   ├── regularized_linear.py     # Ridge (L2), Lasso (L1), OLS, weight paths
│   ├── decision_tree.py          # Interactive point-click decision path tracing
│   ├── random_forest.py          # Bagging, OOB score, tree accuracy histogram
│   ├── gradient_boosting.py      # XGBoost & LightGBM with automatic sklearn fallback
│   ├── kmeans.py                 # Animated Lloyd's iterations + cached Elbow chart
│   ├── dbscan.py                 # DBSCAN vs. K-Means + k-distance elbow plot
│   ├── knn.py                    # Fragment-isolated query star + distance metrics
│   ├── logistic_regression.py    # Sigmoid mapping, threshold tuning, confusion matrix
│   ├── svm.py                    # Kernel trick, ±1 margins, support vector highlights
│   ├── neural_network.py         # MLP on Spiral/XOR + weight topology visualization
│   ├── pca.py                    # Interactive 3D PC axes, reconstruction & scree plot
│   ├── evaluation_metrics.py     # Imbalanced data, ROC (AUROC) vs. PR (AP) curves
│   └── model_arena.py            # Side-by-side 2–3 model comparison scoreboard
├── utils/
│   ├── data.py                   # Synthetic generators, classic sklearn loaders, scaling
│   ├── gradient_descent.py       # Pure-NumPy gradient descent & stability threshold
│   ├── metrics.py                # MSE & least-squares helpers
│   ├── plots.py                  # Shared Plotly styling, decision boundaries, CV bands
│   ├── thumbnails.py             # Live SVG generator for all 14 home-page cards
│   └── ui.py                     # Shared data/CSV controls, progress tracker, code snippets
└── tests/
    └── test_experiments.py       # Unit tests & Streamlit AppTest smoke suite for all 14 labs
