# ML Playground

Learn machine learning by experimenting. Fourteen interactive labs featuring live animations,
5-fold cross-validation, broken feature-scaling demos, classic sklearn & CSV datasets,
challenge progress tracking, and copyable Python code:

1. Linear Regression (hand-written gradient descent + outlier injection + Play/Pause)
2. Regularized Linear Models (Ridge & Lasso)
3. Decision Trees (click any point to trace its decision path)
4. Random Forest
5. Gradient Boosting (XGBoost / LightGBM + round animation)
6. K-Means (Play/Pause centroid animation)
7. DBSCAN vs. K-Means
8. K-Nearest Neighbours
9. Logistic Regression
10. Support Vector Machines (SVM)
11. Mini Neural Network (MLP)
12. Principal Component Analysis (PCA)
13. Evaluation Metrics & Class Imbalance (ROC & PR curves)
14. Model Arena (side-by-side classifier comparison)

## Run it (Linux, no sudo needed)

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    streamlit run app.py

## Test it

    python -m pytest
