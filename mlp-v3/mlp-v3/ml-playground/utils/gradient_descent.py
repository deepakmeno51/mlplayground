"""Linear regression trained by gradient descent, written out by hand."""
import numpy as np
import pandas as pd


def gradient_descent(x, y, learning_rate, iterations):
    """Fit y = m*x + b and return m, b and the MSE after every iteration."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    m, b = 0.0, 0.0                                    # start with a flat line at zero
    history = [(m, b, float(np.mean(y ** 2)))]

    for _ in range(iterations):
        errors = (m * x + b) - y                       # prediction minus truth
        gradient_m = 2 * np.mean(errors * x)           # d(MSE)/dm
        gradient_b = 2 * np.mean(errors)               # d(MSE)/db
        next_m = m - learning_rate * gradient_m        # step downhill
        next_b = b - learning_rate * gradient_b
        mse = float(np.mean((next_m * x + next_b - y) ** 2))
        if not np.isfinite(mse):                       # overflowed: stop before NaN/Inf leaks in
            break
        m, b = next_m, next_b
        history.append((m, b, mse))
        if mse > 1e12:                                 # diverged: stop before overflow
            break

    return pd.DataFrame(history, columns=["slope", "intercept", "mse"])


def largest_stable_learning_rate(x):
    """Above this rate, gradient descent on these x values overshoots more on every step."""
    x = np.asarray(x, dtype=float)
    curvature = 2 * np.array([[np.mean(x ** 2), np.mean(x)], [np.mean(x), 1.0]])
    return float(2 / np.linalg.eigvalsh(curvature).max())
