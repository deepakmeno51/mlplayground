import numpy as np


def mean_squared_error(x, y, slope, intercept):
    """Average of the squared vertical distances between the points and the line."""
    predictions = slope * np.asarray(x) + intercept
    return float(np.mean((np.asarray(y) - predictions) ** 2))


def best_fit_line(x, y):
    """The least-squares line: no other straight line has a lower MSE on these points."""
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept)
