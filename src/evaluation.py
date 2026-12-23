"""Bootstrap metrics. W is (B, N): how often each of N images appears in each of B resamples.
Every function returns one value per resample. A row of ones gives the plain metric."""
import numpy as np


def bootstrap_counts(n, n_boot, seed):
    """Row 0 is the original sample (all ones), followed by n_boot resamples with replacement."""
    rng = np.random.default_rng(seed)
    draws = [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(n_boot)]
    return np.vstack([np.ones(n), *draws]).astype(np.float64)


def accuracy(W, y, pred):
    return W @ (y == pred) / W.sum(1)


def recall(W, y, pred, label):
    return W @ ((y == label) & (pred == label)) / (W @ (y == label))


def balanced_accuracy(W, y, pred):
    return (recall(W, y, pred, 0) + recall(W, y, pred, 1)) / 2


def ece(W, y, pred, confidence, n_bins=15):
    """Expected calibration error of the top-class confidence, equal-width bins on (0, 1]."""
    bins = np.clip(np.ceil(confidence * n_bins).astype(int) - 1, 0, n_bins - 1)
    gap = (pred == y) - confidence
    return sum(np.abs(W @ (gap * (bins == b))) for b in range(n_bins)) / W.sum(1)
