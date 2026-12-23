"""Chow's rule: defer when the classifier's max softmax < 1 - lambda."""
import numpy as np


def chow_defer(confidence, lam):
    return np.asarray(confidence, dtype=np.float64) < 1 - lam


def calibrate_lambda(confidence, target_rate):
    """Lambda whose deferral rate on `confidence` is as close as possible to target_rate.

    The threshold sits halfway between neighbouring confidences. Tied
    confidences cannot be separated, so the achieved rate can differ slightly.
    """
    s = np.unique(np.asarray(confidence, dtype=np.float64))
    thresholds = np.concatenate([[s[0] / 2], (s[:-1] + s[1:]) / 2, [s[-1] + 1e-3]])
    lams = 1 - thresholds
    rates = np.array([chow_defer(confidence, lam).mean() for lam in lams])
    return float(lams[np.abs(rates - target_rate).argmin()])
