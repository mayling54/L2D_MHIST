"""Metrics reported for every classifier, pathologist and team."""
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score


def report(y, pred):
    """Accuracy (primary), balanced accuracy and SSA recall (secondary)."""
    return {"acc": accuracy_score(y, pred), "bal_acc": balanced_accuracy_score(y, pred),
            "ssa_recall": recall_score(y, pred, pos_label=1)}


def team_accuracy(y, pred, m, defer):
    """mean((1-r)*1[pred=y] + r*1[m=y]), with r = 1 where the case is deferred."""
    r = defer.astype(float)
    return float(((1 - r) * (pred == y) + r * (m == y)).mean())
