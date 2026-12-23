"""Simulated pathologist: predicts SSA with probability (SSA votes) / 7."""
import numpy as np

N_ANNOTATORS = 7


def sample_expert(c, seed):
    """Return m ~ Bernoulli(c/7) per image, in {0,1} (0 = HP, 1 = SSA)."""
    c = np.asarray(c)
    return (np.random.default_rng(seed).random(c.shape) < c / N_ANNOTATORS).astype(np.int64)


def expected_expert_acc(y, c):
    """Expected accuracy of sample_expert against y, averaged over images."""
    y, p = np.asarray(y), np.asarray(c) / N_ANNOTATORS
    return float(np.where(y == 1, p, 1 - p).mean())


def expert_split_seeds(experiment_seed):
    """Derive independent expert seeds for train, val and test from one experiment seed."""
    state = np.random.SeedSequence(experiment_seed).generate_state(3)
    return dict(zip(("train", "val", "test"), (int(s) for s in state)))
