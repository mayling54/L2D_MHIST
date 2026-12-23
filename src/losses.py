"""Mozannar & Sontag (2020) L2D loss and decision rule, copied from notebooks/3_training.ipynb."""
import torch.nn.functional as F


def l2d_loss(logits, y, m):
    """logits: (N,3) = [g_HP, g_SSA, g_defer]; y, m: (N,) in {0,1}"""
    log_p = F.log_softmax(logits, dim=1)
    classify = -log_p.gather(1, y.unsqueeze(1)).squeeze(1)
    defer = -(m == y).float() * log_p[:, 2]   # only where the pathologist is right
    return (classify + defer).mean()


def l2d_decide(logits):
    """Return pred (argmax of the two classes) and defer (g_defer >= best class score)."""
    best_class, pred = logits[:, :2].max(dim=1)
    return pred, logits[:, 2] >= best_class
