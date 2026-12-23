"""Heads on frozen embeddings. The classifier (2 outputs) and the L2D model
(3 outputs) use the same architecture and the same training function.

loss_fn(logits, idx) returns a scalar loss for the training rows idx.
"""
import copy

import torch
from torch import nn


def make_head(arch, out_dim, seed, in_dim=512, hidden=256, dropout=0.2):
    torch.manual_seed(seed)
    if arch == "linear":
        return nn.Linear(in_dim, out_dim)
    if arch == "mlp":
        return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                             nn.Linear(hidden, out_dim))
    raise ValueError(f"unknown arch {arch!r}")


def weight_decay_from_C(C, n_train):
    """Weight decay that makes a 2-output softmax head match sklearn LogisticRegression(C).

    sklearn minimises mean CE + ||w||^2 / (2*C*n). At the softmax optimum the two
    weight rows are -w/2 and +w/2, so (wd/2)*||W||^2 = wd*||w||^2/4, giving wd = 2/(C*n).
    """
    return 2 / (C * n_train)


def train_linear(head, X, loss_fn, weight_decay, max_iter=2000):
    """Full-batch L-BFGS on loss + L2 penalty (weights only, as in sklearn). Convex, no early stopping."""
    idx = torch.arange(len(X), device=X.device)
    opt = torch.optim.LBFGS(head.parameters(), max_iter=max_iter, tolerance_grad=1e-6,
                            tolerance_change=1e-10, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = loss_fn(head(X), idx) + 0.5 * weight_decay * head.weight.square().sum()
        loss.backward()
        return loss

    head.train()
    opt.step(closure)
    return head.eval()


def train_mlp(head, X, loss_fn, val_score, seed, lr=1e-3, weight_decay=1e-4,
              max_epochs=200, patience=20, batch_size=64):
    """Adam with early stopping: keeps the weights with the best val_score(head)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_epoch, best_state = -float("inf"), 0, None
    for epoch in range(1, max_epochs + 1):
        head.train()
        for idx in torch.randperm(len(X), generator=gen).split(batch_size):
            idx = idx.to(X.device)
            opt.zero_grad()
            loss_fn(head(X[idx]), idx).backward()
            opt.step()
        head.eval()
        score = val_score(head)
        if score > best:
            best, best_epoch, best_state = score, epoch, copy.deepcopy(head.state_dict())
        elif epoch - best_epoch >= patience:
            break
    head.load_state_dict(best_state)
    return head.eval(), best_epoch
