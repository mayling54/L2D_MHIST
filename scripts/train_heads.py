"""Train the classifier and L2D heads, and calibrate Chow's rule on clean val.

Usage: python scripts/train_heads.py [--seeds 0 1 2 3 4]

Writes results/seed{k}/: classifier.pt, l2d.pt, scaler.joblib, chow.json,
experts.npz (val and test pathologist predictions), val_predictions.npz and
val_metrics.json. No model is evaluated on test here: the test file is read
only for the vote counts that the simulated pathologist needs.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.chow import calibrate_lambda, chow_defer
from src.expert import expert_split_seeds, sample_expert
from src.heads import make_head, train_mlp
from src.losses import l2d_decide, l2d_loss
from src.metrics import report, team_accuracy

DEVICE = "mps"


def load(name, keys=("X", "y", "c", "names")):
    with np.load(ROOT / "embeddings" / f"{name}.npz", allow_pickle=True) as d:
        return {k: d[k] for k in keys}


@torch.no_grad()
def classifier_outputs(head, X):
    """Return (pred, max softmax). float64 keeps very confident cases distinguishable."""
    conf, pred = head(X).cpu().double().softmax(1).max(1)
    return pred.numpy(), conf.numpy()


@torch.no_grad()
def l2d_outputs(head, X):
    pred, defer = l2d_decide(head(X))
    return pred.cpu().numpy(), defer.cpu().numpy()


def run_seed(seed, cfg, scaler, train, val, test):
    X, X_val = (torch.tensor(scaler.transform(d["X"]).astype(np.float32), device=DEVICE) for d in (train, val))
    y, y_val = torch.tensor(train["y"], device=DEVICE), val["y"]
    s = expert_split_seeds(seed)
    m = torch.tensor(sample_expert(train["c"], s["train"]), device=DEVICE)
    m_val, m_test = sample_expert(val["c"], s["val"]), sample_expert(test["c"], s["test"])

    arch = dict(hidden=cfg["classifier_layers"][1], dropout=cfg["dropout"])
    opt = {k: cfg[k] for k in ("lr", "weight_decay", "max_epochs", "patience", "batch_size")}

    clf, clf_epoch = train_mlp(
        make_head("mlp", 2, seed, **arch).to(DEVICE), X,
        lambda logits, idx: F.cross_entropy(logits, y[idx]),
        val_score=lambda h: (classifier_outputs(h, X_val)[0] == y_val).mean(), seed=seed, **opt)

    def val_team_acc(h):
        pred, defer = l2d_outputs(h, X_val)
        return team_accuracy(y_val, pred, m_val, defer)

    l2d, l2d_epoch = train_mlp(
        make_head("mlp", 3, seed, **arch).to(DEVICE), X,
        lambda logits, idx: l2d_loss(logits, y[idx], m[idx]),
        val_score=val_team_acc, seed=seed, **opt)

    clf_pred, conf = classifier_outputs(clf, X_val)
    l2d_pred, l2d_defer = l2d_outputs(l2d, X_val)
    lam = calibrate_lambda(conf, l2d_defer.mean())
    chow_def = chow_defer(conf, lam)

    clf_m, expert_m = report(y_val, clf_pred), report(y_val, m_val)
    best_alone = max(clf_m["acc"], expert_m["acc"])
    metrics = {"seed": seed, "clf_epoch": clf_epoch, "l2d_epoch": l2d_epoch,
               **{f"clf_{k}": v for k, v in clf_m.items()}, **{f"expert_{k}": v for k, v in expert_m.items()}}
    for name, pred, defer in [("l2d", l2d_pred, l2d_defer), ("chow", clf_pred, chow_def)]:
        team = report(y_val, np.where(defer, m_val, pred))
        acc = team_accuracy(y_val, pred, m_val, defer)
        metrics |= {f"{name}_team_acc": acc, f"{name}_team_bal_acc": team["bal_acc"],
                    f"{name}_team_ssa_recall": team["ssa_recall"],
                    f"{name}_deferral": float(defer.mean()), f"{name}_synergy_gap": acc - best_alone}

    out = ROOT / "results" / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    for name, head in [("classifier", clf), ("l2d", l2d)]:
        torch.save({k: v.cpu() for k, v in head.state_dict().items()}, out / f"{name}.pt")
    shutil.copy(ROOT / cfg["scaler"]["path"], out / "scaler.joblib")
    (out / "chow.json").write_text(json.dumps(
        {"lambda": lam, "rule": "defer if max softmax (float64) < 1 - lambda", "calibrated_on": "clean val",
         "target_deferral_rate": float(l2d_defer.mean()), "achieved_deferral_rate": float(chow_def.mean())}, indent=2))
    np.savez(out / "experts.npz", val=m_val, test=m_test,
             val_names=val["names"].astype(str), test_names=test["names"].astype(str))
    np.savez(out / "val_predictions.npz", y=y_val, c=val["c"], expert=m_val, clf_pred=clf_pred, clf_conf=conf,
             chow_defer=chow_def, l2d_pred=l2d_pred, l2d_defer=l2d_defer)
    (out / "val_metrics.json").write_text(json.dumps({k: v if isinstance(v, int) else float(v)
                                                      for k, v in metrics.items()}, indent=2))
    print(f"seed {seed}: classifier epoch {clf_epoch}, L2D epoch {l2d_epoch}, lambda {lam:.4f}, "
          f"val deferral L2D {l2d_defer.mean():.3f} / Chow {chow_def.mean():.3f} -> {out.relative_to(ROOT)}", flush=True)


def main():
    p = argparse.ArgumentParser(description="Train classifier and L2D heads.")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = p.parse_args()
    cfg = yaml.safe_load((ROOT / "configs/head.yaml").read_text())
    assert cfg["architecture"] == "mlp" and cfg["class_weight"] is None, "unexpected head config"
    scaler = joblib.load(ROOT / cfg["scaler"]["path"])
    train, val, test = load("train"), load("val"), load("test_sigma0", keys=("c", "names"))
    for seed in args.seeds:
        run_seed(seed, cfg, scaler, train, val, test)


if __name__ == "__main__":
    main()
