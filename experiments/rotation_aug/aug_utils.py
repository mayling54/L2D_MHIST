"""Helpers for the rotation/flip augmentation experiment.

Reads the main pipeline's code and data, and writes only inside this folder.
"""
import copy
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import scripts.evaluate_test as main_eval
import scripts.train_heads as main_train
from src.chow import calibrate_lambda, chow_defer
from src.evaluation import accuracy, bootstrap_counts
from src.expert import expert_split_seeds, sample_expert
from src.heads import make_head
from src.losses import l2d_loss
from src.metrics import report, team_accuracy

EMBEDDINGS, RESULTS, FIGURES = HERE / "embeddings", HERE / "results", HERE / "figures"
DEVICE = "mps"
N_VARIANTS = 8
VARIANT_NAMES = [f"rot{90 * (k % 4)}" + ("_flip" if k >= 4 else "") for k in range(N_VARIANTS)]


def dihedral(img, k):
    """Variant k of a (3,H,W) image: horizontal flip if k >= 4, then rotation by 90 * (k % 4) degrees.
    Variant 0 is the original image."""
    if k >= 4:
        img = img.flip(-1)
    return torch.rot90(img, k % 4, dims=(-2, -1))


def train_mlp_aug(head, X_aug, loss_fn, val_score, seed, lr=1e-3, weight_decay=1e-4,
                  max_epochs=200, patience=20, batch_size=64, augment=True):
    """src.heads.train_mlp, except that each epoch every image uses one random variant.

    X_aug is (N, 8, D). Variants come from their own seeded generator, so batch order and
    dropout follow the same random streams as in the main pipeline. augment=False always
    uses variant 0, which makes this identical to src.heads.train_mlp.
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    variant_rng = np.random.default_rng([seed, 8])
    opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_epoch, best_state = -float("inf"), 0, None
    n = len(X_aug)
    for epoch in range(1, max_epochs + 1):
        head.train()
        variant = torch.from_numpy(variant_rng.integers(0, X_aug.shape[1], n) if augment
                                   else np.zeros(n, dtype=np.int64)).to(X_aug.device)
        for idx in torch.randperm(n, generator=gen).split(batch_size):
            idx = idx.to(X_aug.device)
            opt.zero_grad()
            loss_fn(head(X_aug[idx, variant[idx]]), idx).backward()
            opt.step()
        head.eval()
        score = val_score(head)
        if score > best:
            best, best_epoch, best_state = score, epoch, copy.deepcopy(head.state_dict())
        elif epoch - best_epoch >= patience:
            break
    head.load_state_dict(best_state)
    return head.eval(), best_epoch


def run_seed(seed, cfg, scaler, train_aug, val, test, out=None, augment=True):
    """scripts.train_heads.run_seed with augmented training data. Returns (classifier, l2d).
    Files are written only if `out` is given."""
    n, v, d = train_aug["X"].shape
    X = torch.tensor(scaler.transform(train_aug["X"].reshape(n * v, d)).astype(np.float32).reshape(n, v, d), device=DEVICE)
    X_val = torch.tensor(scaler.transform(val["X"]).astype(np.float32), device=DEVICE)
    y, y_val = torch.tensor(train_aug["y"], device=DEVICE), val["y"]
    s = expert_split_seeds(seed)
    m = torch.tensor(sample_expert(train_aug["c"], s["train"]), device=DEVICE)   # one prediction per image, shared by its variants
    m_val, m_test = sample_expert(val["c"], s["val"]), sample_expert(test["c"], s["test"])

    arch = dict(hidden=cfg["classifier_layers"][1], dropout=cfg["dropout"])
    opt = {k: cfg[k] for k in ("lr", "weight_decay", "max_epochs", "patience", "batch_size")}

    clf, clf_epoch = train_mlp_aug(
        make_head("mlp", 2, seed, **arch).to(DEVICE), X,
        lambda logits, idx: F.cross_entropy(logits, y[idx]),
        val_score=lambda h: (main_train.classifier_outputs(h, X_val)[0] == y_val).mean(),
        seed=seed, augment=augment, **opt)

    def val_team_acc(h):
        pred, defer = main_train.l2d_outputs(h, X_val)
        return team_accuracy(y_val, pred, m_val, defer)

    l2d, l2d_epoch = train_mlp_aug(
        make_head("mlp", 3, seed, **arch).to(DEVICE), X,
        lambda logits, idx: l2d_loss(logits, y[idx], m[idx]),
        val_score=val_team_acc, seed=seed, augment=augment, **opt)
    if out is None:
        return clf, l2d

    clf_pred, conf = main_train.classifier_outputs(clf, X_val)
    l2d_pred, l2d_defer = main_train.l2d_outputs(l2d, X_val)
    lam = calibrate_lambda(conf, l2d_defer.mean())
    chow_def = chow_defer(conf, lam)

    clf_m, expert_m = report(y_val, clf_pred), report(y_val, m_val)
    best_alone = max(clf_m["acc"], expert_m["acc"])
    metrics = {"seed": seed, "clf_epoch": clf_epoch, "l2d_epoch": l2d_epoch,
               **{f"clf_{k}": x for k, x in clf_m.items()}, **{f"expert_{k}": x for k, x in expert_m.items()}}
    for name, pred, defer in [("l2d", l2d_pred, l2d_defer), ("chow", clf_pred, chow_def)]:
        team, acc = report(y_val, np.where(defer, m_val, pred)), team_accuracy(y_val, pred, m_val, defer)
        metrics |= {f"{name}_team_acc": acc, f"{name}_team_bal_acc": team["bal_acc"],
                    f"{name}_team_ssa_recall": team["ssa_recall"],
                    f"{name}_deferral": float(defer.mean()), f"{name}_synergy_gap": acc - best_alone}

    out = Path(out).resolve()
    assert out.is_relative_to(HERE), "outputs must stay inside experiments/rotation_aug/"
    out.mkdir(parents=True, exist_ok=True)
    for name, head in [("classifier", clf), ("l2d", l2d)]:
        torch.save({k: x.cpu() for k, x in head.state_dict().items()}, out / f"{name}.pt")
    joblib.dump(scaler, out / "scaler.joblib")
    (out / "chow.json").write_text(json.dumps(
        {"lambda": lam, "rule": "defer if max softmax (float64) < 1 - lambda", "calibrated_on": "clean val",
         "target_deferral_rate": float(l2d_defer.mean()), "achieved_deferral_rate": float(chow_def.mean())}, indent=2))
    np.savez(out / "experts.npz", val=m_val, test=m_test,
             val_names=val["names"].astype(str), test_names=test["names"].astype(str))
    np.savez(out / "val_predictions.npz", y=y_val, c=val["c"], expert=m_val, clf_pred=clf_pred, clf_conf=conf,
             chow_defer=chow_def, l2d_pred=l2d_pred, l2d_defer=l2d_defer)
    (out / "val_metrics.json").write_text(json.dumps({k: x if isinstance(x, int) else float(x)
                                                      for k, x in metrics.items()}, indent=2))
    print(f"seed {seed}: classifier epoch {clf_epoch}, L2D epoch {l2d_epoch}, lambda {lam:.4f}, "
          f"val deferral L2D {l2d_defer.mean():.3f} / Chow {chow_def.mean():.3f}")
    return clf, l2d


def evaluate_augmented():
    """Run the main test evaluation on this folder's heads and save the outputs here.

    scripts.evaluate_test finds the heads through its RESULTS variable. Pointing that variable
    here (in memory only) reuses exactly the same evaluation code; it is restored afterwards.
    """
    cfg = main_train.yaml.safe_load((ROOT / "configs/head.yaml").read_text())
    original, main_eval.RESULTS = main_eval.RESULTS, RESULTS
    try:
        records, lambdas = main_eval.build_records(cfg)
    finally:
        main_eval.RESULTS = original
    summary, pairs = main_eval.evaluate(records)
    records.to_parquet(RESULTS / "records.parquet", index=False)
    summary.to_csv(RESULTS / "summary.csv", index=False)
    pairs.to_csv(RESULTS / "paired_differences.csv", index=False)
    lambdas.to_csv(RESULTS / "chow_lambdas.csv", index=False)
    return records, summary, pairs


COMPARED = ["team_acc", "deferral_rate", "classifier_acc", "synergy_gap"]


def seed_mean_bootstrap(records, system, sigma, W):
    """COMPARED metrics per resample, averaged over seeds. Column 0 of W's rows is the original sample."""
    per_seed = []
    for seed in sorted(records.seed.unique()):
        pick = lambda s: records[(records.system == s) & (records.sigma == sigma) & (records.seed == seed)]
        g, clf = pick(system), pick("classifier")
        y, m, pred, defer = (g[k].to_numpy() for k in ("y", "m", "pred", "defer"))
        team = accuracy(W, y, np.where(defer, m, pred))
        best = np.maximum(accuracy(W, y, clf["pred"].to_numpy()), accuracy(W, y, m))
        per_seed.append([team, W @ defer / W.sum(1), accuracy(W, y, pred), team - best])
    return dict(zip(COMPARED, np.mean(per_seed, axis=0)))
