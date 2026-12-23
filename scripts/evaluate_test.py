"""Evaluate all systems on the clean and stain-shifted test sets.

Usage: python scripts/evaluate_test.py

Reads results/seed{k}/ and the test embeddings. Writes to results/:
  records.parquet         one row per (seed, sigma, system, image)
  summary.csv             metrics per (system, sigma), 5-seed mean with 95% bootstrap CI
  paired_differences.csv  team accuracy differences between systems, same resamples
  chow_lambdas.csv        fixed and oracle Chow lambdas
  summary_table.tex       LaTeX table (needs booktabs)

In records, pred is the system's own class prediction and m the pathologist's; the
final answer is m where defer is true, else pred. For the pathologist alone, pred = m
and every case counts as deferred.

CIs resample test images only, using the same resamples for every seed, sigma and
system. Seeds, trained heads and Chow thresholds are held fixed.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.chow import calibrate_lambda, chow_defer
from src.evaluation import accuracy, balanced_accuracy, bootstrap_counts, ece, recall
from src.heads import make_head
from src.losses import l2d_decide

RESULTS = ROOT / "results"
DEVICE = "mps"
SEEDS = [0, 1, 2, 3, 4]
SIGMAS = [0, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5]
SYSTEMS = ["classifier", "pathologist", "l2d", "chow_fixed", "chow_oracle"]
N_BOOT, BOOT_SEED = 1000, 0
PAIRS = [("l2d", "chow_fixed"), ("l2d", "chow_oracle"), ("chow_fixed", "chow_oracle"), ("l2d", "classifier"),
         ("chow_fixed", "classifier"), ("l2d", "pathologist"), ("chow_fixed", "pathologist")]


def load_test(sigma, seed):
    name = "test_sigma0" if sigma == 0 else f"test_sigma{sigma}_seed{seed}"
    with np.load(ROOT / "embeddings" / f"{name}.npz", allow_pickle=True) as d:
        return {k: d[k] for k in ("X", "y", "c", "names")}


def load_head(seed, name, out_dim, arch):
    head = make_head("mlp", out_dim, seed, **arch)
    head.load_state_dict(torch.load(RESULTS / f"seed{seed}" / f"{name}.pt"))
    return head.eval().to(DEVICE)


@torch.no_grad()
def model_outputs(clf, l2d, X):
    clf_conf, clf_pred = clf(X).cpu().double().softmax(1).max(1)
    logits = l2d(X)
    l2d_pred, l2d_defer = l2d_decide(logits)
    l2d_conf = logits[:, :2].cpu().double().softmax(1).max(1).values   # class logits only
    return [t.cpu().numpy() for t in (clf_pred, clf_conf, l2d_pred, l2d_conf, l2d_defer)]


def build_records(cfg):
    arch = dict(hidden=cfg["classifier_layers"][1], dropout=cfg["dropout"])
    ref = load_test(0, 0)
    frames, lambdas = [], []
    for seed in SEEDS:
        folder = RESULTS / f"seed{seed}"
        scaler = joblib.load(folder / "scaler.joblib")
        clf, l2d = load_head(seed, "classifier", 2, arch), load_head(seed, "l2d", 3, arch)
        lam = json.loads((folder / "chow.json").read_text())["lambda"]
        with np.load(folder / "experts.npz") as e:
            m, m_names = e["test"], e["test_names"]
        for sigma in SIGMAS:
            d = load_test(sigma, seed)
            assert np.array_equal(d["names"].astype(str), m_names), "image order differs from the saved pathologist"
            assert np.array_equal(d["y"], ref["y"]) and np.array_equal(d["c"], ref["c"])
            X = torch.tensor(scaler.transform(d["X"]).astype(np.float32), device=DEVICE)
            clf_pred, clf_conf, l2d_pred, l2d_conf, l2d_defer = model_outputs(clf, l2d, X)
            lam_oracle = calibrate_lambda(clf_conf, l2d_defer.mean())
            lambdas.append({"seed": seed, "sigma": sigma, "lambda_fixed": lam, "lambda_oracle": lam_oracle})
            never, always = np.zeros(len(m), bool), np.ones(len(m), bool)
            for system, pred, defer, conf in [
                ("classifier", clf_pred, never, clf_conf),
                ("pathologist", m, always, np.full(len(m), np.nan)),
                ("l2d", l2d_pred, l2d_defer, l2d_conf),
                ("chow_fixed", clf_pred, chow_defer(clf_conf, lam), clf_conf),
                ("chow_oracle", clf_pred, chow_defer(clf_conf, lam_oracle), clf_conf),
            ]:
                frames.append(pd.DataFrame({"seed": seed, "sigma": float(sigma), "system": system, "name": m_names,
                                            "y": d["y"], "c": d["c"], "m": m, "pred": pred, "defer": defer,
                                            "confidence": conf}))
    return pd.concat(frames, ignore_index=True), pd.DataFrame(lambdas)


def evaluate(records):
    """Return (summary, paired differences). Metrics are computed per seed, then averaged."""
    W = bootstrap_counts(records.name.nunique(), N_BOOT, BOOT_SEED)
    groups = {k: g for k, g in records.groupby(["system", "sigma", "seed"])}

    def summarise(boot):
        lo, hi = np.percentile(boot[1:], [2.5, 97.5])
        return boot[0], lo, hi

    rows, pairs = [], []
    for sigma in map(float, SIGMAS):
        team = {}
        for system in SYSTEMS:
            per_seed = []
            for seed in SEEDS:
                g = groups[system, sigma, seed]
                y, m, pred, defer = (g[k].to_numpy() for k in ("y", "m", "pred", "defer"))
                final = np.where(defer, m, pred)
                clf = groups["classifier", sigma, seed]["pred"].to_numpy()
                acc = accuracy(W, y, final)
                metrics = {"team_acc": acc, "deferral_rate": W @ defer / W.sum(1),
                           "balanced_acc": balanced_accuracy(W, y, final), "ssa_recall": recall(W, y, final, 1),
                           "synergy_gap": acc - np.maximum(accuracy(W, y, clf), accuracy(W, y, m))}
                if system != "pathologist":
                    metrics["classifier_acc"] = accuracy(W, y, pred)
                    metrics["ece"] = ece(W, y, pred, g["confidence"].to_numpy())
                per_seed.append(metrics)
            means = {k: np.mean([p[k] for p in per_seed], axis=0) for k in per_seed[0]}
            team[system] = means["team_acc"]
            row = {"system": system, "sigma": sigma}
            for k, boot in means.items():
                row[k], row[f"{k}_lo"], row[f"{k}_hi"] = summarise(boot)
            expert, rate = team.get("pathologist"), means["deferral_rate"]
            if expert is not None:   # filled in below for the classifier, which is processed first
                row["semi_automation"] = bool(team[system][0] >= expert[0] and rate[0] < 1)
            rows.append(row)
        rows[-len(SYSTEMS)]["semi_automation"] = bool(team["classifier"][0] >= team["pathologist"][0])
        for a, b in PAIRS:
            diff, lo, hi = summarise(team[a] - team[b])
            pairs.append({"a": a, "b": b, "sigma": sigma, "diff": diff, "lo": lo, "hi": hi})
    return pd.DataFrame(rows), pd.DataFrame(pairs)


NAMES = {"classifier": "Classifier alone", "pathologist": "Pathologist alone", "l2d": "L2D team",
         "chow_fixed": r"Chow team (fixed $\lambda$)", "chow_oracle": r"Chow team (oracle)$^\dagger$"}


def latex_table(summary):
    cols = [("team_acc", "Team acc."), ("deferral_rate", "Deferral"), ("classifier_acc", "Classifier acc."),
            ("balanced_acc", "Bal. acc."), ("ssa_recall", "SSA recall"), ("ece", "ECE"), ("synergy_gap", "Synergy gap")]

    def cell(r, k):
        if pd.isna(r[k]) or (k == "deferral_rate" and r[k] in (0, 1)):
            return "--" if pd.isna(r[k]) else f"{r[k]:.0f}"
        return f"{r[k]:.3f} [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}]".replace("-", "$-$")

    lines = [r"% Requires \usepackage{booktabs,graphicx}", r"\begin{table}[t]", r"\centering",
             r"\caption{Test results under stain shift: mean over 5 seeds with 95\% bootstrap confidence intervals "
             r"(1000 resamples of test images). Classifier accuracy and ECE describe each system's own class predictions on all "
             r"images; balanced accuracy and SSA recall describe its final decisions. Semi-auto.: mean team accuracy is at "
             r"least the pathologist's and not every case is deferred. "
             r"$^\dagger$Secondary analysis: the threshold is re-chosen on each shifted test set to match L2D's deferral rate.}",
             r"\label{tab:stain-shift}", r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{ll" + "l" * len(cols) + "c}", r"\toprule",
             r"$\sigma$ & System & " + " & ".join(t for _, t in cols) + r" & Semi-auto. \\"]
    for sigma, g in summary.groupby("sigma"):
        lines.append(r"\midrule")
        for i, (_, r) in enumerate(g.iterrows()):
            lines.append(" & ".join([f"{sigma:g}" if i == 0 else "", NAMES[r.system], *(cell(r, k) for k, _ in cols),
                                     "yes" if r.semi_automation else "no"]) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""])


def main():
    cfg = yaml.safe_load((ROOT / "configs/head.yaml").read_text())
    records, lambdas = build_records(cfg)
    summary, pairs = evaluate(records)
    records.to_parquet(RESULTS / "records.parquet", index=False)
    summary.to_csv(RESULTS / "summary.csv", index=False)
    pairs.to_csv(RESULTS / "paired_differences.csv", index=False)
    lambdas.to_csv(RESULTS / "chow_lambdas.csv", index=False)
    (RESULTS / "summary_table.tex").write_text(latex_table(summary))
    print(f"{len(records):,} records, {len(summary)} summary rows -> {RESULTS.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
