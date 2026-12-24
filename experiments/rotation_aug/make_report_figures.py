"""Report figures for the augmentation experiment. Reads saved results only; recomputes nothing.

Run from anywhere: .venv/bin/python experiments/rotation_aug/make_report_figures.py
Writes figures/fig6_aug_synergy.png and figures/fig7_aug_variants.png in the repo root.
"""
import sys
sys.dont_write_bytecode = True   # importing from src/ must not touch its __pycache__

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from torchvision import transforms

from aug_utils import RESULTS, ROOT, dihedral
from src.data import C_COL, IMAGES_DIR, MHISTDataset, load_splits

FIGURES = ROOT / "figures"

# Same style as notebooks/results.ipynb
LABEL = {"l2d": "L2D", "chow_fixed": "Chow (fixed λ)"}
COLOR = {"l2d": "#257de0", "chow_fixed": "#f47230"}
MARKER = {"l2d": "o", "chow_fixed": "s"}
INK, MUTED = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e7e7e7", "grid.linewidth": 0.8, "axes.edgecolor": "#c2c2c2", "axes.axisbelow": True,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED, "text.color": INK,
                     "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})

RUNS = {"main": (ROOT / "results/summary.csv", "-"), "augmented": (RESULTS / "summary.csv", "--")}
# H1b threshold: smallest sigma where the gap's CI lies entirely below 0
EXPECTED = {("main", "l2d"): 0.3, ("main", "chow_fixed"): 0.3,
            ("augmented", "l2d"): 0.5, ("augmented", "chow_fixed"): 0.3}


def synergy_figure():
    data = {}
    for run, (path, _) in RUNS.items():
        summary = pd.read_csv(path)
        for system in LABEL:
            d = summary[summary.system == system].set_index("sigma").sort_index()
            data[run, system] = d
            found = d.index[d.synergy_gap_hi < 0].min()
            assert found == EXPECTED[run, system], f"{run} {system}: threshold {found} in the CSV"

    fig, ax = plt.subplots(figsize=(8, 5.4))
    ax.axhline(0, color=INK, lw=1)
    for x, text in [(0.3, "H1b threshold 0.3\nmain: L2D, Chow\naugmented: Chow"),
                    (0.5, "H1b threshold 0.5\naugmented: L2D")]:
        ax.axvline(x, color=MUTED, lw=1, ls=":")
        ax.annotate(text, (x, 1), xycoords=("data", "axes fraction"), xytext=(-5, -2),
                    textcoords="offset points", ha="right", va="top", fontsize=9,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1))

    for (run, system), d in data.items():
        ax.fill_between(d.index, d.synergy_gap_lo, d.synergy_gap_hi, color=COLOR[system], alpha=0.12, lw=0)
    for (run, system), d in data.items():
        aug = run == "augmented"
        ax.plot(d.index, d.synergy_gap, color=COLOR[system], lw=2, ls=RUNS[run][1], zorder=3)
        # hollow markers for the augmented run
        ax.plot(d.index, d.synergy_gap, ls="", marker=MARKER[system], ms=6, zorder=4,
                color="white" if aug else COLOR[system], markeredgecolor=COLOR[system] if aug else "white",
                markeredgewidth=1.5 if aug else 1)
        # main L2D and augmented Chow end at the same value, so their labels are nudged apart
        dy = {("main", "l2d"): 7, ("augmented", "chow_fixed"): -7}.get((run, system), 0)
        ax.annotate(f"{LABEL[system]}, {run}", (d.index[-1], d.synergy_gap.iloc[-1]), xytext=(9, dy),
                    textcoords="offset points", va="center", fontsize=9)

    sigmas = data["main", "l2d"].index
    ax.set_xticks(sigmas, [f"{s:g}" for s in sigmas], rotation=60)
    ax.set_ylim(top=0.056)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("stain shift sigma")
    ax.set_ylabel("team acc − max(classifier, pathologist)")
    ax.set_title("Synergy gap under stain shift, with and without rotation/flip augmentation", loc="left", fontsize=11)
    handles = [Line2D([], [], color=COLOR[s], lw=2, ls=ls, marker=MARKER[s], ms=6,
                      markerfacecolor="white" if run == "augmented" else COLOR[s],
                      markeredgecolor=COLOR[s] if run == "augmented" else "white", label=f"{LABEL[s]}, {run}")
               for run, (_, ls) in RUNS.items() for s in LABEL]
    handles.append(Patch(color=MUTED, alpha=0.2, lw=0, label="95% CI"))
    ax.legend(handles=handles, loc="lower left", fontsize=9, handlelength=3.2)
    fig.savefig(FIGURES / "fig6_aug_synergy.png")
    plt.close(fig)


def variants_figure(idx=0):
    """The 8 variants of training image `idx`, made by the same function as the experiment."""
    train_df, _, _ = load_splits()
    img = MHISTDataset(train_df, IMAGES_DIR, transforms.ToTensor())[idx][0]
    row = train_df.iloc[idx]
    fig, axes = plt.subplots(2, 4, figsize=(9, 5.6))
    for k, ax in enumerate(axes.flat):
        ax.imshow(dihedral(img, k).permute(1, 2, 0).numpy())
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        rotation = f"{90 * (k % 4)}°"
        ax.set_title(("flip + " if k >= 4 else "") + rotation + (" (original)" if k == 0 else ""), fontsize=10)
    fig.suptitle("The 8 rotation/flip variants of one training image", fontsize=11)
    fig.text(0.5, 0.01, "Flip is horizontal and applied before rotation. Rotations are counterclockwise.",
             ha="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=2)
    fig.savefig(FIGURES / "fig7_aug_variants.png")
    plt.close(fig)
    print("fig7 image:", row["Image Name"], row["Majority Vote Label"], f"{row[C_COL]}/7 SSA votes")


if __name__ == "__main__":
    synergy_figure()
    variants_figure()
