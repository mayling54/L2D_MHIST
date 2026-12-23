"""Extract frozen ResNet-18 embeddings of the stain-shifted MHIST test set.

Usage: python scripts/extract_shifted.py [--sigmas 0.025 0.05 ...] [--seeds 0 1 ...] [--check-only]

First re-extracts the unshifted test set and stops if it does not reproduce
embeddings/test_sigma0.npz. That file is never overwritten.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import IMAGES_DIR, MHISTDataset, eval_tf, load_splits
from src.stain import HEDShift

EMB_DIR = ROOT / "embeddings"
DEVICE = "mps"
ATOL = 1e-4


def load_model():
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = torch.nn.Identity()   # outputs the 512-d embedding
    return model.eval().to(DEVICE)


@torch.no_grad()
def extract(model, ds):
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    feats, ys, cs = [], [], []
    for x, y, c, _ in loader:
        feats.append(model(x.to(DEVICE)).cpu().numpy())
        ys.append(y.numpy())
        cs.append(c.numpy())
    return {"X": np.concatenate(feats), "y": np.concatenate(ys),
            "c": np.concatenate(cs), "names": ds.df["Image Name"].values}


def check_sigma0(model, test_df):
    """Exit unless the sigma=0 extraction reproduces the saved test embeddings."""
    new = extract(model, MHISTDataset(test_df, IMAGES_DIR, eval_tf, HEDShift(0)))
    with np.load(EMB_DIR / "test_sigma0.npz", allow_pickle=True) as z:
        ref = {k: z[k] for k in z.files}
    problems = []
    for k in ("names", "y", "c"):
        if not np.array_equal(new[k], ref[k]):
            problems.append(f"{k} differ (values or order)")
    if new["X"].shape != ref["X"].shape:
        problems.append(f"X shape {new['X'].shape} vs saved {ref['X'].shape}")
    else:
        print(f"sigma=0 check: max |X - saved X| = {np.abs(new['X'] - ref['X']).max():.2e}")
        if not np.allclose(new["X"], ref["X"], atol=ATOL):
            problems.append(f"X not close at atol={ATOL}")
    if problems:
        sys.exit("sigma=0 check FAILED, nothing extracted: " + "; ".join(problems))
    print("sigma=0 check passed: X, y, c and name order match test_sigma0.npz")


def main():
    p = argparse.ArgumentParser(description="Extract stain-shifted test embeddings.")
    p.add_argument("--sigmas", type=float, nargs="+", default=[0.025, 0.05, 0.1, 0.2, 0.3, 0.5])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--check-only", action="store_true", help="run only the sigma=0 check")
    args = p.parse_args()
    if any(s <= 0 for s in args.sigmas):
        p.error("sigmas must be > 0 (sigma=0 is test_sigma0.npz)")

    model = load_model()
    _, _, test_df = load_splits()
    check_sigma0(model, test_df)
    if args.check_only:
        return

    print(f"\n{'file':<34}shape", flush=True)
    for sigma in args.sigmas:
        for seed in args.seeds:
            out = extract(model, MHISTDataset(test_df, IMAGES_DIR, eval_tf, HEDShift(sigma, seed)))
            path = EMB_DIR / f"test_sigma{sigma}_seed{seed}.npz"
            np.savez(path, **out)
            print(f"{path.name:<34}{out['X'].shape}", flush=True)


if __name__ == "__main__":
    main()
