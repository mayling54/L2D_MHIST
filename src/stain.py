"""H&E stain shift by random perturbation in HED space (after Tellez et al. 2019)."""
import hashlib

import numpy as np
import torch
from skimage.color import hed2rgb, rgb2hed

# skimage divides optical density (natural log) by this factor in rgb2hed and
# multiplies it back in hed2rgb, so 1 HED unit is an OD of about 13.8.
OD_PER_HED_UNIT = -np.log(1e-6)


def hed_shift(img, sigma, rng):
    """Shift the stain of a (3,H,W) [0,1] tensor.

    Draws u_alpha, u_beta ~ U(-1, 1) per HED channel, then applies
    channel * alpha + beta with alpha = 1 + sigma * u_alpha and
    beta = sigma * u_beta in optical-density units. Concentrations are clipped
    at 0. The draws do not depend on sigma, so equally seeded generators give
    the same shift direction at every sigma.
    sigma == 0 returns the image unchanged, skipping the lossy HED conversion.
    """
    if sigma == 0:
        return img
    u_alpha = rng.uniform(-1, 1, size=3)
    u_beta = rng.uniform(-1, 1, size=3)
    alpha = 1 + sigma * u_alpha
    beta = sigma * u_beta / OD_PER_HED_UNIT
    hed = rgb2hed(img.permute(1, 2, 0).cpu().numpy().astype(np.float64))
    hed = np.maximum(hed * alpha + beta, 0)   # negative concentration is unphysical
    rgb = np.clip(hed2rgb(hed), 0, 1)
    return torch.from_numpy(rgb).permute(2, 0, 1).contiguous().to(img)


def shift_rng(seed, idx):
    """Generator that depends only on (seed, idx), stable across processes.

    sigma is left out on purpose: every sigma reuses the same random numbers.
    """
    key = f"{int(seed)}|{int(idx)}".encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))


class HEDShift:
    """Deterministic shift_fn for MHISTDataset: (img, idx) -> shifted img."""

    def __init__(self, sigma, seed=0):
        self.sigma = sigma
        self.seed = seed

    def __call__(self, img, idx):
        return hed_shift(img, self.sigma, shift_rng(self.seed, idx))
