"""Output-layer online SGD. All live matrices are small CPU float32 tensors."""
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch.nn.functional import normalize

from mechanics import N

WINDOW = 4
WIDTH = (N // WINDOW + 1) * WINDOW * 2
ETA, TAU = 4., 1.


def unit(x):
    return normalize(x, dim=0)


def digit_rows(lm_head, ids):
    # QR changes coordinates only. The ten digit rows retain their LM-head Gram matrix.
    rows = normalize(lm_head.weight.detach()[ids].float().cpu(), dim=1)
    return torch.linalg.qr(rows.T, mode="reduced").R.T.contiguous()


def centroid(frame):
    """Subpixel centroid of the red body, downweighting the dim trail."""
    r, g, b = frame.astype(np.float32).transpose(2, 0, 1)
    mass = np.maximum(0, r - np.maximum(g, b)) ** 2
    total = mass.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("no red object visible")
    return np.array([np.arange(n) @ mass.sum(axis=i) / total
                     for i, n in enumerate((frame.shape[1], frame.shape[0]))])


def lift(block, xy):
    """Temporally adjacent windows share one bin. Distant windows are orthogonal."""
    v = torch.zeros(WIDTH)
    v.view(-1, WINDOW*2)[block:block+2] = torch.as_tensor(xy).flatten() / math.sqrt(2)
    return v


def features(block, xy):
    """xy contains displacements in pixels. The source is used only for the read key."""
    source, low, high = np.asarray(xy, dtype=np.float32).transpose(1, 0, 2)
    dz = lift(block, high - low)
    residual = lift(block, source - (high + low)/2)
    # Use one common scale for both branches. Do not promote subpixel noise to a unit update.
    return dz / dz.norm().clamp_min(1.), residual / residual.norm().clamp_min(1.)


def write(weight, de, dz, eta=ETA):
    """Exactly one descending step on softplus(-de.T @ W @ dz / TAU)."""
    gamma = de @ weight @ dz
    alpha = (eta / TAU) * torch.sigmoid(-gamma / TAU)
    return weight + alpha * torch.outer(de, dz), float(gamma), float(alpha)


@dataclass(frozen=True)
class Snapshot:
    live: torch.Tensor
    delayed: torch.Tensor
    swapped: torch.Tensor
    motion: torch.Tensor
    revision: int = 0

    @classmethod
    def initial(cls):
        return cls(*(torch.zeros(10, WIDTH) for _ in range(3)), torch.zeros(WIDTH))

    def advance(self, de, dz, residual):
        live, gamma, alpha = write(self.live, de, dz)
        pending, _, _ = write(self.delayed, de, dz)
        swapped, _, _ = write(self.swapped, -de, dz)
        if not torch.equal(live, pending) or not torch.allclose(live, -swapped):
            raise AssertionError("mismatched training histories")
        nxt = Snapshot(live, pending, swapped, self.motion + residual, self.revision + 1)
        return nxt, dict(gamma=gamma, alpha=alpha, dz_norm=float(dz.norm()),
                         update_norm=float((live-self.live).norm()), weight_norm=float(live.norm()))

    def offsets(self, rows, query, released=False):
        zero = torch.zeros_like(self.live)
        visible = torch.stack([self.live, self.delayed if released else zero, self.swapped, zero])
        return (visible @ query) @ rows.T
