"""Execution evidence -> head-local writes, before the last attention output projection."""
import torch
from torch import nn

BLOCK = 4
FOCUS = {"joint": slice(None), "motion": slice(768, None), "scene": slice(0, 768)}


def evidence(source, base, copies, focus="joint"):
    """One bounded contrast per complete visible block. No target after len(source)."""
    n = len(source) // BLOCK * BLOCK
    if n > min(len(base), copies.size(1)) or source.size(1) != 774:
        raise ValueError("missing aligned physical observations")
    col = FOCUS[focus]
    target = source[:n, col]

    def energy(z):
        return (target-z[:, :n, col]).square().sum(-1).reshape(len(z), n//BLOCK, BLOCK).sum(-1)
    a, b = energy(base[None]), energy(copies)
    total = a + b
    return ((a-b) / torch.where(total > 0, total, 1.)).sum(-1)


class Metric(nn.Module):
    """P X = L L^T X R R^T independently for every attention head."""
    def __init__(self, heads=16, dim=128):
        super().__init__()
        self.dim = dim
        self.tri = nn.Parameter(torch.zeros(2, heads, dim*(dim+1)//2))
        self.register_buffer("ij", torch.tril_indices(dim, dim), persistent=False)

    def forward(self, x):
        i, j = self.ij
        factors = self.tri.new_zeros(*self.tri.shape[:2], self.dim, self.dim)
        factors[..., i, j] = self.tri
        diag = factors.diagonal(dim1=-2, dim2=-1)
        left, right = factors + torch.diag_embed(diag.exp()-diag)
        return (left @ left.mT) @ x @ (right @ right.mT)

    def basis(self, gradients):
        """One dual vector per executed program, reusable at every incoming block."""
        if gradients.ndim != 4 or not len(gradients):
            raise ValueError("expected a stack of head-wise gradients")
        g = gradients.flatten(1)
        pg = self(gradients).flatten(1)
        gram = g @ pg.T
        inv = torch.linalg.pinv((gram + gram.T)/2, hermitian=True)
        return (inv @ pg).view_as(gradients)


def write(basis, values):
    if values.shape[-1] != len(basis):
        raise ValueError("one evidence coordinate per executed program")
    return (values @ basis.flatten(1)).reshape(*values.shape[:-1], *basis.shape[1:])


def inject(attention, weight):
    """Per-token or per-batch W. The projected residual is formed in FP32."""
    x = attention.float().reshape(*attention.shape[:-1], *weight.shape[-3:-1])
    return (x + (weight @ x.unsqueeze(-1)).squeeze(-1)).reshape_as(attention).to(attention.dtype)
