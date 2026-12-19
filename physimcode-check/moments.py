"""Time-indexed execution statistics. No access to video files or evaluation."""
import torch
from torch import nn
from torch.nn import functional as F


def statistic(base, executed):
    r = executed - base
    return torch.cat((r, r.square().sum(-1, keepdim=True)), -1)


def query(base, observed):
    return torch.cat((observed - base, torch.full_like(base[..., :1], -.5)), -1)


def score(q, prediction, *, probe=False):
    # Equal time weights, no averaging the features before squaring.
    gain = (q * prediction).sum(-1)
    if probe:
        variance = prediction[..., -1] - prediction[..., :-1].square().sum(-1)
        gain = gain + variance.clamp_min(0)
    return gain.mean(-1)


def feasible(base, residual):
    """Project the conditional mean of executed unit features into the closed unit ball."""
    u = base + residual
    # Use ||base||²=1 analytically to make zero exactly neutral in FP32.
    n2 = 1 + (residual * (2*base + residual)).sum(-1, keepdim=True)
    # Select the inward derivative at equality. clamp_min differentiates the
    # exterior branch at n2==1 and would erase radial learning at W0.
    inside = u / torch.where(n2 > 1, n2, 1.).sqrt()
    mu = inside - base
    second = -2 * (base * mu).sum(-1, keepdim=True)
    floor = mu.square().sum(-1, keepdim=True)
    second = torch.where(second < floor, floor, second)
    return torch.cat((mu, second), -1)


class ExecutionModel(nn.Module):
    """Slow key/time projections and differentiable, per-draft fast weights."""
    def __init__(self, feature_dim=774, lm_dim=2048, width=256):
        super().__init__()
        self.key = nn.Linear(2*lm_dim, width-32, bias=False)
        self.time = nn.Linear(32, 32, bias=False)
        self.gate = nn.Parameter(torch.randn(6*width, width) / width**.5)
        self.out = nn.Parameter(torch.zeros(feature_dim+1, 3*width))
        self.beta = nn.Parameter(torch.tensor(10.))

    def keys(self, hidden, vocabulary):
        pair = torch.cat([F.normalize(x.detach().float(), dim=-1) for x in (hidden, vocabulary)], -1)
        return F.normalize(self.key(pair), dim=-1)

    def inputs(self, keys, base):
        t = torch.arange(len(base), device=base.device).float()[:, None]
        phase = t * (2*torch.pi / 60) * torch.arange(1, 17, device=t.device)
        e = F.normalize(self.time(torch.cat((phase.sin(), phase.cos()), -1)), dim=-1)
        x = torch.cat((keys[:, None].expand(-1, len(t), -1), e.expand(len(keys), -1, -1)), -1)
        return x * (x.shape[-1]/2)**.5

    def hidden(self, keys, base, gate):
        left, right = F.linear(self.inputs(keys, base), gate).chunk(2, -1)
        return F.normalize(F.silu(left)*right, dim=-1)

    @torch.no_grad()
    def increments(self, keys, base, prefix, options):
        """Differences at a legal choice. A complete keep() is identically zero."""
        h = self.hidden(keys, base, self.gate)
        if not prefix:
            null, = [i for i, word in enumerate(options) if "keep()".startswith(word)]
            return h - h[null]
        return h - h.mean(0)

    def predict(self, keys, base, active, state, method):
        if method == "lookup":
            old, values, mass = state
            weights = ((keys @ old.T) * keys.shape[-1]**.5 + mass.log()).softmax(-1)
            y = (weights @ values.flatten(1)).reshape(len(keys), len(base), -1)
        else:
            if method == "linear":
                h = F.normalize(self.inputs(keys, base), dim=-1)
            else:
                h = self.hidden(keys, base, state[0])
            out = F.linear(h, state[-1])
            mu = out[..., :-1]
            if method == "softplus":
                second = mu.square().sum(-1, keepdim=True) + F.softplus(out[..., -1:]-5.)
                y = torch.cat((mu, second), -1)
            else:
                y = feasible(base, mu)
        return y * active[None, :, None]

    def adapt(self, branches, base, executions, method="nonlinear", steps=3, meta=False, initial=None):
        """Full-batch inner GD. Each executed branch has equal weight."""
        if method not in ("nonlinear", "linear", "lookup", "fixed_hidden", "softplus"):
            raise ValueError(method)
        if len(branches) != len(executions) or not all(len(k) for k in branches):
            raise ValueError("An execution needs at least one decision")
        targets = statistic(base, executions)
        active = (targets[..., -1] > 0).any(0)
        keys = torch.cat(branches)
        index = torch.cat([torch.full((len(k),), i, device=k.device, dtype=torch.long)
                           for i, k in enumerate(branches)])
        mass = torch.bincount(index)[index].float().reciprocal() / len(branches)
        y = targets[index]
        if method == "lookup":
            return (keys, y, mass), active, []
        params = (self.gate, self.out)
        if method == "fixed_hidden":
            params = (self.gate.detach(), self.out)
        elif method == "linear":
            params = (self.out[:, :self.gate.size(1)],)
        start = params if initial is None else initial
        if not meta:
            keys = keys.detach()
            params = tuple(w.detach().requires_grad_(p.requires_grad)
                           for w,p in zip(start, params, strict=True))
        else:
            params = start
        losses = []
        for _ in range(steps):
            predicted = self.predict(keys, base, active, params, method)
            diff = predicted - y * active[None, :, None]
            per_position = diff[..., :-1].square().sum(-1) + (.5*diff[..., -1]).square()
            loss = .5 * (mass @ per_position.sum(-1)) / active.sum().clamp_min(1)
            losses.append(loss.detach())
            train = tuple(w for w in params if w.requires_grad)
            grads = iter(torch.autograd.grad(loss, train, create_graph=meta))
            params = tuple(w-.5*next(grads) if w.requires_grad else w for w in params)
        if not meta:
            params = tuple(w.detach() for w in params)
        return params, active, losses


class PathWrite:
    """Minimum-norm fast output layer per simulator time, factored by execution.

    A full path has one target. Repeated or silent interventions do not get
    separate labels for each of their decoding positions.
    """
    @torch.no_grad()
    def __init__(self, base, paths, executions):
        if paths.ndim != 3 or paths.shape[:2] != executions.shape[:2] or base.shape != executions.shape[1:]:
            raise ValueError("expected paths [copy,time,width] and executions [copy,time,feature]")
        self.base = base
        self.delta = (executions - base).transpose(0, 1)
        x = paths.transpose(0, 1)
        self.dual = torch.linalg.pinv(x @ x.mT, hermitian=True) @ x

    def predict(self, paths, n):
        if not 0 < n <= len(self.base) or paths.size(1) < n:
            raise ValueError("query outside the available time window")
        coefficients = paths[:, :n].transpose(0, 1) @ self.dual[:n].mT
        response = (coefficients @ self.delta[:n]).transpose(0, 1)
        return feasible(self.base[:n], response)

    def gain(self, paths, observed):
        n = len(observed)
        predicted = self.predict(paths, n)
        return score(query(self.base[:n], observed), predicted)
