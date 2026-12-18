"""Cross-modal execution feedback. No benchmark paths, labels or output-logit updates."""
from dataclasses import dataclass, replace
from itertools import combinations
import math
from time import perf_counter

import torch
from torch.nn import functional as F

from edits import Grammar
from learner import Coder, Input, TAG
from mechanics import filmstrip

TAU, ANCHOR, FRACTION = .1, .1, .05
WIDTH = 2048


def difference(target, baseline):
    """Image grid order is spatial after Qwen's 2x2 merge. Eight tiles of 3x6 tokens."""
    x = (target.float()-baseline.float()).reshape(4, 3, 2, 6, -1)
    centered = (x-x.mean((0, 2), keepdim=True)).reshape(144, -1)
    return centered/(centered.norm()/12).clamp_min(1.)


def inner(a, b):
    return torch.dot(a.flatten(), b.flatten())


def project(x, history):
    if not history:
        return x
    u = torch.stack([g.flatten() for g in history])
    gram = u @ u.T + torch.eye(len(u), device=u.device, dtype=u.dtype)
    return x - (torch.linalg.solve(gram, u @ x.flatten()) @ u).view_as(x)


def coordinate(source, i, j):
    """Difference between two projections onto the closed segment j -> i."""
    d = i-j
    denom = inner(d, d)
    if not denom:
        raise ValueError("identical executions have no secant")
    def position(x):
        return (inner(x, d)/denom).clamp(0, 1)
    return float(position(source-j)-position(-j))


def constrain(raw, normal, history):
    """Closest feasible direction to raw=P G, using the same metric as acquisition."""
    if not torch.count_nonzero(normal):
        return raw
    p_normal = project(normal, history)
    denom = inner(normal, p_normal)
    if not denom > 0:
        raise FloatingPointError("history metric lost positive definiteness")
    b = raw-p_normal*(inner(normal, raw)/denom)
    # A collinear update can cancel down to roundoff. Do not renormalize it.
    if inner(b, b) <= torch.finfo(raw.dtype).eps*inner(raw, raw):
        return torch.zeros_like(raw)
    return b


def entropy_rank(x):
    s = torch.linalg.svdvals(x)
    if not s[0]:
        return 0.
    p = s / s.sum()
    return float(torch.exp(-torch.special.xlogy(p, p).sum()))


def choose(scores, gradients, history):
    prob = torch.tensor(scores, dtype=torch.float64).softmax(0)
    records = []
    for i, j in combinations(range(len(scores)), 2):
        h = gradients[i]-gradients[j]
        norm2 = float(inner(h, project(h, history)))
        records.append(dict(i=i, j=j, norm2=norm2, priority=float(prob[i]*prob[j])*norm2))
    best = max(records, key=lambda r:r["priority"])
    return (best["i"], best["j"]), records


def criterion(values, grads, anchor, sft=False):
    # Order is ii, ji, ij, jj. Likelihood is evaluated without the syntax mask.
    ii, ji, ij, jj = values
    gamma = (ii-ji)-(ij-jj)
    align = (grads[0]-grads[1])-(grads[2]-grads[3])
    positive = (grads[0]+grads[3])/2
    factor = float(torch.sigmoid(torch.tensor(-gamma/TAU, dtype=torch.float64)))/TAU
    g = positive if sft else factor*align + ANCHOR*int(anchor)*positive
    return gamma, align, g


def step(direction, pairs, fraction=FRACTION):
    ratios = [(F.linear(pair.key, direction).norm()/pair.target_norm) for pair in pairs]
    peak = float(torch.stack(ratios).max())
    if not math.isfinite(peak):
        raise FloatingPointError("nonfinite activation")
    eta = fraction/peak if peak else 0.
    return direction*eta, eta


@dataclass
class Pair:
    inputs: Input
    key: torch.Tensor
    target_norm: torch.Tensor

    def read(self, weight):
        base, y = self.inputs.views
        return Input(self.inputs.ids, (base, replace(y, residual=F.linear(self.key, weight))))


class GroundedCoder(Coder):
    def __init__(self):
        super().__init__(frozen=True)
        torch.set_float32_matmul_precision("highest")
        assert self.net.lm_head.weight.shape[1] == WIDTH and self.net.lm_head.bias is None
        assert self.net.config.text_config.attention_dropout == 0
        self.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        # One frozen FP32 dot product for every condition, including W=0.
        self.output = self.net.lm_head.weight.detach().float()
        self.net.lm_head.forward = lambda x: F.linear(x.float(), self.output)
        self.zero = torch.zeros(WIDTH, WIDTH, device="cuda")
        self.backward_times = []

    def view(self, frames):
        return self.encode(filmstrip(frames))

    def append(self, inputs, text):
        suffix = self.tok(text, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        return Input(torch.cat((inputs.ids, suffix), dim=1), inputs.views)

    @torch.no_grad()
    def pair(self, prompt, baseline, target):
        assert prompt.count(TAG) == 2
        z, y = [self.merger.linear_fc2(view.features) for view in (baseline, target)]
        inputs = self.append(self.prepare(prompt, [baseline, target]), "edit(")
        return Pair(inputs, difference(y, z), y.float().norm())

    @torch.no_grad()
    def patch(self, pair, weight, base, *, trial=False, seed=None, exclude_field=None):
        if seed is not None:
            torch.manual_seed(seed)
        rule = Grammar(base, trial, exclude_field)
        raw = self.generate(pair.read(weight), 48, rule, sample=seed is not None)
        if not raw.endswith(")"):
            raise ValueError(f"unfinished patch {raw!r}")
        return "edit("+raw

    def score(self, pair, weight, patch, *, grad=True):
        """Gradient for one entire sequence, freeing transformer activations immediately."""
        assert patch.startswith("edit(") and patch.endswith(")")
        start = perf_counter()
        w = weight.detach().requires_grad_(grad)
        with torch.set_grad_enabled(grad):
            inputs = pair.read(w)
            whole = self.append(inputs, patch[5:])
            labels = whole.ids[0, inputs.ids.size(1):]
            self.lm.train(grad)
            try:
                with self.visuals(inputs.views) as media:
                    logits = self.net(input_ids=whole.ids, attention_mask=torch.ones_like(whole.ids),
                                      **media, use_cache=False, logits_to_keep=labels.numel()+1).logits
                score = -F.cross_entropy(logits[0, :-1], labels)
                x = torch.autograd.grad(score, w)[0] if grad else None
            finally:
                self.net.eval()
        if not torch.isfinite(score) or (grad and not torch.isfinite(x).all()):
            raise FloatingPointError("invalid autoregressive score or gradient")
        if grad:
            self.backward_times.append(perf_counter()-start)
        return float(score.detach()), x


@dataclass
class TrainingPair:
    branches: tuple
    codes: tuple
    distinguishable: bool
    anchor: bool
    source: Pair

    def gap(self, model, weight, *, grad=False):
        (a,x), (b,y) = [model.score(self.source, weight, c, grad=grad) for c in self.codes]
        return a-b, x-y if grad else None

    def update(self, model, weight, history, *, sft=False, transport=False, source_grad=None):
        start = perf_counter()
        if sft and transport:
            raise ValueError("SFT control is unconstrained")
        if not self.distinguishable and not sft:
            return weight, history, dict(skip=True, anchor=False, delta_norm=0., seconds=0.)
        values, grads = [], []
        for view in self.branches:
            for code in self.codes:
                score, x = model.score(view, weight, code)
                values.append(score)
                grads.append(x)
        gamma, align, g = criterion(values, grads, self.anchor, sft=sft)
        raw = direction = project(g, history)
        if transport:
            d0, h = source_grad if source_grad is not None else self.gap(model, weight, grad=True)
            alpha = coordinate(self.source.key, *(view.key for view in self.branches))
            normal = h-alpha*align
            direction = constrain(raw, normal, history)
        delta, eta = step(direction, self.branches)
        updated = weight+delta
        norm = float(align.norm())
        directions = history+[align/norm] if norm else history
        if not torch.isfinite(updated).all():
            raise FloatingPointError("nonfinite online update")
        train_s = perf_counter()-start
        def read(state):
            return [model.score(v, state, c, grad=False)[0] for v in self.branches for c in self.codes]
        after = read(updated)
        evidence = {}
        if transport:
            def measure(dw, scores, state):
                source_change = self.gap(model, state)[0]-d0
                response = (scores[0]-scores[1])-(scores[2]-scores[3])-gamma
                return dict(source=source_change, response=response,
                            predicted_source=float(inner(h,dw)), predicted_response=float(inner(align,dw)),
                            linear_error=abs(float(inner(normal,dw))),
                            error=abs(source_change-alpha*response), norm=float(dw.norm()))
            evidence.update(alpha=alpha, constrained=measure(delta, after, updated))
            if source_grad is not None:  # Shadow never changes the online state or choices.
                dw, _ = step(raw, self.branches)
                control = weight+dw
                evidence["shadow"] = measure(dw, read(control), control)
        return updated, directions, dict(skip=False, objective="sft" if sft else "paired", **evidence,
            before=values, after=after, gamma=gamma, anchor=self.anchor, eta=eta,
            gamma_after=(after[0]-after[1])-(after[2]-after[3]), align_norm=norm,
            train_relative=[float(F.linear(b.key, delta).norm()/b.target_norm) for b in self.branches],
            delta_norm=float(delta.norm()), seconds=train_s, seconds_with_audit=perf_counter()-start)
