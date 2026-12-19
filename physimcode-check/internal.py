"""Last Qwen attention block: live pre-projection injection and frozen-prefix VJP."""
from dataclasses import dataclass

import torch

from physical_write import inject, write


@dataclass(frozen=True)
class Snapshot:
    """A completed live write. Training instead materializes the same map in the hook."""
    values: torch.Tensor
    weight: torch.Tensor


@dataclass
class Decision:
    x: torch.Tensor
    a: torch.Tensor
    ids: torch.Tensor
    choice: int
    raw: torch.Tensor
    at: int
    evidence: torch.Tensor | None
    shape: tuple


@dataclass
class Trace:
    text: str
    steps: list[Decision]

    def scores(self, dec, *, basis=None, constant=None):
        """Replay only the actual last-block suffix, with no cached language-model graph."""
        layer = dec.lm.layers[-1]
        if basis is not None and constant is not None:
            raise ValueError("ambiguous write")
        result = []
        for s in self.steps:
            w = constant if basis is None else write(basis, s.evidence)
            a = s.a if w is None else inject(s.a, w)
            # One row suffices mathematically. BF16 GEMM changes with the number of
            # rows, especially on prefill. Match native shape for this pointwise suffix.
            z = a.expand(*s.shape, -1).contiguous()
            x = s.x + layer.self_attn.o_proj(z)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
            hidden = dec.lm.norm(x)[0, -1].float()
            result.append(dec.output.index_select(0, s.ids).float() @ hidden)
        return result

    def logp(self, dec, **kwargs):
        return sum(z.log_softmax(0)[s.choice] for s,z in
                   zip(self.steps, self.scores(dec, **kwargs), strict=True))

    def gradient(self, dec):
        """Reference tangent at zero even when the sampled path came from a live write."""
        w = torch.zeros(16, 128, 128, device=dec.output.device, requires_grad=True)
        return torch.autograd.grad(self.logp(dec, constant=w), w)[0]


def decode(dec, policies, bases=None, poll=None):
    """Consume an atomic clock snapshot before each token, including before its logits exist.

    poll(step) returns (visible count, list of per-arm evidence tensors). Raising
    from poll invalidates the unfinished expression and removes both hooks.
    """
    layer = dec.lm.layers[-1]
    if any(p.requires_grad for p in dec.net.parameters()):
        raise ValueError("the language and vision backbone must stay frozen")
    n = len(policies)
    records = [[] for _ in policies]
    bases = [None]*n if bases is None else bases
    if len(bases) != n or (poll is None and any(b is not None for b in bases)):
        raise ValueError("need one clocked read per policy")
    x = a = ev = shape = None
    at, step = 0, 0

    def residual(module, args):
        nonlocal x, shape
        x = args[0][:, -1].detach().clone()
        shape = tuple(args[0].shape[:2])

    def pre_projection(module, args):
        nonlocal a, at, step, ev
        z, = args
        a = z[:, -1].detach().clone()
        at, reads = (0, [None]*n) if poll is None else poll(step)
        ev = [r.values if isinstance(r, Snapshot) else r for r in reads]
        step += 1
        if len(ev) != n:
            raise ValueError("clock/arm mismatch")
        if any(b is not None for b in bases):
            z = z.clone()
            for i, basis in enumerate(bases):
                if basis is not None:
                    w = reads[i].weight if isinstance(reads[i], Snapshot) else write(basis, ev[i])
                    z[i, -1] = inject(a[i], w)
            return (z,)

    def capture(i):
        def select(prefix, options, logits, ids):
            j = policies[i](prefix, options, logits, ids)
            records[i].append(Decision(x[i], a[i], ids, j, logits, at, ev[i], shape))
            return j
        return select

    hook1 = layer.register_forward_pre_hook(residual)
    hook2 = layer.self_attn.o_proj.register_forward_pre_hook(pre_projection)
    try:
        answers = dec.decode([capture(i) for i in range(n)], token_ids=True)
    finally:
        hook1.remove()
        hook2.remove()
    return [Trace(text, path) for (text, _), path in zip(answers, records, strict=True)]
