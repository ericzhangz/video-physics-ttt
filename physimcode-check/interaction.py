"""Shared causal PhySimCode episode. No labels, reference programs or paths in the policy."""
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import islice

import av
import numpy as np
import torch

from causal_blocks import EARLY, LAST, draft, simulate
from cohort import FIT, HELD
from execution import force, initial_position
from fetch import CACHE
from inflight import source_frames
from internal import Trace, decode
from live_execution import sample
from mechanics import Program
from physical_write import evidence

SEED = 20261219


@contextmanager
def source(sid, split):
    if sid not in {"fit": FIT, "held": HELD}[split]:
        raise ValueError("source outside requested partition")
    with av.open(str(CACHE / "inputs" / (sid+".mp4"))) as clip:
        yield islice(source_frames(clip), LAST)


def law_probe(base):
    """One initial excitation. Only this exploration draw is stratified by physical law."""
    select = sample(SEED)
    fields = {"ball": ("e", "mu"), "pendulum": ("L", "b", "A"), "spring": ("k", "b")}[base.kind]

    def law(prefix, options, logits, keys):
        def valid(token):
            word = prefix + token
            if "=" not in prefix:
                return any(("edit("+k+"=").startswith(word) for k in fields)
            name, number = prefix[5:].split(",")[-1].split("=")
            if token in (",", ")"):
                return (token == ",") == (name == "A") and float(number) != base.values.get(name, 0.)
            if "." in number and len(number.split(".")[-1]) == 2:
                return float(number+token) != base.values.get(name, 0.)
            return True
        allowed = torch.tensor([valid(t) for t in options], device=logits.device)
        if not allowed.any():
            raise ValueError((prefix, options))
        return select(prefix, options, logits.masked_fill(~allowed, -torch.inf), keys)
    return law


@dataclass
class Copy:
    text: str
    code: str
    tangent: torch.Tensor
    z: torch.Tensor
    path: Trace


@dataclass
class Workspace:
    origin: np.ndarray
    initial: str
    anchor: str
    draft_code: str
    base: Program
    z: torch.Tensor
    null: torch.Tensor
    support: list[Copy]
    structure_gain: float
    keep: Trace

    def run(self, dec, vision, path):
        program = dec.rule.execute(path.text, self.origin)
        z = vision(simulate(program, len(self.z)))
        return Copy(path.text, program.code(), path.gradient(dec)-self.null, z, path)

    def basis(self, metric, extra=None):
        trials = self.support if extra is None else [*self.support, extra]
        return metric.basis(torch.stack([t.tangent for t in trials]))

    def observations(self, visible, focus, extra=None):
        trials = self.support if extra is None else [*self.support, extra]
        return evidence(visible, self.z, torch.stack([t.z for t in trials]), focus)

    def info(self):
        return dict(initial=self.initial, anchor=self.anchor, draft=self.draft_code,
                    base=self.base.code(), structure_gain=self.structure_gain,
                    support=[dict(patch=t.text, code=t.code, changed=bool((t.z != self.z).any()))
                             for t in self.support])


def setup(dec, vision, frames, horizon):
    """Materialize the two shared copies, then differentiate them in the chosen draft context."""
    if len(frames) != EARLY or horizon not in (48, LAST):
        raise ValueError("invalid live prefix or simulation horizon")
    origin, _ = initial_position(frames[0])
    first, draft_program = draft(dec, frames[:8], origin)
    initial = simulate(draft_program, horizon)
    dec.context(draft_program, frames, initial[:EARLY])
    proposal = dec.decode([sample(SEED+1, switch=True)])[0][0]
    other = dec.rule.execute(proposal, origin)
    if other.kind == draft_program.kind:
        raise AssertionError("replacement did not change the program family")
    candidate = simulate(other, horizon)
    observed, z0, z1 = vision(frames), vision(initial), vision(candidate)
    gain = float(((z1[:EARLY, :768]-z0[:EARLY, :768])*observed[:, :768]).sum(1).mean()*2)
    base, name, alt, z, away = draft_program, first, proposal, z0, z1
    if gain > 0:
        base, name, alt, z, away = other, proposal, first, z1, z0
        dec.context(base, frames, candidate[:EARLY])
    if dec.rule.execute(alt, origin) != (draft_program if gain > 0 else other):
        raise AssertionError("non-reversible structural intervention")
    structure, law = decode(dec, [force(alt), law_probe(base)])
    keep, = decode(dec, [force("keep()")])
    null = keep.gradient(dec)
    old = Copy(alt, dec.rule.execute(alt, origin).code(), structure.gradient(dec)-null, away, structure)
    work = Workspace(origin, first, name, draft_program.code(), base, z, null, [old], gain, keep)
    work.support.append(work.run(dec, vision, law))
    return work, observed
