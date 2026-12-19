"""Post-lock attribution on recorded prefixes only. No new action, search or optimization."""
from copy import deepcopy
from itertools import islice
import csv
import json
from statistics import mean

import torch

from causal_blocks import EARLY, LAST, simulate
from cohort import HELD
from evaluate_internal import checkpoint
from execution import Decoder, force
from fit_internal import OUT
from interaction import SEED, source
from internal import decode
from mechanics import parse
from physical_write import inject, write


def float_odds(dec):
    """Hold the actual BF16 attention features fixed. Change only the cached suffix precision."""
    block = dec.lm.layers[-1]
    proj, norm, mlp, final = [deepcopy(m).float() for m in (
        block.self_attn.o_proj, block.post_attention_layernorm, block.mlp, dec.lm.norm)]

    def logp(path, w):
        value = 0.
        for s in path.steps:
            a = inject(s.a.float(), w)
            x = s.x.float() + proj(a)
            x = x + mlp(norm(x))
            logits = dec.output.index_select(0, s.ids).float() @ final(x)
            value = value + logits.log_softmax(0)[s.choice]
        return value
    return logp


def snapshot(dec, logp, paths, keep, w, ref):
    """Split residual into tangent, smooth-suffix curvature and readout rounding terms."""
    zero = torch.zeros_like(w, requires_grad=True)
    for path, obs in zip(paths, ref, strict=True):
        native = ((path.logp(dec,constant=w)-keep.logp(dec,constant=w))
                  - (path.logp(dec)-keep.logp(dec)))
        if abs(float(native)-obs["native"]) > 2.e-5:
            raise ArithmeticError("recorded native odds not reproduced")
        at0 = logp(path, zero) - logp(keep, zero)
        grad, = torch.autograd.grad(at0, zero)
        linear = float((grad*w).sum())
        change = float(logp(path, w)-logp(keep, w)-at0.detach())
        yield dict(patch=path.text, target=obs["target"], tangent=obs["linear"],
                   tangent_fp32=linear, shift_fp32=change, native=obs["native"],
                   gradient_gap=linear-obs["linear"], curvature=change-linear,
                   read_gap=obs["native"]-change)


def margins(dec, path, basis, log, probe):
    """Compare each competitor with the original winner using the recorded random tape."""
    rng = torch.Generator(device="cuda").manual_seed(SEED+3)
    for s, at, b in zip(path.steps, log["at"], log["evidence"], strict=True):
        s.at, s.evidence = at, s.raw.new_tensor(b)
    live = path.scores(dec, basis=basis)
    for i,(s,z) in enumerate(zip(path.steps, live, strict=True)):
        base = s.raw
        tape = torch.empty_like(base).exponential_(generator=rng).log() if probe else 0.
        raw = base-tape
        if s.choice != int((z-tape).argmax()):
            raise ArithmeticError("unable to reproduce actual live token")
        j = int(raw.argmax())
        others = torch.arange(len(z), device=z.device) != j
        gap = raw[j]-raw[others]
        drift = (z-base)[others]-(z-base)[j]
        ratio = float((drift/gap).max()) if (gap>0).all() else None
        yield dict(step=i, frame=s.at, gap=float(gap.min()), max_fraction=ratio,
                   changed=int(j!=s.choice), tv=float((base.softmax(0)-z.softmax(0)).abs().sum()/2))
        if j != s.choice:
            break


def replay(sid, dec, metric, logp):
    r = json.loads((OUT/"held"/(sid+".json")).read_text(encoding="utf8"))
    with source(sid, "held") as reader:
        frames = list(islice(reader, EARLY))
    base = parse(r["base"])
    dec.context(base, frames, simulate(base, LAST)[:EARLY])
    paths = [t["patch"] for t in r["support"]]
    paths += [r["probes"]["live"]["patch"], r["predictions"]["live"]["patch"]]
    a, b = decode(dec, [force(t) for t in paths[:2]])
    probe, code = decode(dec, [force(t) for t in paths[2:]])
    keep, = decode(dec, [force("keep()")])
    null = keep.gradient(dec)
    commands, positions = [], []
    for key, known, path, label, ref in (
            ("probe", [a,b], probe, "actor", "delayed"),
            ("answer", [a,b,probe], code, "code", "reset")):
        basis = metric.basis(torch.stack([p.gradient(dec)-null for p in known]))
        log = r["timeline"][key]
        w = write(basis, basis.new_tensor(log["evidence"][0]))
        seen = r["readout"][key]["seen"]
        commands += [dict(id=sid, stage=key, **row) for row in snapshot(dec, logp, known, keep, w, seen)]
        tokens = list(margins(dec, path, basis, log, key=="probe"))
        orig = r["comparison"][label][ref]
        if len(tokens)!=orig["decisions"] or abs(mean(t["tv"] for t in tokens)-orig["tv"])>1.e-6:
            raise ArithmeticError("decision replay differs from archived path")
        positions += [dict(id=sid, stage=key, **t) for t in tokens]
    return commands, positions


if __name__ == "__main__":
    dec, metric = Decoder(), checkpoint()
    logp = float_odds(dec)
    changes, margins_all = [], []
    for sid in HELD:
        a,b = replay(sid, dec, metric, logp)
        changes += a
        margins_all += b
        print(sid, len(a), len(b), flush=True)
    for name, rows in (("shifts",changes),("decisions",margins_all)):
        with (OUT/(name+".csv")).open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
