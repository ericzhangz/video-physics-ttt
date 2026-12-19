"""Differentiate through the existing write on a frozen Qwen decision trace. No outer step."""
from itertools import islice
import json

import av
import numpy as np
import torch
from torch.nn import functional as F

from causal_blocks import EARLY, LAST, simulate
from cohort import EXECUTION_RESULTS, SMALL
from execution import Decoder, Vision, force, initial_position
from fetch import CACHE
from inflight import source_frames
from live_execution import commit
from measure_execution import table, truth
from mechanics import parse
from moments import query, score
from retention import OUT

CUT = 32  # Original scheduled check. 33..60 are prospective observations, never inputs.


def record_pair(dec, texts, *, support=False):
    """Cache only legal Qwen choices. Reconnect the FP32 key projection of support tokens."""
    rows = [[] for _ in texts]
    raw = []
    model = dec.inner

    def store(layer, args):
        raw.append(args[0].detach())

    def policy(row):
        select = force(texts[row])

        def visit(prefix, options, logits, keys):
            i = select(prefix, options, logits, keys)
            if support:
                with torch.enable_grad():
                    projected = F.normalize(model.key(raw[-1]), dim=-1)
                    rows[row].append(projected[i])
            else:
                keep = [not prefix and "keep()".startswith(word) for word in options]
                rows[row].append((logits, keys, i, torch.tensor(keep, device=keys.device)))
            return i
        return visit

    handle = model.key.register_forward_pre_hook(store) if support else None
    try:
        decoded = dec.decode([policy(j) for j in range(len(texts))])
    finally:
        if handle is not None:
            handle.remove()
    for j, (text, keys) in enumerate(decoded):
        if text != texts[j]:
            raise ValueError("forced path mismatch")
        if support:
            rows[j] = torch.stack(rows[j])
            torch.testing.assert_close(rows[j].detach(), keys, atol=0., rtol=0.)
    return rows


def logp(trace, model, state, b, visible, active):
    """Probability under the syntax-constrained commit policy, prior to greedy selection."""
    q = query(b, visible)
    result = 0.
    for logits, keys, chosen, keep in trace:
        y = model.predict(keys, b, active, state, "nonlinear")
        gain = score(q, y).masked_fill(keep, 0.)
        result = result + (logits+model.beta*gain).log_softmax(0)[chosen]
    return result


def write_gradient(model, adapted, margin):
    """VJP through the increment alone, holding the query and the old-state shortcut fixed."""
    g = torch.autograd.grad(margin, adapted)
    change = tuple(w-p for w, p in zip(adapted, (model.gate, model.out), strict=True))
    via = torch.autograd.grad(change, (model.key.weight, model.time.weight, model.gate, model.out),
                              grad_outputs=g)
    if not all(torch.isfinite(v).all() for v in via):
        raise FloatingPointError("invalid write hypergradient")
    return dict(zip(("key", "time", "gate", "out"), [float(v.norm()) for v in via], strict=True))


def examine(sid, dec, vision):
    with av.open(str(CACHE / "inputs" / f"{sid}.mp4")) as clip:
        stream = source_frames(clip)
        frames = list(islice(stream, EARLY))
        origin, _ = initial_position(frames[0])
        r = json.loads((EXECUTION_RESULTS / "dev" / f"{sid}.json").read_text())
        base = parse(r["base"])
        sim = simulate(base, CUT)
        dec.context(base, np.stack(frames), sim[:EARLY])
        model, b = dec.inner, vision(sim)
        keys = record_pair(dec, r["support"], support=True)
        z = torch.stack([vision(simulate(dec.rule.execute(s, origin), CUT)) for s in r["support"]])
        w, _, losses = model.adapt(keys, b[:EARLY], z[:, :EARLY], meta=True)
        for j, loss in enumerate(losses):
            if abs(float(loss)-r["loss"][f"loss{j}"]) > 1.e-6:
                raise ArithmeticError("failed to reconstruct original inner write")
        active = (z != b).any((0, 2))
        frames += list(islice(stream, CUT-EARLY))
        v = vision(frames)
        neutral = torch.cat((v[:EARLY], b[EARLY:]))
        fits = {"nonlinear": (w, active)}
        live, reset = dec.decode([commit(dec, b, v, fits, mode) for mode in ("nonlinear", "reset")])
        removed, = dec.decode([commit(dec, b, neutral, fits, "nonlinear")])
        # Teacher-force the archived diagnostic only after the free first answers are locked.
        text = r["calibration"][2]["patch"]
        held, reference = record_pair(dec, [text, reset[0]])
        p = logp(held, model, w, b, v, active)
        d = p-logp(reference, model, w, b, v, active)
        with torch.no_grad():
            w0 = model.gate, model.out
            p0 = logp(held, model, w0, b, v, active)
            d0 = p0-logp(reference, model, w0, b, v, active)
            without = logp(held, model, w, b, neutral, active)-logp(reference, model, w, b, neutral, active)
            row = dict(id=sid, eligible=int(r["new_program"] and r["new_response"]), held=text,
                       reset=reset[0], live=live[0], no_fresh=removed[0],
                       logp0=float(p0), logp=float(p), change=float(p-p0),
                       margin0=float(d0), margin=float(d), content=float(d-without))
        grads = write_gradient(model, w, d)
        # Score the held program on later visible frames only. No optimizer or feedback to the decoder.
        frames += list(islice(stream, LAST-CUT))
    if len(frames) != LAST:
        raise AssertionError("incomplete stream")
    ref = vision(simulate(base, LAST))[CUT:]
    target = vision(frames[CUT:], previous=frames[CUT-1])
    def later(patch):
        y = vision(simulate(dec.rule.execute(patch, origin), LAST))[CUT:]
        return truth(ref, target, y)["joint"]

    gain, prior = later(text), later(reset[0])
    answer = prior if live[0] == reset[0] else later(live[0])
    advantage = gain - prior
    return dict(**row, gain=gain, prior=prior, free_gain=answer-prior, advantage=advantage,
                signed_logp=gain*row["change"], signed_margin=advantage*(row["margin"]-row["margin0"]),
                pair_gain=advantage*float(d.detach().sigmoid()-d0.sigmoid()), **grads)


if __name__ == "__main__":
    dec, vision = Decoder(), Vision()
    data = []
    for sid in SMALL:
        row = examine(sid, dec, vision)
        print(sid, row["live"], row["reset"], row["signed_logp"], row["key"], flush=True)
        data.append(row)
    table(OUT / "credit.csv", data)
