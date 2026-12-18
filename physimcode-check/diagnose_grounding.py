"""Replay the sealed decisions, then evaluate counterfactuals. No judge or future frames."""
import argparse
from dataclasses import replace
from itertools import islice
from pathlib import Path
from time import perf_counter

import av
import numpy as np
import torch

from causal_blocks import LAST, SEED, Window, feedback, final_context, propose, simulate
from cohort import SMALL
from edits import Grammar
from fetch import CACHE
from grounding import GroundedCoder, choose
from inflight import source_frames
from mechanics import parse
from score_grounding import canonical, read, write


def recover(model, source, q, step, weight, memory):
    c = parse(q["base"])
    n, left = q["observed"], q["from_frame"]-1
    window = Window(model, c, source[:n], simulate(c, n), left, q["context"])
    renders = [simulate(parse(q["codes"][i]), n) for i in q["chosen"]]
    data = feedback(window, tuple(q["selected"]), renders, q["training_context"])
    updated, history, audit = data.update(model, weight, memory, transport="alpha" in step)
    assert audit["skip"] == step["skip"] and audit["anchor"] == step["anchor"]
    for key in ("before", "after", "delta_norm", "eta"):
        np.testing.assert_allclose(audit.get(key, 0), step.get(key, 0), rtol=1e-5, atol=1e-6)
    # Before/after scores use teacher-forced training mode and inference respectively.
    # Quantify the mode-only change on the same weights, with no gradient or extra update.
    drift = None
    if not audit["skip"]:
        fixed = [model.score(v, weight, c, grad=False)[0] for v in data.branches for c in data.codes]
        drift = max(abs(a-b) for a,b in zip(fixed,audit["before"],strict=True))
    return window, data, updated, history, drift


def competing_tokens(model, pair, weight, base, expected):
    """Measure the actual greedy path, including the incremental KV cache and syntax mask."""
    gaps = []
    previous = []

    def observe(layer, args, logits):
        previous[:] = [logits[0, -1].detach()]

    class Trace(Grammar):
        def allowed(self, tokenizer, start):
            mask = super().allowed(tokenizer, start)

            def collect(batch, ids):
                options = mask(batch, ids)
                if len(options) > 1:
                    top, indices = previous[0][options].topk(2)
                    a, b = [options[i] for i in indices.tolist()]
                    gaps.append((len(ids)-start, a, b, float(top[0]-top[1])))
                return options
            return collect

    hook = model.net.lm_head.register_forward_hook(observe)
    try:
        patch = "edit("+model.generate(pair.read(weight), 48, Trace(base))
    finally:
        hook.remove()
    assert patch == expected, (patch, expected)
    return gaps


def controlled_transfer(model, q, window, data, w1, w2, memory, results, transport):
    k = q["held"]
    c = q["candidates"][k]
    # No new data can affect the main answers. This is the first diagnostic execution of slot k.
    yc = simulate(parse(q["codes"][k]), q["observed"])
    other = model.pair(window.prompt, window.reference, model.view(yc[window.left:]))
    if not float(other.key.norm()) or any(torch.equal(other.key, x.key) for x in data.branches):
        results["held_status"] = "same_observation"
        return
    results["held_status"] = "eligible"
    baseline = model.pair(window.prompt, window.reference, window.reference)
    bad, _, _ = replace(data, branches=data.branches[::-1]).update(model, w1, memory, transport=transport)

    def gap(pair, weight):
        return (model.score(pair, weight, c, grad=False)[0]
                - model.score(pair, weight, "edit()", grad=False)[0])
    assert not float(baseline.key.norm())
    base = gap(baseline, w1)
    for name, state in (("before", w1), ("paired", w2), ("swapped", bad)):
        if state is not w1:
            assert gap(baseline, state) == base
        results["held_"+name] = gap(other, state)-base


def diagnose(model, r):
    start = perf_counter()
    sid = r["id"]
    with av.open(str(CACHE/"inputs"/(sid+".mp4"))) as container:
        source = np.stack(list(islice(source_frames(container), LAST)))
    _, _, w1, memory, drift1 = recover(model, source, r["common"], r["write1"], model.zero, [])
    q = r["selections"]["live"]
    assert q["context"] == q["training_context"]
    window, data, w2, _, drift2 = recover(model, source, q, r["write2"], w1, memory)
    replay = sorted(q["selected"]) != sorted(r["selections"]["reset"]["selected"])
    if replay:
        for label, w in (("live", w1), ("reset", model.zero)):
            early = r["pending"][label]
            previous = None if early["cancelled"] else early["patch"]
            generated = propose(model, window.pair, w, window.program, SEED+2, previous)
            assert generated == r["selections"][label]["candidates"]
    scores, grads = zip(*(model.score(window.pair, w1, patch) for patch in q["candidates"]))
    np.testing.assert_allclose(scores, q["scores"], rtol=1e-5, atol=1e-6)
    chosen, _ = choose(scores, grads, memory)
    assert list(chosen) == q["chosen"]
    no_history, _ = choose(scores, grads, [])
    del grads
    after = [model.score(window.pair, w2, patch, grad=False)[0] for patch in data.codes]
    i, j = chosen
    gain = (after[0]-after[1])-(scores[i]-scores[j])
    toward = gain*np.sign(q["errors"][1]-q["errors"][0])
    source_drift = max(abs(model.score(window.pair, w1, q["candidates"][n], grad=False)[0]-scores[n])
                       for n in chosen)
    results = dict(id=sid, proposals_replayed=int(replay), mode_drift1=drift1, mode_drift2=drift2, source_drift=source_drift,
                   identity_i=no_history[0], identity_j=no_history[1],
                   p_changes_pair=int(chosen != no_history), source_gap_shift=gain,
                   towards_lower_error=toward if q["errors"][1] != q["errors"][0] else None,
                   held_status="repeat", held_before=None, held_paired=None, held_swapped=None)
    preds = r["predictions"]
    final = window.with_context(final_context(q))
    rows = []
    for label, w in (("S11", w2), ("reset", model.zero)):
        gaps = competing_tokens(model, final, w, window.program, preds[label]["patch"])
        rows.extend(dict(id=sid, label=label, offset=n, first=a, second=b, margin=g) for n,a,b,g in gaps)
    held = canonical(parse(q["codes"][q["held"]]))
    if all(held != canonical(parse(c)) for c in preds["S11"]["executed"]):
        controlled_transfer(model, q, window, data, w1, w2, memory, results, "alpha" in r["write2"])
    results["seconds"] = perf_counter()-start
    return results, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    cases = [read(folder/(sid+".json")) for sid in SMALL]
    net = GroundedCoder()
    diagnostics, margins = [], []
    for case in cases:
        result, tokens = diagnose(net, case)
        print(result["id"], result["held_status"], round(result["seconds"], 2), flush=True)
        diagnostics.append(result)
        margins.extend(tokens)
    write(folder/"transfer.csv", diagnostics)
    write(folder/"margins.csv", margins)
