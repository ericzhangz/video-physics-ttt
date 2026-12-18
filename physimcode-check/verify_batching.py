"""Stress the changed final answers with the native two-image encoding order.

This only changes the visual execution at readout. Training records, states and
random numbers remain fixed. No score or evaluator is loaded.
"""
import argparse
from contextlib import contextmanager
from functools import partial
from itertools import islice
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
import torch
import torch.nn.functional as F

from causal_blocks import LAST, SEED, final_context, propose, save
from cohort import SMALL
from diagnose_grounding import recover
from fetch import CACHE
from grounding import GroundedCoder, difference
from inflight import source_frames
from score_grounding import read


@contextmanager
def native(model, weight):
    """Insert the exact same operator after a joint, uncached vision pass."""
    calls = []
    def inject(module, inputs, z):
        assert z.shape == (288, 2048)
        base, y = z.chunk(2)
        key = difference(y, base)
        updated = (y.float()+F.linear(key, weight)).to(y.dtype)
        if weight is model.zero:
            assert torch.equal(y, updated)
        calls.append(True)
        return torch.cat([base, updated])
    hook = model.merger.register_forward_hook(inject)
    try:
        # The native path ignores cached visual projections including their residual.
        with patch.object(model, "visuals", partial(model.visuals, native=True)):
            yield
    finally:
        hook.remove()
    assert calls


def check(model, record):
    with av.open(str(CACHE/"inputs"/(record["id"]+".mp4"))) as container:
        source = np.stack(list(islice(source_frames(container), LAST)))
    q = record["selections"]["live"]
    _, _, w1, memory, _ = recover(model, source, record["common"], record["write1"], model.zero, [])
    window, data, w2, _, _ = recover(model, source, q, record["write2"], w1, memory)
    control, _, _ = data.update(model, w1, memory)
    final = window.with_context(final_context(q))
    results = dict(final={}, acquisition={})
    for label, w in (("S11", w2), ("reset", model.zero), ("previous", w1), ("unconstrained_step", control)):
        cached = model.patch(final, w, window.program)
        if label in record["predictions"]:
            assert cached == record["predictions"][label]["patch"]
        with native(model, w):
            joint = model.patch(final, w, window.program)
        results["final"][label] = dict(cached=cached, joint=joint)
    for label, w in (("live", w1), ("reset", model.zero)):
        early = record["pending"][label]
        pending = None if early["cancelled"] else early["patch"]
        with native(model, w):
            candidates = propose(model, window.pair, w, window.program, SEED+2, pending)
        results["acquisition"][label] = dict(cached=record["selections"][label]["candidates"], joint=candidates)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    changed = {}
    for sid in SMALL:
        r = read(folder/(sid+".json"))
        p = r["predictions"]
        if any(p["S11"]["code"] != p[label]["code"] for label in ("reset", "previous")):
            changed[sid] = r
    if changed:
        coder = GroundedCoder()
    output = {sid:check(coder, r) for sid,r in changed.items()}
    save(folder/"batching.json", output)
    print(output)
