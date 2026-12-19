"""Support recall and out-of-support diagnostics on fixed Stage 1 development traces."""
from itertools import islice
import json

import av
import numpy as np
import torch

from causal_blocks import EARLY, LAST, simulate
from cohort import EXECUTION_RESULTS, SMALL
from execution import Decoder, Vision, force, initial_position
from fetch import CACHE
from inflight import source_frames
from measure_execution import table, truth
from mechanics import parse
from moments import PathWrite
from retention import OUT


def coverage(axes, target):
    """Ex post fraction of response energy in a span with free coefficients per time."""
    x = axes.transpose(0, 1)
    y = target.unsqueeze(-1)
    gram = x @ x.mT
    projection = x.mT @ (torch.linalg.pinv(gram, hermitian=True) @ (x @ y))
    return 1. - float((y-projection).square().sum() / y.square().sum()) if y.count_nonzero() else None


@torch.no_grad()
def diagnose(sid, dec, vision):
    record = json.loads((EXECUTION_RESULTS / "dev" / f"{sid}.json").read_text())
    base = parse(record["base"])
    with av.open(str(CACHE / "inputs" / f"{sid}.mp4")) as clip:
        source = list(islice(source_frames(clip), LAST))
    origin, _ = initial_position(source[0])
    ref = simulate(base, LAST)
    dec.context(base, np.stack(source[:EARLY]), ref[:EARLY])
    b, v = vision(ref), vision(source)
    trials = dec.paths(b, [force(s) for s in record["support"]])

    def execute(text):
        return vision(simulate(dec.rule.execute(text, origin), LAST))

    support = torch.stack([execute(text) for text, _ in trials])
    w = PathWrite(b, torch.stack([x for _, x in trials]), support)
    held, = dec.paths(b, [force(record["calibration"][2]["patch"])])
    forecasts = w.gain(torch.stack([x for _, x in trials + [held]]), v).tolist()
    # No third execution or stored score used above.
    outcomes = [*support, execute(held[0])]
    rows = []
    for j, (z, old) in enumerate(zip(outcomes, record["calibration"], strict=True)):
        real = truth(b, v, z)["joint"]
        if abs(real-old["joint"]) > 1.e-6:
            raise AssertionError((sid, j, "physical replay mismatch", real, old["joint"]))
        if j < 2 and abs(real-forecasts[j]) > 1.e-6:
            raise AssertionError((sid, j, "write/read mismatch", real, forecasts[j]))
        rows.append(dict(id=sid, slot=j, patch=old["patch"],
                         held_new=int(j == 2 and record["new_response"] and record["new_program"]),
                         gain=real, original=old["nonlinear"], lookup=old["lookup"],
                         path=forecasts[j], span=coverage(support-b, z-b),
                         with_base=coverage(torch.cat([support-b, b[None]]), z-b)))
    return rows


if __name__ == "__main__":
    decoder, encoder = Decoder(), Vision()
    data = []
    for sid in SMALL:
        rows = diagnose(sid, decoder, encoder)
        data.extend(rows)
        print(sid, rows[-1], flush=True)
    table(OUT / "prediction.csv", data)
