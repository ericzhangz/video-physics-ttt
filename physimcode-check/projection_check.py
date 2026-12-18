"""Post-hoc numerical sensitivity on all nine exact prefixes. No new SGD or free decoding."""
import csv
import json

import av
import torch

from cohort import SMALL
from fast_weight import unit
from fetch import CACHE
from inflight import ARMS, OUT, PREFIX, PROMPT, source_frames
from learner import Coder, TAG
from mechanics import filmstrip


class Projection:
    arms = ARMS

    def __init__(self, coder, trace):
        self.trace = trace
        prefix = trace["programs"][0].rsplit(".", 1)[0] + "."
        self.forced = coder.tok.encode(prefix, add_special_tokens=False)
        self.eos = coder.tok.eos_token_id
        self.ids = [coder.tok.encode(str(i), add_special_tokens=False)[0] for i in range(10)]
        self.keys = []
        self.pos = -1
        assert len(self.forced)+1 == trace["choices"]["tenths"]["token"]

    def put(self, ids):
        self.pos += 1

    def end(self):
        assert self.pos == len(self.forced)+1

    def __call__(self, input_ids, scores):
        tok = self.forced[self.pos] if self.pos < len(self.forced) else self.eos
        scores.fill_(-torch.inf)
        scores[:, tok] = 0.
        return scores

    def read(self, module, args, output):
        if self.pos+1 in (self.trace["choices"][n]["token"] for n in ("low","high")):
            self.keys.append(unit(args[0][0,-1].float().cpu()))
        if self.pos != len(self.forced):
            return
        assert module.bias is None
        h = args[0][0,-1].float().cpu()
        gate = float(unit(self.keys[0]+self.keys[1]) @ unit(h))
        assert abs(gate-self.trace["gate"]) < 1e-6
        base = output[0,-1,self.ids].float().cpu()
        assert base.tolist() == self.trace["native"]
        # Retain the original bf16 activations and weights, change the last dot product only.
        fp = module.weight[self.ids].float().cpu() @ h
        shift = torch.tensor(self.trace["late_matched"])
        a, b = int(fp.argmax()), int((fp+shift).argmax())
        self.result = dict(id=self.trace["id"], delayed_fp=a, immediate_fp=b,
                           fp_gap=float(fp.topk(2).values.diff().abs().item()),
                           fp_5_minus_0=float(fp[5]-fp[0]), bf16_5_minus_0=float(base[5]-base[0]),
                           max_projection_difference=float((fp-base).abs().max()))


def main():
    coder = Coder(frozen=True)
    results = []
    for sid in SMALL:
        with av.open(str(CACHE/"inputs"/(sid+".mp4"))) as container:
            frames = source_frames(container)
            view = coder.encode(filmstrip([next(frames) for _ in range(PREFIX)]))
        frozen = Projection(coder, json.loads((OUT/(sid+".json")).read_text(encoding="utf8")))
        coder.generate_paired(coder.prepare(TAG+"\n"+PROMPT, [view]), frozen)
        results.append(frozen.result)
        print(frozen.result, flush=True)
    with (OUT/"projection.csv").open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
