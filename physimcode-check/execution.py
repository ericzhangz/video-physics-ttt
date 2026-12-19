"""Frozen features and causal token readout. Only the caller supplies visible frames."""
import math

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModel

from causal_blocks import GUIDE, KNOBS, position
from edits import Revision
from fetch import MODELS
from learner import Coder, TAG
from mechanics import filmstrip
from moments import ExecutionModel


def initial_position(frame):
    """Use the visible bright endpoint when the red body is clipped at the edge."""
    point = position(frame)
    if np.isfinite(point).all():
        return point, False
    intensity = frame.mean(-1)
    # Subtract the horizontal floor and use the right edge at half contrast.
    bright = intensity - np.median(intensity, axis=1, keepdims=True)
    row, col = np.nonzero(bright > bright.max()/2)
    if not len(col):
        raise ValueError("no foreground endpoint in the initial frame")
    return np.array([col.max(), row[col == col.max()].mean()]), True


class Vision:
    """One unit CLS and one unit motion descriptor per frame, without center-cropping."""
    def __init__(self):
        self.dino = AutoModel.from_pretrained(MODELS/"dinov2-base", local_files_only=True,
                                             dtype=torch.bfloat16).eval().requires_grad_(False).cuda()
        self.mean = torch.tensor([.485, .456, .406], device="cuda")[:, None, None]
        self.std = torch.tensor([.229, .224, .225], device="cuda")[:, None, None]

    @torch.no_grad()
    def __call__(self, frames, previous=None):
        xy = np.array([position(x) for x in frames])
        predecessor = xy[0] if previous is None else position(previous)
        v = np.diff(xy, prepend=predecessor[None], axis=0)
        valid = np.isfinite(xy).all(1)
        # One unit at half-frame displacement, or half-frame per second.
        motion = np.column_stack(((xy-[180, 90])/[180, 90], v/[18, 9], valid, ~valid))
        motion = torch.tensor(np.nan_to_num(motion), dtype=torch.float32, device="cuda")
        features = []
        # Keep the same BF16 shape as the actual streaming camera.
        for frame in frames:
            x = torch.as_tensor(np.array(frame)[None], device="cuda").permute(0, 3, 1, 2)
            x = F.interpolate(x.float()/255, (224,224), mode="bicubic", align_corners=False)
            x = ((x.clamp(0, 1)-self.mean)/self.std).bfloat16()
            features.append(self.dino(x).last_hidden_state[:, 0].float())
        cls = F.normalize(torch.cat(features), dim=-1)
        return torch.cat((cls, F.normalize(motion, dim=-1)), -1) / math.sqrt(2)


class Decoder(Coder):
    def __init__(self):
        super().__init__(frozen=True)
        self.inner = ExecutionModel().cuda()
        self.output = self.net.lm_head.weight

    def view(self, frames):
        return self.encode(filmstrip(frames))

    def paths(self, base, policies, tick=None):
        """As in decode, but each policy sees the cumulative feature of each legal child."""
        current = [0] * len(policies)

        def wrap(row, choose):
            def step(prefix, options, logits, keys):
                children = current[row] + self.inner.increments(keys, base, prefix, options)
                ix = choose(prefix, options, logits, children)
                current[row] = children[ix].clone()
                return ix
            return step
        decoded = self.decode([wrap(i, p) for i, p in enumerate(policies)], tick=tick)
        return [(text, x) for (text, _), x in zip(decoded, current, strict=True)]

    def context(self, base, source, sim):
        self.rule = Revision(base)
        self.inputs = self.prepare(f"""{GUIDE}
Current program: {base.code()}
Simulation {TAG} Observed motion {TAG}
Make a physical correction to match the observation. Return one Python call.
Use edit(field=value) or edit(field=value,field=value) to change parameters or add terms.
Fields: {KNOBS[base.kind]}. Use decimal literals. Use keep() to keep the draft.
To change the type, write a replacement pendulum(L=length), ball(v0=speed,angle=degrees)
or spring(k=stiffness). To remove an existing term use remove(term).""",
                                   [self.view(sim), self.view(source)])
        self.allowed = self.rule.allowed(self.tok, self.inputs.ids.size(1))

    @torch.no_grad()
    def decode(self, policies, tick=None, *, token_ids=False):
        """One KV-cached generation. Supply legal IDs instead of legacy keys on internal reads."""
        from transformers import GenerationConfig
        # Keep both paired and single reads at batch two. BF16 hidden states can
        # change with the GEMM shape. A spare row never calls the real policy.
        count = len(policies)
        if count not in (1, 2):
            raise ValueError("decode one code or a simultaneous pair")
        n = 2
        if count == 1:
            policies = [policies[0], force("keep()")]
        inputs = self.inputs
        ids = inputs.ids.repeat(n, 1)
        keys = [[] for _ in policies]
        eos = self.tok.eos_token_id
        hidden = []

        def capture(layer, args):
            hidden.append(args[0][:, -1].detach())

        def decisions(input_ids, scores):
            if tick is not None:
                tick()
            h = hidden.pop()
            result = torch.full_like(scores, -torch.inf)
            for row, policy in enumerate(policies):
                legal = self.allowed(row, input_ids[row])
                if len(legal) == 1:
                    token = legal[0]
                else:
                    if len(legal)>64:
                        raise ValueError("unexpected grammar width")
                    actions = torch.tensor(legal, device=h.device)
                    rows = self.output.index_select(0, actions).float()
                    logits = rows @ h[row].float()
                    k = actions if token_ids else self.inner.keys(h[row].expand_as(rows), rows)
                    prefix = self.tok.decode(input_ids[row, ids.size(1):].tolist(), skip_special_tokens=True)
                    choices = [self.tok.decode([a]) for a in legal]
                    ix = policy(prefix, choices, logits, k)
                    token = legal[ix]
                    keys[row].append(k[ix])
                result[row, token] = 0
            return result

        config = GenerationConfig(max_new_tokens=48, use_cache=True, do_sample=False,
                                  eos_token_id=eos, pad_token_id=self.tok.pad_token_id)
        hook = self.net.lm_head.register_forward_pre_hook(capture)
        try:
            with self.visuals(inputs.views*n) as media:
                seq = self.net.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **media,
                                        generation_config=config, use_model_defaults=False,
                                        logits_processor=[decisions])
        finally:
            hook.remove()
        texts = self.tok.batch_decode(seq[:, ids.size(1):], skip_special_tokens=True)
        if not all(t.endswith(")") for t in texts):
            raise ValueError(texts)
        return [(t, torch.stack(k)) for t, k in zip(texts, keys)][:count]


def zero_keep(prefix, options, values):
    """An explicit keep() has a known, deterministic zero response."""
    if not prefix:
        for i, token in enumerate(options):
            if "keep()".startswith(token):
                values[i] = 0
    return values


def force(text):
    def choose(prefix, options, logits, keys):
        matches = [j for j, opt in enumerate(options) if text.startswith(prefix+opt)]
        if len(matches) != 1:
            raise ValueError((text, prefix, options))
        return matches[0]
    return choose
