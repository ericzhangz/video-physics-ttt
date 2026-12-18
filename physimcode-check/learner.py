"""Qwen3-VL with a frozen backbone or single-sample LoRA."""
from contextlib import contextmanager
from dataclasses import dataclass
import math
from time import perf_counter
from unittest.mock import patch

import torch
import torch.nn as nn
from torch.nn import functional as F
from transformers import AutoProcessor, GenerationConfig, Qwen3VLForConditionalGeneration
from safetensors.torch import save_file, load_file

from fetch import MODELS

MODEL = MODELS / 'Qwen3-VL-2B-Instruct'
TAG = "<|vision_start|><|image_pad|><|vision_end|>"
TAU, ANCHOR, RATE, RANK = 0.1, 0.05, 0.0002, 8


class Adapt(nn.Module):
    """Frozen bf16 base and float32 low rank update, alpha = rank."""
    def __init__(self, layer):
        super().__init__()
        self.base = layer
        self.A = nn.Parameter(torch.empty(RANK, layer.in_features, device="cuda"))
        self.B = nn.Parameter(torch.zeros(layer.out_features, RANK, device="cuda"))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        z = F.linear(F.linear(x.float(), self.A), self.B)
        return self.base(x) + z.to(x.dtype)


def scores_to_losses(s):
    ii, ji, ij, jj = s.unbind()
    gamma = (ii-ji) - (ij-jj)
    positive, negative = (ii+jj)/2, (ji+ij)/2
    contrast = F.softplus(-gamma/TAU)
    return dict(gamma=gamma, positive=positive, negative=negative, contrast=contrast,
                pair=contrast-2*ANCHOR*positive, sft=-positive)


@dataclass
class View:
    pixels: torch.Tensor
    grid: torch.Tensor
    features: torch.Tensor
    deep: list
    residual: torch.Tensor | None = None


@dataclass
class Input:
    ids: torch.Tensor
    views: tuple


class Coder:
    def __init__(self, *, frozen=False):
        torch.set_num_threads(3)
        torch.manual_seed(20261218)
        self.proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
        self.tok = self.proc.tokenizer
        self.tok.padding_side = "right"
        self.net = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL, local_files_only=True, device_map={"": 0}, dtype=torch.bfloat16,
            attn_implementation="sdpa").eval().requires_grad_(False)
        self.lm = self.net.model.language_model
        self.merger = self.net.model.visual.merger
        self.encodes = 0
        self.gen_tokens = 0
        if frozen:
            return
        self.merger.linear_fc2 = Adapt(self.merger.linear_fc2)
        for layer in self.lm.layers[-2:]:
            for key in ("q_proj", "v_proj"):
                setattr(layer.self_attn, key, Adapt(getattr(layer.self_attn, key)))
        self.params = {k: p for k, p in self.net.named_parameters() if p.requires_grad}
        assert len(self.params) == 10 and self.net.config.text_config.attention_dropout == 0
        self.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.initial = {k: p.detach().clone() for k, p in self.params.items()}
        self.opt = None
        self.reset()

    @torch.no_grad()
    def reset(self, saved=None):
        state = self.initial if saved is None else load_file(str(saved), device="cuda:0")
        assert set(state) == set(self.params)
        for k, p in self.params.items():
            p.copy_(state[k])
        self.opt = torch.optim.AdamW(self.params.values(), lr=RATE, weight_decay=0, foreach=False)
        self.opt.zero_grad(set_to_none=True)
        self.net.model.rope_deltas = None
        self.net.eval()

    def save(self, path):
        save_file({k: p.detach().cpu() for k, p in self.params.items()}, str(path))

    @torch.no_grad()
    def encode(self, image):
        """Cache the tensor BEFORE trainable fc2. DeepStack paths are frozen."""
        data = self.proc.image_processor(images=[image], return_tensors="pt").to("cuda")
        pixels, grid = data.pixel_values.to(torch.bfloat16), data.image_grid_thw
        assert grid.tolist() == [[1, 24, 24]], grid.tolist()
        activations = []
        hook = self.merger.linear_fc2.register_forward_pre_hook(
            lambda _, args: activations.append(args[0].detach()))
        try:
            _, deep = self.net.model.get_image_features(pixels, grid)
        finally:
            hook.remove()
        self.encodes += 1
        assert len(activations) == 1 and len(deep) == 3
        return View(pixels, grid, activations[0], [v.detach() for v in deep])

    def prepare(self, prompt, views):
        assert prompt.count(TAG) == len(views)
        text = self.tok.apply_chat_template([{"role": "user", "content": prompt}],
                                             tokenize=False, add_generation_prompt=True)
        # All views are 384x384 (24x24 vision patches, merged 2x2).
        text = text.replace("<|image_pad|>", "<|image_pad|>"*144)
        ids = self.tok(text, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda")
        assert int((ids == self.net.config.image_token_id).sum()) == len(views)*144
        return Input(ids, tuple(views))

    @contextmanager
    def visuals(self, views, native=False):
        pixels = torch.cat([v.pixels for v in views])
        grid = torch.cat([v.grid for v in views])
        inputs = {"pixel_values": pixels, "image_grid_thw": grid}
        if native:
            yield inputs
            return
        def features(pixel_values, image_grid_thw):
            assert tuple(image_grid_thw.shape) == (len(views), 3)
            # Keep the same bf16 matrix shapes as the single-image encoder.
            def project(v):
                base = self.merger.linear_fc2(v.features)
                if v.residual is None:
                    return base
                return (base.float() + v.residual).to(base.dtype)
            proj = tuple(project(v) for v in views)
            stacks = [torch.cat(items) for items in zip(*(v.deep for v in views))]
            return proj, stacks
        with patch.object(self.net.model, "get_image_features", features):
            yield inputs

    @torch.no_grad()
    def generate(self, inputs, max_tokens, structure=None, *, sample=False):
        self.net.eval()
        opts = {}
        if structure is not None:
            opts["prefix_allowed_tokens_fn"] = structure.allowed(self.tok, inputs.ids.shape[-1])
        config = GenerationConfig(do_sample=sample, max_new_tokens=max_tokens,
                                  eos_token_id=self.tok.eos_token_id, pad_token_id=self.tok.pad_token_id,
                                  use_cache=True)
        with self.visuals(inputs.views) as media:
            seq = self.net.generate(input_ids=inputs.ids, attention_mask=torch.ones_like(inputs.ids),
                                    **media, generation_config=config, use_model_defaults=False,
                                    do_sample=sample, **opts)
        continuation = seq[0, inputs.ids.shape[-1]:]
        self.gen_tokens += len(continuation)
        return self.tok.decode(continuation, skip_special_tokens=False).removesuffix(self.tok.eos_token).strip()

    @torch.no_grad()
    def generate_paired(self, inputs, experiment):
        """One cached decoding call, with the same source prompt in every arm."""
        rows = len(experiment.arms)
        ids = inputs.ids.repeat(rows, 1)
        config = GenerationConfig(do_sample=False, max_new_tokens=160, use_cache=True,
                                  eos_token_id=self.tok.eos_token_id, pad_token_id=self.tok.pad_token_id)
        hook = self.net.lm_head.register_forward_hook(experiment.read)
        try:
            with self.visuals(inputs.views * rows) as media:
                seq = self.net.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                        **media, generation_config=config, use_model_defaults=False,
                                        logits_processor=[experiment], streamer=experiment)
        finally:
            hook.remove()
        return seq[:, ids.shape[1]:].tolist()

    def scores(self, prompt, views, codes, native=False):
        """Four separate single-image calls. Only the unpadded patch contributes."""
        prefix = self.prepare(prompt, [views[0]]).ids
        patches = [self.tok(c,add_special_tokens=False,return_tensors="pt").input_ids.cuda() for c in codes]
        result = []
        for view in views:
            for ids in patches:
                tokens = torch.cat([prefix,ids],dim=1)
                with self.visuals([view], native=native) as media:
                    pred = self.net(input_ids=tokens, attention_mask=torch.ones_like(tokens), **media,
                                    use_cache=False, logits_to_keep=ids.shape[1]+1)
                result.append(-F.cross_entropy(pred.logits[0,:-1].float(),ids[0]))
        return torch.stack(result)

    @torch.no_grad()
    def metrics(self, prompt, views, codes):
        s = self.scores(prompt, views, codes)
        return {"scores": s.tolist(), **{k: float(v) for k, v in scores_to_losses(s).items()}}

    def update(self, prompt, views, codes, objective):
        assert objective in ("pair", "sft")
        start = perf_counter()
        self.opt.zero_grad(set_to_none=True)
        self.lm.train()  # non-reentrant activation checkpointing, dropout is zero
        s = self.scores(prompt, views, codes)
        losses = scores_to_losses(s)
        before = {"scores": s.detach().tolist(), **{k: float(v.detach()) for k,v in losses.items()}}
        losses[objective].backward()
        norms = {k: float(torch.linalg.vector_norm(p.grad)) for k,p in self.params.items()}
        if not all(math.isfinite(g) for g in norms.values()):
            raise FloatingPointError(norms)
        self.opt.step()
        self.net.eval()
        self.opt.zero_grad(set_to_none=True)
        after = self.metrics(prompt, views, codes)
        if not all(math.isfinite(z) for z in after["scores"]):
            raise FloatingPointError(after)
        return {"objective": objective, "before": before, "after": after, "grad_norm": norms,
                "seconds": perf_counter()-start}
