"""Video-to-program diagnostics with two causal acquisition points and no scoring access."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
from pathlib import Path
from threading import Event
from time import perf_counter

import av
import numpy as np
import torch
import transformers
from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

from cohort import SMALL
from edits import Grammar, apply, atoms, kwargs, SCALE
from fast_weight import centroid
from fetch import CACHE, ROOT
from grounding import (ANCHOR, FRACTION, TAU, TAG, GroundedCoder, TrainingPair,
                       choose, entropy_rank, inner, project)
from inflight import base_program, source_frames
from mechanics import FPS, frames_of, visible_error

EARLY, LAST = 12, 60
OUT = ROOT / "outputs" / "causal-blocks"
SEED = 20261218
GUIDE = """Eight chronological frames per sheet, row by row, 10 source frames per second.
The object in red is the moving body. Use SI units. Positive angles point right from vertical
for a pendulum and upward from horizontal in degrees for a ball."""
INITIAL = GUIDE + """
Choose the appropriate physical simulation and estimate its scale from the observed motion.
A rod swinging about a fixed upper pivot uses pendulum(L=length).
A flying ball under gravity uses ball(v0=speed,angle=degrees).
A horizontal mass attached to a coil uses spring(k=stiffness).
Give only the correct Python constructor with decimal estimates."""
KNOBS = {
    "ball":"v0 speed, angle launch degrees, x0 y0 initial position, r radius, e restitution, mu floor friction",
    "spring":"u0 displacement, v0 initial speed, m mass, k stiffness, b viscous damping",
    "pendulum":"theta0 initial radians, omega0 initial angular speed, L length, m mass, b drag, A and w sinusoidal drive",
}


def simulate(program, n):
    return np.stack(list(frames_of(program, n, online=True)))


def position(frame):
    # No physical event is inferred from a frame without a detected red body.
    if not np.any((frame[:, :, 0] > frame[:, :, 1]) & (frame[:, :, 0] > frame[:, :, 2])):
        return np.full(2, np.nan)
    return centroid(frame)


def locate(source, reference):
    """Earliest three-frame discrepancy greater than one 60x30 comparison cell."""
    errors = np.linalg.norm(np.asarray(source)-np.asarray(reference), axis=1)
    over = errors > 6.
    hits = np.flatnonzero(over[:-2] & over[1:-1] & over[2:])
    first = int(hits[0]) if len(hits) else None
    start = min(len(errors)-8, max(0, first-2)) if first is not None else 0
    return start, first, errors


def turning(points, kind):
    if len(points) < 5:
        return None
    a, b, c = points[-5], points[-3], points[-1]
    before, after = b-a, c-b
    if kind == "ball" and b[1] >= 108 and before[1] > 1 and after[1] < -1:
        return "impact"
    if min(abs(before[0]), abs(after[0])) > 1 and before[0]*after[0] < 0:
        return "turn"
    return None


def watch(stream, initial, base, base_frames, clock, revoke):
    """The source advances while uncommitted next edits are being written."""
    video, sims = list(initial), list(base_frames)
    src, ref = [position(f) for f in video], [position(f) for f in sims]
    sim = frames_of(base, LAST, online=True)
    for _ in range(EARLY):
        next(sim)
    stamp, start = [], perf_counter()
    event = None
    timer = Event()
    for n in range(EARLY+1, LAST+1):
        timer.wait(max(0, start+(n-EARLY)/FPS-perf_counter()))
        video.append(next(stream))
        stamp.append(clock())
        sims.append(next(sim))
        src.append(position(video[-1]))
        ref.append(position(sims[-1]))
        mode = turning(src, base.kind)
        if event is None and mode:
            _, _, errors = locate(src, ref)
            pre = errors[:-3]
            aligned = bool(np.isfinite(pre).all() and np.max(pre) <= 6.)
            event = dict(event=mode, frame=n, aligned=aligned, abort_ms=clock())
            revoke.set()
    left, div, _ = locate(src, ref)
    return (np.stack(video), np.stack(sims), left,
            dict(event=event, arrivals_ms=stamp, divergence=None if div is None else div+1))


def focus(event):
    if event is None:
        return "Continue the current motion analysis."
    if not event["aligned"]:
        return "The motion changed direction. There was already a discrepancy before it. Recheck the earlier dynamics."
    if event["event"] == "impact":
        return "The approach matched through contact. Redirect the unfinished edit to rebound or floor response."
    return "A reversal followed a matching approach. Reconsider the restoring force and decay near the reversal."


class Revoke(StoppingCriteria):
    def __init__(self, event, clock, tokenizer, length):
        self.event, self.clock, self.tokenizer, self.length = event, clock, tokenizer, length
        self.ready = [None, None]
        self.first_ms = None

    def __call__(self, input_ids, scores, **kwargs):
        stamp = self.clock()
        if self.first_ms is None:
            self.first_ms = stamp
        for i, suffix in enumerate(input_ids[:, self.length:]):
            if self.ready[i] is None and self.tokenizer.decode(suffix.tolist()).endswith(")"):
                self.ready[i] = stamp
        return torch.full((len(input_ids),), self.event.is_set(), device=input_ids.device, dtype=torch.bool)


@torch.no_grad()
def preview(model, stream, initial, base, sims, pair, weight, clock):
    """Run both pending reads on the same decoder ticks. The video thread can revoke both."""
    stop = Event()
    tokens = pair.inputs.ids.repeat(2, 1)
    offset = tokens.shape[1]
    tracker = Revoke(stop, clock, model.tok, offset)
    views = pair.read(weight).views + pair.read(model.zero).views
    config = GenerationConfig(max_new_tokens=48, do_sample=False, use_cache=True,
                              eos_token_id=model.tok.eos_token_id, pad_token_id=model.tok.pad_token_id)
    grammar = Grammar(base, trial=True).allowed(model.tok, offset)
    with ThreadPoolExecutor(1) as executor, model.visuals(views) as media:
        began = clock()
        monitor = executor.submit(watch, stream, initial, base, sims, clock, stop)
        seq = model.net.generate(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                                 generation_config=config, use_model_defaults=False, **media,
                                 stopping_criteria=StoppingCriteriaList([tracker]),
                                 prefix_allowed_tokens_fn=grammar)
        returned = clock()
        result = monitor.result()
    model.gen_tokens += seq[:, offset:].numel()
    event = result[-1]["event"]
    proposals = {}
    for i, label in enumerate(("live", "reset")):
        raw = "edit(" + model.tok.decode(seq[i, offset:].tolist(), skip_special_tokens=True)
        ready = tracker.ready[i]
        if not event and ready is None:
            raise ValueError("unfinished provisional edit")
        status = "retained"
        if event:
            status = ("revoked_ready" if ready is not None and ready <= event["abort_ms"]
                      else "before_first_token" if event["abort_ms"] < tracker.first_ms else "during_decode")
        proposals[label] = dict(begin_ms=began, first_token_ms=tracker.first_ms, ready_ms=ready,
                                returned_ms=returned, text=raw, patch=raw if ready is not None else None,
                                status=status, cancelled=bool(event))
    return proposals, result


def history(record):
    return " | ".join(f"{s} rendered error {e:.3f}" for s,e in zip(record["selected"],record["errors"],strict=True))


def final_context(record):
    return record["training_context"]+"\nCurrent probes: "+history(record)


def question(program, n, left, context):
    return f"""{GUIDE}
Current executable program C = {program.code()}
Adjustable fields: {KNOBS[program.kind]}.
{context}
Frames {left+1} to {n}. Current simulation {TAG}
Target to explain {TAG}
Infer the physical difference. Write an edit to C that makes the simulation follow the target.
Set one or two named fields to new decimal values. Absent extra forces or contact terms are zero.
Use a Python call edit(name=value) or edit(name=value,name=value). No commentary."""


@dataclass
class Window:
    model: GroundedCoder
    program: object
    source: np.ndarray
    base: np.ndarray
    left: int
    context: str = ""

    def __post_init__(self):
        self.prompt = question(self.program, len(self.source), self.left, self.context)
        self.reference = self.model.view(self.base[self.left:])
        self.target = self.model.view(self.source[self.left:])
        self.pair = self.model.pair(self.prompt, self.reference, self.target)

    def with_context(self, context):
        prompt = question(self.program, len(self.source), self.left, context)
        return self.model.pair(prompt, self.reference, self.target)

    def error(self, frames):
        return visible_error(self.source, frames)


@dataclass
class Selection:
    record: dict
    training: TrainingPair
    patches: tuple
    errors: list
    programs: list
    rendered: list
    held: str
    h: torch.Tensor
    ask: torch.Tensor
    d0: float
    question: object


def feedback(window, patches, renders, context):
    model = window.model
    prompt = question(window.program, len(window.source), window.left, context)
    branches = tuple(model.pair(prompt, window.reference, model.view(f[window.left:])) for f in renders)
    distinct = not torch.equal(branches[0].key, branches[1].key)
    anchor = distinct and all(float(b.key.norm()) > 0 for b in branches) and all(len(atoms(t)) == 1 for t in patches)
    source = window.pair if window.context == context else window.with_context(context)
    return TrainingPair(branches, patches, distinct, anchor, source)


def propose(model, pair, weight, base, seed, pending=None):
    first = pending or model.patch(pair, weight, base, trial=True)
    field, = atoms(first)
    second = model.patch(pair, weight, base, trial=True, seed=seed, exclude_field=field)
    third = model.patch(pair, weight, base, trial=True, seed=seed+1)
    return [first, second, third]


def acquire(window, weight, memory, context, seed, pending=None, training_context=None):
    start = perf_counter()
    model, base = window.model, window.program
    pair = window.with_context(context)
    candidates = propose(model, pair, weight, base, seed, pending)
    programs = [apply(base, p) for p in candidates]
    scores, grads = zip(*(model.score(pair, weight, c) for c in candidates))
    (i, j), values = choose(scores, grads, memory)
    k = 3-i-j
    selection_s = perf_counter()-start
    # No extra execution for the unused slot. It may duplicate an executed program.
    null_s, null_g = model.score(pair, weight, "edit()")
    h, ask = grads[k]-null_g, grads[i]-grads[j]
    chosen = [programs[i], programs[j]]
    patches = (candidates[i], candidates[j])
    start = perf_counter()
    renders = [simulate(p, len(window.source)) for p in chosen]
    errors = [window.error(f) for f in renders]
    training_context = context if training_context is None else training_context
    training = feedback(window, patches, renders, training_context)
    record = dict(candidates=candidates, codes=[p.code() for p in programs], chosen=[i, j], held=k,
                  scores=scores, pair_priorities=values, selected=list(patches), errors=errors,
                  selection_s=selection_s, simulation_and_encoding_s=perf_counter()-start,
                  context=context, training_context=training_context,
                  held_unique=programs[k] not in chosen and programs[k] != base,
                  observed=len(window.source), from_frame=window.left+1,
                  n_source_tokens=pair.inputs.ids.shape[1], base=base.code(), distinct=training.distinguishable)
    return Selection(record, training, patches, errors, chosen, renders, candidates[k],
                     h, ask, scores[k]-null_s, pair)


def learn(model, query, before, history_basis, transport):
    q = query.record
    assert q["context"] == q["training_context"]
    i, j = q["chosen"]
    source_grad = (q["scores"][i]-q["scores"][j], query.ask)
    updated, basis, audit = query.training.update(model, before, history_basis, transport=transport,
                                                  source_grad=source_grad)
    delta = updated-before
    predicted = float(inner(query.h, delta))
    score = model.score(query.question, updated, query.held, grad=False)[0]
    null = model.score(query.question, updated, "edit()", grad=False)[0]
    d2 = float(inner(delta, delta)+sum(inner(delta, b)**2 for b in history_basis))
    def cosine(h):
        h2 = float(inner(h, project(h, history_basis)))
        return float(inner(h, delta))/math.sqrt(h2*d2) if h2*d2 > 0 else None
    audit.update(held_predicted=predicted, held_actual=score-null-query.d0,
                 ask_alignment=cosine(query.ask), held_alignment=cosine(query.h),
                 source_relative=float((query.question.key @ delta.T).norm()/query.question.target_norm))
    return updated, basis, audit


def save(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False)+"\n", encoding="utf8")
    tmp.replace(path)


def draft(model, frames, origin=None):
    request = model.prepare(TAG+"\n"+INITIAL, [model.view(frames)])
    text = model.generate(request, 40, Grammar())
    kind, params = kwargs(text)
    if origin is None:
        origin = centroid(frames[0])
    base = base_program(kind, params[SCALE[kind]], origin)
    obj = type(base)(kind, base.values | params)
    return text, obj


def compare_acquisition(model, selection, memory):
    """Hold strings, prompt, base and P fixed while removing W from the next decision."""
    candidates = selection.record["candidates"]
    scores, grads = zip(*(model.score(selection.question, model.zero, c) for c in candidates))
    idx, priorities = choose(scores, grads, memory)
    live = torch.tensor(selection.record["scores"], dtype=torch.float64).softmax(0)
    reset = torch.tensor(scores, dtype=torch.float64).softmax(0)
    return dict(reset_scores=scores, reset_chosen=idx, reset_priorities=priorities,
                candidate_tv=float((live-reset).abs().sum()/2))


def run_episode(model, stream, transport):
    torch.cuda.reset_peak_memory_stats()
    start_time = perf_counter()
    model.backward_times.clear()
    start_tokens, start_views = model.gen_tokens, model.encodes
    def clock():
        return round(1000*(perf_counter()-start_time), 4)

    initial = [next(stream) for _ in range(8)]
    text, c0 = draft(model, initial)
    source = np.stack(initial+[next(stream) for _ in range(EARLY-len(initial))])
    first = Window(model, c0, source, simulate(c0, EARLY), 0)
    common = acquire(first, model.zero, [], "", SEED)
    first_decision = clock()
    w1, memory, write1 = learn(model, common, model.zero, [], transport)
    t_write1 = clock()
    costs = [first.error(first.base)]+common.errors
    index = int(np.argmin(costs))
    c1 = [c0]+common.programs
    c1 = c1[index]
    y1 = ([first.base]+common.rendered)[index]
    early = Window(model, c1, source, y1, 0)
    early_inputs = early.pair
    # Neither row may execute a proposal before the event monitor releases it.
    pending, observation = preview(model, stream, source, c1, y1, early_inputs, w1, clock)
    source2, reference, left, monitor_info = observation
    event = monitor_info["event"]
    second = Window(model, c1, source2, reference, left)
    ctx = history(common.record)+"\n"+focus(event)
    record = dict(initial=text, draft=c0.code(), common=common.record, write1=write1,
                  costs=costs, base=c1.code(), pending=pending, stream=monitor_info,
                  first_selected_ms=first_decision, first_published_ms=t_write1, selections={})
    seen1 = [c0.code()]+[p.code() for p in common.programs]
    proposals1 = common.record["codes"]
    predictions = {}
    # A frozen, history-blind sampling tape is shared by S00 and S01.
    fixed = acquire(second, model.zero, [], "", SEED+2,
                    None if event else pending["reset"]["patch"], training_context=ctx)
    # Reuse only a still-pending first action. Revoke it on a physical turn.
    reset = acquire(second, model.zero, memory, ctx, SEED+2,
                    None if event else pending["reset"]["patch"])
    record["read_live_ms"] = clock()
    live = acquire(second, w1, memory, ctx, SEED+2, None if event else pending["live"]["patch"])
    record["second_selected_ms"] = clock()
    for name, selection in (("fixed", fixed), ("reset", reset), ("live", live)):
        record["selections"][name] = selection.record
    assert torch.equal(live.question.inputs.ids, reset.question.inputs.ids)
    record["same_candidates"] = compare_acquisition(model, live, memory)
    w2, _, write2 = learn(model, live, w1, memory, transport)
    record.update(write2=write2, second_published_ms=clock())
    d = torch.stack([w1.flatten(), (w2-w1).flatten()])
    eig = torch.linalg.eigvalsh((d@d.T).double()).clamp_min(0).sqrt()
    record["ranks"] = dict(first=entropy_rank(w1), second=entropy_rank(w2),
                           steps=entropy_rank(torch.diag(eig)), singular_steps=eig.tolist(),
                           cumulative_norm=float(w2.norm()))
    del d
    def readout(label, sel, weight, pair, pending_name, *, select=False):
        issued = clock()
        patch = model.patch(pair, weight, c1)
        committed = clock()
        code = apply(c1, patch)
        executed = seen1+[p.code() for p in sel.programs]
        proposals = proposals1+sel.record["codes"]
        if pending_name and pending[pending_name]["patch"] is not None:
            proposals += [apply(c1, pending[pending_name]["patch"]).code()]
        predictions[label] = dict(code=code.code(), patch=patch, executed=executed, proposed=proposals,
                                  tokens=pair.inputs.ids.shape[1], read_ms=issued, commit_ms=committed)
        if select:
            fresh = simulate(code, LAST)
            options = [c1]+sel.programs+[code]
            errors = [second.error(reference)]+sel.errors+[second.error(fresh)]
            winner = int(np.argmin(errors))
            predictions["best_"+label] = dict(code=options[winner].code(), executed=executed+[code.code()],
                                               proposed=proposals+[code.code()], errors=errors, choice=winner)

    def with_tape(selection):
        return second.with_context(final_context(selection.record))

    final = with_tape(live)
    # The main uncommitted readout sees W2 before any of the offline counterfactuals.
    readout("S11", live, w2, final, "live", select=True)
    readout("previous", live, w1, final, "live")
    readout("reset", live, model.zero, final, "live")
    readout("S10", reset, model.zero, with_tape(reset), "reset", select=True)
    fixed_input = with_tape(fixed)
    readout("S00", fixed, model.zero, fixed_input, "reset", select=True)
    fixed_w, _, record["fixed_write"] = fixed.training.update(model, w1, memory, transport=transport)
    readout("S01", fixed, fixed_w, fixed_input, "reset", select=True)
    del fixed_w
    # Reading the same context, without an answer hint from either of the new tapes.
    blind = second.with_context(ctx)
    reset_w, _, record["exchange_write"] = reset.training.update(model, w1, memory, transport=transport)
    readout("data_live", live, w2, blind, "live")
    readout("data_reset", reset, reset_w, blind, "reset")
    del reset_w
    sft1, _, record["sft_first"] = common.training.update(model, model.zero, [], sft=True)
    sft2, _, record["sft_second"] = live.training.update(model, sft1, [], sft=True)
    readout("sft", live, sft2, final, "live")
    del sft1, sft2
    # Visual ICL gets 144 tokens for trial evidence, 144 for the target.
    pick = np.linspace(left, LAST-1, 4, dtype=int)
    trial_sheet = model.view(np.concatenate([v[pick] for v in live.rendered]))
    icl_prompt = question(c1, LAST, left, final_context(live.record))
    icl_prompt = icl_prompt.replace("Current simulation", "Trial 1 then trial 2, four frames each")
    icl = model.pair(icl_prompt, trial_sheet, second.target)
    readout("icl", live, model.zero, icl, "live")
    predictions["draft"] = dict(code=c0.code(), executed=[c0.code()], proposed=[])
    record.update(predictions=predictions, seconds=clock()/1000, encodes=model.encodes-start_views,
                  generated_tokens=model.gen_tokens-start_tokens, backward_s=model.backward_times.copy(),
                  peak_mib=round(torch.cuda.max_memory_allocated()/2**20, 2))
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--transport", action="store_true", help="enforce the response constraint")
    parser.add_argument("--limit", type=int, default=len(SMALL), choices=range(1, len(SMALL)+1))
    args = parser.parse_args()
    dest = args.output or (OUT.with_name("response") if args.transport else OUT)
    dest.mkdir(parents=True, exist_ok=True)
    meta = dict(model="Qwen/Qwen3-VL-2B-Instruct", torch=torch.__version__, transformers=transformers.__version__,
                fp32_output=True, device=torch.cuda.get_device_name(), seed=SEED, prefix=EARLY, last=LAST,
                temperature=TAU, anchor=ANCHOR, relative_step=FRACTION, ids=SMALL)
    if args.transport:
        meta["transport"] = True
    config = dest/"run.json"
    if config.exists() and json.loads(config.read_text(encoding="utf8")) != json.loads(json.dumps(meta)):
        raise ValueError("incompatible prior run")
    save(config, meta)
    todo = [s for s in SMALL[:args.limit] if not (dest/f"{s}.json").exists()]
    if not todo:
        return
    model = GroundedCoder()
    for sid in todo:
        print("Starting", sid, flush=True)
        with av.open(str(CACHE/"inputs"/(sid+".mp4"))) as container:
            record = run_episode(model, source_frames(container), args.transport)
        save(dest/(sid+".json"), dict(id=sid, **record))
        print("Sealed", sid, "seconds", record["seconds"], "MiB", record["peak_mib"], flush=True)


if __name__ == "__main__":
    main()
