"""Paired token-clock evaluation. Seal all answers before running score_grounding."""
from itertools import islice
import json
from time import perf_counter

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from causal_blocks import EARLY, LAST, simulate
from cohort import FIT, HELD
from execution import Decoder, Vision
from fit_internal import OUT
from flight import Feed, timed, relative, Redirect
from interaction import SEED, setup, source
from live_execution import sample
from physical_write import Metric, write

# The interruption goes to every arm. "joint" restarts on the same clock without changing focus.
ARMS = ("live", "delayed", "identity", "joint", "stale")
FOCI = ("motion", "motion", "motion", "joint", "stale")


def checkpoint():
    path = OUT/"metric.safetensors"
    with safe_open(path, framework="pt") as f:
        if f.metadata()["fit"] != ",".join(FIT) or int(f.metadata()["episodes"]) != 2*len(FIT):
            raise ValueError("unexpected training provenance")
    m = Metric().cuda()
    m.load_state_dict(load_file(path))
    return m.requires_grad_(False)


def greedy(prefix, options, logits, keys):
    return int(logits.argmax())


def interrupted(dec, work, feed, basis):
    unfinished = ["", ""]
    def log(row):
        draw = sample(SEED+3)
        def policy(prefix, options, logits, keys):
            idx = draw(prefix, options, logits, keys)
            unfinished[row] = prefix+options[idx]
            return idx
        return policy
    try:
        timed(dec, work, feed, [log(0), log(1)], [basis, None], [None]*2,
              "joint", EARLY, 32, cancel_at=16)
    except Redirect as event:
        return dict(frame=event.args[0], partial=unfinished, executed=False)
    raise AssertionError("stale expression released")


def contrast(ref, other):
    """TV on the same causal prefix, including the first different decision only."""
    tv, gap = [], []
    for a, b in zip(ref.steps, other.steps):
        if a.at != b.at or not torch.equal(a.ids, b.ids):
            raise AssertionError("mismatched clock or legal set")
        tv.append(float((a.raw.softmax(0)-b.raw.softmax(0)).abs().sum()/2))
        gap.append(float((a.raw-b.raw).abs().max()))
        if a.choice != b.choice:
            break
    return dict(decisions=len(tv), tv=sum(tv)/len(tv), max_logit=max(gap),
                changed=ref.text != other.text)


def branches(dec, work, feed, labels, goals, bases, extras, *, commit):
    results = {}
    for j in range(0, len(labels), 2):
        pair = slice(j,j+2)
        policies = [greedy if commit else sample(SEED+3) for _ in labels[pair]]
        paths = timed(dec, work, feed, policies, bases[pair], extras[pair],
                      goals[pair], 36 if commit else 16, 48 if commit else 32)
        results.update(zip(labels[pair], paths, strict=True))
    return results


def audit_read(path, basis, trials):
    """Check the linearized constraints at every read, not the nonlinear policy likelihood."""
    g = torch.stack([t.tangent for t in trials]).flatten(1)
    stamps = [s.at for s in path.steps]
    b = torch.stack([s.evidence for s in path.steps])
    residual = write(basis, b).flatten(1) @ g.T - b
    return dict(at=stamps, evidence=b.tolist(), error=float(residual.abs().max()),
                distinct_writes=len(torch.unique(b, dim=0)))


@torch.no_grad()
def readback(dec, work, path, basis, trials):
    """At a single snapshot, compare projected and native sequence odds vs keep.

    Post-lock only. Never feed these scores to the generation policy.
    """
    b = path.steps[0].evidence
    w = write(basis, b)
    def shift(p):
        return p.logp(dec, constant=w) - p.logp(dec)
    keep = shift(work.keep)
    seen = [dict(patch=c.text, target=float(target), linear=float((w*c.tangent).sum()),
                 native=float(shift(c.path)-keep)) for c,target in zip(trials, b, strict=True)]
    return dict(at=path.steps[0].at, norm=float(w.norm()), seen=seen,
                next_patch=path.text, next_native=float(shift(path)-keep))


def evaluate(sid, dec, vision, trained, split="held"):
    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    identity = Metric().cuda().requires_grad_(False)
    with source(sid, split) as stream:
        frames = list(islice(stream, EARLY))
        work, v = setup(dec, vision, frames, LAST)
        feed = Feed(stream, vision, frames, v)
        trained0 = work.basis(trained)
        event = interrupted(dec, work, feed, trained0)
        pre = [trained0, None, work.basis(identity), trained0, trained0]
        actions = branches(dec, work, feed, ARMS, FOCI, pre, [None]*len(ARMS), commit=False)
        cache, copies = {}, {}
        for k, trace in actions.items():
            if trace.text not in cache:
                cache[trace.text] = work.run(dec, vision, trace)
            copies[k] = cache[trace.text]
        # "reset" keeps the live context, "frozen" keeps the delayed arm's actual history.
        # "withhold" learns from later frames but not from the extra execution.
        names = (*ARMS, "reset", "frozen", "withhold")
        controls = (*FOCI, "motion", "motion", "motion")
        extras = [*copies.values(), copies["live"], copies["delayed"], None]
        after = [work.basis(identity if k=="identity" else trained, copies[k]) for k in ARMS]
        answers = branches(dec, work, feed, names, controls, after+[None, None, trained0],
                           extras, commit=True)
        if answers["reset"].text != answers["frozen"].text:
            raise AssertionError("a disabled write acquired a history shortcut")
        programs = {k:dec.rule.execute(path.text, work.origin) for k,path in answers.items()}
        # Every program is fixed before the comparison window is read.
        future = feed.through(LAST)[48:]
    timeline = {"probe": audit_read(actions["live"], trained0, work.support),
                "answer": audit_read(answers["live"], after[0], [*work.support, copies["live"]])}
    readout = {"probe": readback(dec, work, actions["live"], trained0, work.support),
               "answer": readback(dec, work, answers["live"], after[0],
                                  [*work.support, copies["live"]])}
    comparison = {name:{k:contrast(paths["live"], p) for k,p in paths.items() if k!="live"}
                  for name,paths in (("actor", actions), ("code", answers))}
    initial = [work.draft_code, work.base.code()] + [t.code for t in work.support]
    scores = {}
    def quality(code, z=None):
        if code.code() not in scores:
            if z is None:
                z = vision(simulate(code, LAST))
            scores[code.code()] = {name:float(relative(future, work.z[48:], z[48:], name))
                                   for name in ("joint","motion")}
        return scores[code.code()]

    probes = {}
    for k,c in copies.items():
        probes[k] = dict(patch=c.text, code=c.code, **quality(dec.rule.execute(c.text,work.origin), c.z),
                         new_motion=all(not torch.equal(c.z[:48], old[:48])
                                        for old in [work.z, *(s.z for s in work.support)]))
    def record(text, code, used):
        return dict(patch=text, code=code, executed=used, proposed=[])
    out = dict(draft=record(work.initial, work.draft_code, [work.draft_code]),
               anchor=record(work.anchor, work.base.code(), initial))
    for k, extra in zip(names, extras, strict=True):
        # Withholding the update does not erase the fact that the copy ran.
        used = initial + [(extra or copies["live"]).code]
        out[k] = record(answers[k].text, programs[k].code(), used)
        out[k].update(quality(programs[k]))
    return dict(id=sid, **work.info(), redirect=event, timeline=timeline, comparison=comparison,
                readout=readout,
                probes=probes, predictions=out, seconds=round(perf_counter()-start, 3),
                peak_mib=round(torch.cuda.max_memory_allocated()/2**20, 1))


if __name__ == "__main__":
    folder = OUT/"held"
    folder.mkdir(exist_ok=True, parents=True)
    dec, vision, trained = Decoder(), Vision(), checkpoint()
    for sid in HELD:
        record = evaluate(sid, dec, vision, trained)
        with (folder/f"{sid}.json").open("x", encoding="utf8") as f:
            f.write(json.dumps(record, allow_nan=False, indent=2)+"\n")
        print(sid, record["anchor"], record["probes"]["live"]["patch"],
              record["predictions"]["live"]["patch"], record["seconds"], flush=True)
