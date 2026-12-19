"""Paired in-flight reads. The source iterator stops at 60, with no judge access."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import json
from threading import Event
from time import perf_counter

import av
import numpy as np
import torch

from causal_blocks import EARLY, LAST, draft, position, simulate, turning
from cohort import EXECUTION_RESULTS as RESULTS, SMALL, VAL
from execution import Decoder, Vision, initial_position, zero_keep
from fetch import CACHE
from inflight import source_frames
from measure_execution import fit, forecast, truth
from mechanics import FPS
from moments import score, query, statistic

SEED = 20261219


def sample(seed, switch=False):
    """One common random tape per draw, independent of example ID."""
    rng = torch.Generator(device="cuda").manual_seed(seed)

    def choose(prefix, options, logits, keys):
        scores = logits - torch.empty_like(logits).exponential_(generator=rng).log()
        if switch and not prefix:
            # Stratify one exploratory copy, never constrain a commit.
            legal = [any(s.startswith(token) for s in ("ball(", "pendulum(", "spring("))
                     for token in options]
            if not any(legal):
                raise ValueError(options)
            scores[~torch.tensor(legal, device=scores.device)] = -torch.inf
        return int(scores.argmax())
    return choose


def prepare(dec, vision, stream):
    frames = list(islice(stream, EARLY))
    origin, clipped = initial_position(frames[0])
    initial, base = draft(dec, frames[:8], origin)
    sim = simulate(base, LAST)
    dec.context(base, np.stack(frames), sim[:EARLY])
    trials = dec.decode([sample(SEED), sample(SEED+1, switch=True)])
    copies = [dec.rule.execute(t, origin) for t, k in trials]
    if copies[1].kind == base.kind:
        raise AssertionError("missing replacement")
    sims = [simulate(p, LAST) for p in copies]
    b = vision(sim)
    support = torch.stack([vision(x) for x in sims])
    state, losses = fit(dec.inner, [k for t,k in trials], b[:EARLY], support[:, :EARLY])
    log = dict(initial=initial, base=base.code(), support=[t for t,k in trials],
               decisions=[len(k) for t,k in trials], loss=losses)
    if clipped:
        log["endpoint"] = origin.tolist()
    return frames, origin, trials, b, support, state, log


def stream_frames(stream, frames, observed, vision, kind, ready, log, start):
    """Publish one aligned observation at a time. No access to frame 61."""
    timer = Event()
    points = [position(x) for x in frames]
    try:
        for n in range(EARLY+1, LAST+1):
            timer.wait(max(0., start+(n-EARLY)/FPS-perf_counter()))
            frame = next(stream)
            z = vision([frame], previous=frames[-1])
            torch.cuda.current_stream().synchronize()
            points.append(position(frame))
            change = turning(points, kind)
            frames.append(frame)
            log["arrivals_ms"].append(round(1000*(perf_counter()-start), 2))
            observed.append(z)
            if change and log["event"] is None:
                log["event"] = [n, change]
            if change or n == 32:
                ready.set()
    finally:
        ready.set()


@torch.no_grad()
def effects(model, k, base, observed, active, state, method="nonlinear"):
    n = len(observed)
    y = model.predict(k, base[:n], active[:n], state, method)
    return score(query(base[:n], observed), y)


def paired_probe(dec, stream, frames, origin, vision, b, support, state):
    """Compare read times, sharing wall clock, token random tape and abort permission."""
    model = dec.inner
    # The support copies may simulate ahead. Only the visible mask prefix is consumed.
    active = (support != b).any((0, 2))
    seen = list(vision(frames).split(1))
    ready = Event()
    log = dict(arrivals_ms=[], event=None, reads=[], revoked=[], pending=[], launches=[])
    start = perf_counter()
    now = lambda: round((perf_counter()-start)*1000, 2)
    at = EARLY

    def tick():
        nonlocal at
        at = len(seen)

    def propose(attempt):
        generators = [torch.Generator(device="cuda").manual_seed(SEED+2+attempt) for _ in range(2)]

        def policy(i):
            def decide(prefix, options, logits, k):
                tape = torch.empty_like(logits).exponential_(generator=generators[i]).log()
                raw = logits-tape
                if i == 1:  # W0 is exactly neutral. No access to the write.
                    return int(raw.argmax())
                obs = torch.cat(seen[:at])
                y = zero_keep(prefix, options, model.predict(k, b[:at], active[:at], state, "nonlinear"))
                q = query(b[:at], obs)
                old = model.beta*score(q[:EARLY], y[:, :EARLY], probe=True)
                new = model.beta*score(q, y, probe=True)
                # Same clock, mask and normalization, removing only the fresh source residual.
                without = q.clone()
                without[EARLY:, :-1] = 0
                neutral = model.beta*score(without, y, probe=True)
                # Evaluate all four margins at one and the same pending token prefix.
                a, c = logits.topk(2).indices.tolist()
                raw_gap = float(logits[a]-logits[c])
                early = float(old[a]-old[c])
                live = float(new[a]-new[c])
                choices = [options[int(r.argmax())] for r in (raw, raw+old, raw+new, raw+neutral)]
                log["reads"].append(dict(at=at, ms=now(), attempt=attempt, h=prefix,
                    pair=[options[a], options[c]], raw=raw_gap, early=early, live=live,
                    interaction=live-early, content=live-float(neutral[a]-neutral[c]),
                    picks=choices, width=len(options)))
                return int((raw+new).argmax())
            return decide
        return dec.decode([policy(0), policy(1)], tick=tick)

    with ThreadPoolExecutor(1) as pool:
        worker = pool.submit(stream_frames, stream, frames, seen, vision, dec.rule.base.kind,
                             ready, log, start)
        pair = propose(0)
        log["pending"] = [t for t,k in pair]
        ready.wait()
        if worker.done():
            worker.result()
        n = len(seen)
        event = log["event"] is not None and log["event"][0] <= n
        with torch.no_grad():
            risk = float(effects(model, pair[0][1], b, torch.cat(seen[:n]), active, state).mean())
        # Both arms revoke on a new turn. Only the fresh arm has a nonzero risk forecast.
        identity = dec.rule.execute(pair[0][0], origin) == dec.rule.base
        revoke = [event or (not identity and risk < 0.), event]
        log.update(revoked=revoke, check_at=n, check_ms=now(), pending_gain=risk, identity=identity)
        if any(revoke):
            replacements = propose(1)
            if not revoke[1]:
                # Even the unused batch mate counts for strict never-proposed novelty.
                log["spare"] = replacements[1][0]
            pair = [r if cancel else p for p,r,cancel in zip(pair, replacements, revoke)]
        # Both programs are fixed before either is run. No access to a later query.
        log["launch_at"] = len(seen)
        log["prelaunch"] = float(effects(model, pair[0][1], b, torch.cat(seen[:log["launch_at"]]),
                                          active, state).mean())
        launched = []
        for t,k in pair:
            program = dec.rule.execute(t, origin)
            log["launches"].append(dict(patch=t, at=len(seen), ms=now()))
            launched.append(simulate(program, LAST))
        log["release_ms"] = now()
        worker.result()
    if len(seen) != LAST or len(frames) != LAST:
        raise AssertionError("incomplete source")
    return pair, launched, torch.cat(seen), log


def commit(dec, b, observed, fits, method):
    """Greedy first answer. No best-of search or selection among copies."""
    def policy(prefix, options, logits, k):
        if method == "reset":
            return int(logits.argmax())
        state, active = fits[method]
        gain = effects(dec.inner, k, b, observed, active, state, method)
        return int((logits+dec.inner.beta*zero_keep(prefix, options, gain)).argmax())
    return policy


def finish(dec, vision, frames, origin, trials, b, support, warm, log, pair, launched, obs, timing):
    z = [vision(x) for x in launched]
    first = [k for _,k in trials]
    fits, losses = [], []
    for (_,k), received in zip(pair, z, strict=True):
        f, loss = fit(dec.inner, first+[k], b, torch.cat((support, received[None])), warm)
        fits.append(f)
        losses.append(loss)
    log.update(clock=timing, final_loss=losses)
    arms = [("live", "nonlinear"), ("delay", "nonlinear"),
            ("reset", "reset"), ("linear", "linear"), ("lookup", "lookup"),
            ("fixed_hidden", "fixed_hidden"), ("softplus", "softplus")]
    base = log["base"]
    code = lambda t: dec.rule.execute(t, origin).code()
    used = [base]+[code(t) for t,k in trials]
    out = {"draft":dict(patch=log["initial"], code=base, executed=[base], proposed=[])}
    for index in range(0, len(arms), 2):
        block = arms[index:index+2]
        decoded = dec.decode([commit(dec, b, obs, fits[int(label=="delay")], method)
                              for label,method in block])
        for (label, method), (t,k) in zip(block, decoded, strict=True):
            idx = int(label == "delay")
            out[label] = dict(patch=t, code=code(t), executed=used+[code(pair[idx][0])],
                              proposed=[code(timing["pending"][idx])])
            if idx == 1 and "spare" in timing:
                out[label]["proposed"].append(code(timing["spare"]))
    log["predictions"] = out
    n = timing["launch_at"]
    timing["real_gain"] = float(score(query(b[:n], obs[:n]),
                                      statistic(b[:n], z[0][:n])))
    log["same_response"] = torch.equal(z[0], z[1])
    log["novel_launch"] = all(not torch.equal(z[0], prev) for prev in (b, *support))
    log["active"] = int((support != b).any((0,2)).sum())
    if pair[0][0] == pair[1][0] and out["live"]["code"] != out["delay"]["code"]:
        raise AssertionError("identical execution histories produced different answers")
    # Only now draw a diagnostic query. No reward-based selection, no write-back.
    # Prefer the first syntactically unexecuted program, count repeats if neither is new.
    past = set(used+[code(t) for t,k in pair])
    proposals = dec.decode([sample(SEED+4), sample(SEED+5)])
    held = next(((t,k) for t,k in proposals if code(t) not in past), proposals[0])
    log["held_draws"] = [t for t,k in proposals]
    cold, _ = fit(dec.inner, first, b, support)
    predictions = forecast(dec.inner, cold, b, obs, first+[held[1]])
    third = vision(simulate(dec.rule.execute(held[0], origin), LAST))
    log["new_program"] = code(held[0]) not in past
    log["new_response"] = all(not torch.equal(third, prev) for prev in (b, *support, *z))
    log["calibration"] = [dict(patch=t, code=code(t), **row, **truth(b, obs, exe))
                          for (t,k),row,exe in zip(trials+[held], predictions, (*support,third), strict=True)]
    return log


def run(sid, dec, vision):
    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with av.open(str(CACHE/"inputs"/(sid+".mp4"))) as container:
        stream = source_frames(container)
        setup = prepare(dec, vision, stream)
        frames, origin, trials, b, support, warm, log = setup
        live = paired_probe(dec, stream, frames, origin, vision, b, support, warm["nonlinear"][0])
    finish(dec, vision, *setup, *live)
    return dict(id=sid, seconds=round(perf_counter()-start, 3),
                peak_mib=round(torch.cuda.max_memory_allocated()/2**20, 2), **log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", choices=("dev", "val"))
    parser.add_argument("--case")
    args = parser.parse_args()
    ids = SMALL if args.cohort == "dev" else VAL
    if args.case and args.case not in ids:
        parser.error("case outside selected cohort")
    folder = RESULTS/args.cohort
    folder.mkdir(parents=True, exist_ok=True)
    dec, vision = Decoder(), Vision()
    for sid in ([args.case] if args.case else ids):
        path = folder/f"{sid}.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf8"))["id"] != sid:
                raise ValueError(path)
            continue
        r = run(sid, dec, vision)
        path.write_text(json.dumps(r, ensure_ascii=False, allow_nan=False, indent=1)+"\n", encoding="utf8")
        print(sid, r["seconds"], "s", [a["patch"] for a in r["clock"]["launches"]],
              [r["predictions"][label]["patch"] for label in ("live","delay","reset")],
              "held", r["calibration"][-1]["patch"], r["new_response"], flush=True)
