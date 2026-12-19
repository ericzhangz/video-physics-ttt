"""Matched readout checks. The held execution is evaluated only after prediction."""
import argparse
import csv
from itertools import islice
import json

import av
import numpy as np
import torch
import torch.nn.functional as F

from causal_blocks import simulate
from cohort import EXECUTION_RESULTS as RESULTS, SMALL
from execution import Decoder, Vision, force
from fetch import CACHE, ROOT
from inflight import source_frames
from mechanics import parse, visible_error
from moments import query, statistic, score

METHODS = ("nonlinear", "linear", "lookup", "fixed_hidden", "softplus")


def table(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf8") as f:
        out = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def fit(model, keys, base, executions, initial=None):
    fits, loss = {}, {}
    for name in METHODS:
        start = None if initial is None else initial[name][0]
        state, active, errors = model.adapt(keys, base, executions, name, initial=start)
        fits[name] = (state, active)
        if name == "nonlinear":
            loss = {f"loss{i}":float(x) for i,x in enumerate(errors)}
            loss.update(hidden_step=float((state[0]-model.gate.detach()).norm()))
    if not all(np.isfinite(x) for x in loss.values()):
        raise FloatingPointError(loss)
    return fits, loss


@torch.no_grad()
def forecast(model, fits, base, target, branches):
    q = query(base, target)
    keys = torch.cat(branches)
    rows = [{} for _ in branches]
    for name, (state, active) in fits.items():
        pred = model.predict(keys, base, active, state, name)
        if not torch.isfinite(pred).all():
            raise FloatingPointError(name)
        groups = score(q, pred).split([len(b) for b in branches])
        for row, values in zip(rows, groups, strict=True):
            row[name] = float(values.mean())
            row[name+"_last"] = float(values[-1])
        if name in ("nonlinear", "softplus"):
            for row, y in zip(rows, pred.split([len(b) for b in branches]), strict=True):
                mu, second = y[..., :-1], y[..., -1]
                row[name+"_motion"] = float(second.mean())
                row[name+"_var"] = float((second-mu.square().sum(-1)).mean())
                row[name+"_inconsistency"] = float((second+2*(mu*base).sum(-1)).abs().mean())
    return rows


def truth(base, target, executed):
    row = {}
    for name, (b, v, y) in (
        ("joint", (base, target, executed)),
        ("dino", tuple(F.normalize(x[:, :768], dim=-1) for x in (base, target, executed)))):
        z = statistic(b, y)
        dot = ((v-b)*z[..., :-1]).sum(-1).mean()
        norm2 = z[..., -1].mean()
        gain = score(query(b, v), z)
        error = abs(float(gain - (v*(y-b)).sum(-1).mean()))
        if not np.isfinite(error) or error > 1.e-6:
            raise ArithmeticError(error)
        row.update({name:float(gain), name+"_motion":float(norm2),
                    name+"_xi":float(dot/norm2) if norm2 else None, name+"_gap":error})
    return row


def historical(sid, decoder, vision):
    with av.open(str(CACHE/"inputs"/(sid+".mp4"))) as container:
        source = np.stack(list(islice(source_frames(container), 60)))
    target = vision(source)
    previous = {}
    rows = []
    for version in ("grounding", "response"):
        record = json.loads((ROOT/(version+"-results")/(sid+".json")).read_text(encoding="utf8"))
        q = record["selections"]["live"]
        assert q["from_frame"] == 1 and q["observed"] == len(source)
        text = q["selected"] + [q["candidates"][q["held"]]]
        identity = (q["base"], *text)
        if identity not in previous:
            base = parse(q["base"])
            baseline = simulate(base, 60)
            b = vision(baseline)
            decoder.context(base, source, baseline)
            replay = decoder.decode([force(t) for t in text[:2]]) + decoder.decode([force(text[2])])
            if [t for t, _ in replay] != text:
                raise ValueError("forced trace mismatch")
            keys = [k for t,k in replay]
            if any(not torch.equal(keys[a], keys[b_]) for a in range(3) for b_ in range(a)
                   if text[a] == text[b_]):
                raise ValueError("identical token paths have different keys")
            programs = [decoder.rule.execute(t, None) for t in text]
            sims = [simulate(p, 60) for p in programs[:2]]
            errors = [visible_error(source, f) for f in sims]
            np.testing.assert_allclose(errors, q["errors"], rtol=1.e-5)
            support = torch.stack([vision(f) for f in sims])
            fits, loss = fit(decoder.inner, keys[:2], b, support)
            predictions = forecast(decoder.inner, fits, b, target, keys)
            held = simulate(programs[2], 60)
            errors.append(visible_error(source, held))
            metrics = [truth(b, target, z) for z in (*support, vision(held))]
            previous[identity] = [
                dict(id=sid, slot=j, patch=t, novel=int(j==2 and q["held_unique"]),
                     visible=errors[j], baseline=visible_error(source, baseline),
                     **metrics[j], **predictions[j], **loss)
                for j,t in enumerate(text)]
        rows.extend(dict(version=version, **row) for row in previous[identity])
    return rows


def replay(record, decoder, vision):
    """Audit logged token paths without drawing any new proposals or reading answers."""
    from causal_blocks import EARLY, LAST
    from execution import zero_keep
    c = record["clock"]
    n, sid = c["check_at"], record["id"]
    with av.open(str(CACHE/"inputs"/(sid+".mp4"))) as container:
        frames = list(islice(source_frames(container), LAST))
    pred = record["predictions"]["live"]
    base = parse(record["base"])
    sim = simulate(base, LAST)
    decoder.context(base, np.stack(frames[:EARLY]), sim[:EARLY])
    trials = decoder.decode([force(t) for t in record["support"]])
    chosen, pending = decoder.decode([force(c["launches"][0]["patch"]), force(c["pending"][0])])
    b = vision(sim)
    x = torch.stack([vision(simulate(parse(t), LAST)) for t in pred["executed"][1:]])
    obs = torch.cat([vision(frames[:EARLY])]+[vision([frames[t]], frames[t-1]) for t in range(EARLY,LAST)])
    model = decoder.inner
    keys = [k for t,k in trials]
    warm, _, _ = model.adapt(keys, b[:EARLY], x[:2,:EARLY])
    state, active, losses = model.adapt(keys+[chosen[1]], b, x, initial=warm)
    np.testing.assert_allclose([float(l) for l in losses],
                               [record["final_loss"][0]["loss"+str(i)] for i in range(3)], atol=1e-6)
    with torch.no_grad():
        mask = (x[:2,:n]!=b[:n]).any((0,2))
        y = model.predict(pending[1], b[:n], mask, warm, "nonlinear")
        q = query(b[:n], obs[:n])
        full = float(score(q,y).mean())
        early = float(score(q[:EARLY],y[:,:EARLY]).mean())
        neutral = q.clone()
        neutral[EARLY:, :-1] = 0
        removed = float(score(neutral,y).mean())
    if not np.isfinite([full,early,removed]).all() or abs(full-c["pending_gain"]) > 1e-6:
        raise ValueError("pending score did not replay at "+sid)
    facts = dict(id=sid, at=n, early=early, no_fresh_content=removed, actual_read=full,
                 replay_gap=abs(full-c["pending_gain"]), risk_only=int(c["revoked"]==[True,False]))
    expected = force(pred["patch"])
    replacement = force(record["support"][1])

    def verify(prefix, options, logits, k):
        y = model.predict(k, b, active, state, "nonlinear")
        gain = zero_keep(prefix, options, score(query(b,obs),y))
        updated = logits+model.beta*gain
        a = expected(prefix,options,logits,k)
        if a != int(updated.argmax()):
            raise ValueError("commit path did not replay at "+sid+" "+prefix)
        if not prefix:
            j = replacement(prefix, options, logits, k)
            facts.update(chosen=options[a], alternate=options[j], before=float(logits[a]-logits[j]),
                         correction=float(model.beta*(gain[j]-gain[a])), after=float(updated[a]-updated[j]),
                         alternate_gain=float(gain[j]), chosen_gain=float(gain[a]))
        return a
    decoder.decode([verify])
    return facts


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--case", choices=SMALL)
    cli.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    decoder, vision = Decoder(), Vision()
    rows = []
    if args.replay:
        from cohort import VAL
        for group, ids in (("dev", SMALL),("val", VAL)):
            for sid in ids:
                if args.case and args.case != sid:
                    continue
                r = json.loads((RESULTS/group/f"{sid}.json").read_text(encoding="utf8"))
                result = replay(r, decoder, vision)
                rows.append(dict(group=group, **result))
                print(result if args.case else sid+" replayed", flush=True)
        if not args.case:
            table(RESULTS/"replay.csv", rows)
        raise SystemExit(0)
    for sid in ([args.case] if args.case else SMALL):
        case = historical(sid, decoder, vision)
        print(sid, [(r["patch"], round(r["joint"],5), round(r["nonlinear"],5))
                    for r in case[-3:]], flush=True)
        rows.extend(case)
    if args.case:
        print(rows[-1])
    else:
        table(RESULTS/"history.csv", rows)
