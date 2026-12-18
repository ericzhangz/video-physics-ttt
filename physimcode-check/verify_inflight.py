"""Independent float64 replay of saved writes and decision logits. Judging is opt-in."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from cohort import SMALL

HERE = Path(__file__).resolve().parent
ARMS = ("immediate", "delayed", "swapped", "frozen")


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-5)


def replay(r, meta):
    assert tuple(r["arms"]) == ARMS
    assert (meta["prefix"], meta["window"], meta["eta"], meta["tau"]) == (8, 4, 4., 1.)
    commits, read = r["commits_ns"], r["read_ns"]
    choices = r["choices"]
    lo, hi = [choices[k]["digits"][0] for k in ("low", "high")]
    decision = choices["tenths"]
    k = decision["token"] - 1
    assert all(a < b for a, b in zip(commits, commits[1:]))
    assert 0 < commits[0] == r["start_source_ns"] < r["launch_ns"] < read
    assert commits[choices["high"]["token"]-1] < r["launch_ns"]
    assert commits[k-1] < read < commits[k] < commits[-1] < r["end_ns"] < r["release_ns"]
    assert len({t.rsplit(".", 1)[0] for t in r["programs"]}) == 1
    assert r["programs"][1] == r["programs"][3]
    for i, text in enumerate(r["programs"]):
        assert text.endswith(f'.{decision["digits"][i]}{choices["hundredths"]["digits"][i]})')
    arrivals = r["arrivals_ns"]
    assert arrivals[:8] == [0]*8 and all(x < y for x, y in zip(arrivals[7:], arrivals[8:]))
    for i, stamp in enumerate(arrivals[8:], 1):
        assert stamp >= commits[0]+i*1e9/meta["fps"]
    b = np.array(r["rows"])
    de = b[hi]-b[lo]
    base, actual = np.array(r["native"]), np.array(r["actual"])
    np.testing.assert_array_equal(actual[1], base)
    np.testing.assert_array_equal(actual[3], base)
    assert actual.argmax(axis=1).tolist() == decision["digits"]
    assert int(np.argmax(base)) == decision["digits"][1]
    w = np.zeros((10, 21*8))
    key = np.zeros(w.shape[1])
    emitted = []
    prev = r["launch_ns"]
    for j, ev in enumerate(r["events"]):
        n = ev["through"]
        assert n == 4*(j+1)
        assert max(prev, arrivals[n-1]) < ev["obs_ns"] < ev["write_ns"] < r["end_ns"]
        prev = ev["write_ns"]
        src, low, high = np.array(ev["xy"]).transpose(1, 0, 2)
        def embed(x):
            v = np.zeros((21, 8))
            v[j:j+2] = x.flatten()/np.sqrt(2.)
            return v.flatten()/max(np.linalg.norm(v), 1.)
        z = embed(high-low)
        key += embed(src-(high+low)/2)
        gamma = de @ w @ z
        alpha = meta["eta"]/meta["tau"]/(1+np.exp(gamma/meta["tau"]))
        update = alpha*np.outer(de, z)
        w += update
        check([gamma, alpha, np.linalg.norm(z), np.linalg.norm(update), np.linalg.norm(w)],
              [ev[name] for name in ("gamma","alpha","dz_norm","update_norm","weight_norm")])
        if ev["write_ns"] < read:
            emitted.append((n, update, key.copy(), ev))
    assert len(emitted) == r["revision"]
    # A missed deadline is a zero effect, never an excluded sample.
    signal = emitted[-1][2] if emitted else np.zeros_like(key)
    query = r["gate"] * signal/max(np.linalg.norm(signal), 1e-12)
    shifts = [b @ u @ query for _, u, _, _ in emitted]
    shift = sum(shifts, np.zeros(10))
    check(actual, base + np.stack([shift, np.zeros(10), -shift, np.zeros(10)]))
    check(r["late_matched"], shift)
    check(r["late_final"], b @ w @ query)
    prefix = sum(shifts[:2], np.zeros(10))
    new = shift - prefix
    early = emitted[:2]
    early_motion = early[-1][2] if early else np.zeros_like(key)
    early_query = r["gate"] * early_motion/max(np.linalg.norm(early_motion), 1e-12)
    early_bias = sum((b @ u @ early_query for _, u, _, _ in early), np.zeros(10))
    nonzero = [ev for _,_,_,ev in emitted if ev["update_norm"] > 0]
    live, delayed, swapped, _ = decision["digits"]
    assert (r["programs"][0] != r["programs"][1]) == (live != delayed)
    return dict(id=r["id"], token=k+1, frames=len(emitted)*4, nonzero=len(nonzero),
                first_signal=nonzero[0]["through"] if nonzero else None,
                last_write_ms=round(nonzero[-1]["write_ns"]/1e6, 4) if nonzero else None,
                read_ms=round(read/1e6, 4), commit_ms=round(commits[k]/1e6, 4),
                end_ms=round(r["end_ns"]/1e6, 4), immediate=live, delayed=delayed, swapped=swapped,
                changed=int(live != delayed), strict=int(base[live] < base[delayed]),
                native_gap=float(np.sort(base)[-1]-np.sort(base)[-2]),
                margin_delta=float(shift[hi]-shift[lo]), new_margin=float(new[hi]-new[lo]),
                prefix_w_digit=int(np.argmax(base+prefix)), prefix_both_digit=int(np.argmax(base+early_bias)),
                max_abs_shift=float(abs(shift).max()),
                max_replay_error=float(abs(base+shift-actual[0]).max()))


def judge(r, rel):
    import eval_parameters as ep
    from fast_weight import centroid
    from mechanics import frames_of, parse, read_video, render, visible_error
    root = HERE / "cache"
    gt = ep.gt_filtered_params(load(root/"judge"/rel/"cot.json"))
    target = read_video(root/"inputs"/(r["id"]+".mp4"))
    if r["events"]:
        n = r["events"][-1]["through"]
        tracks = [target[:n]] + [frames_of(parse(p), n, online=True) for p in r["probes"]]
        xy = np.array([[centroid(f) for f in clip] for clip in tracks]).transpose(1, 0, 2)
        check(np.concatenate([ev["xy"] for ev in r["events"]]), xy-xy[0])
    result = dict(source=rel, n_gt=len(gt))
    family = {"simple_pendulum":"pendulum", "projectile_bounce":"ball", "single_spring":"spring"}
    for name, text in zip(ARMS, r["programs"], strict=True):
        program = parse(text.split("scene = ")[1])
        result["kind"] = program.kind
        result["correct_kind"] = int(program.kind == family[rel.split("/")[1]])
        info = ep.evaluate_pair(gt, program.report())
        result["matched"] = info["n_matched"]
        variable = "e" if program.kind == "ball" else "b"
        for probe, field in zip(r["probes"], ("low", "high"), strict=True):
            assert parse(probe).values == program.values | {variable:r["choices"][field]["digits"][0]/10}
        result[name+"_value"] = program.values[variable]
        result[name+"_hits"] = info["n_within_tolerance"]
        result[name+"_video"] = visible_error(target, render(program))
        result[name+"_slot_abs_error"] = (abs(program.values[variable]-gt[variable]["value"])
                                           if result["correct_kind"] else None)
    assert result["delayed_video"] == result["frozen_video"]
    return result


def verify(folder, ids, index):
    meta = load(folder/"run.json")
    rows = []
    for sid in ids:
        r = load(folder/(sid+".json"))
        assert r["id"] == sid
        row = replay(r, meta)
        if index:
            row.update(judge(r, index[sid]))
        rows.append(row)
    if index:
        with (folder/"paired.csv").open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(folder.name, len(rows), "paired decisions")
    print("nonzero logits", sum(r["max_abs_shift"] > 0 for r in rows),
          "flips", sum(r["changed"] for r in rows), "strict", sum(r["strict"] for r in rows),
          "max replay error", max(r["max_replay_error"] for r in rows))
    if index:
        print("correct kind", sum(r["correct_kind"] for r in rows),
              "matched/total", sum(r["matched"] for r in rows), sum(r["n_gt"] for r in rows))
        for arm in ARMS:
            print(arm, "hits", sum(r[arm+"_hits"] for r in rows),
                  "mean video error", np.mean([r[arm+"_video"] for r in rows]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=HERE/"inflight-results")
    parser.add_argument("--score", action="store_true", help="evaluate programs from t=0 using local assets")
    args = parser.parse_args()
    index = None
    if args.score:
        sys.path.insert(0, str(HERE/"cache"/"eval"))
        index = {r["id"]: r["rel"] for r in load(HERE/"cache"/"judge"/"index.json")}
    verify(args.folder, SMALL, index)
    if (args.folder/"ball-control").exists():
        verify(args.folder/"ball-control", [i for i in SMALL if i.endswith("1")], index)
