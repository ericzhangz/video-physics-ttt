"""Replay selected programs and paired statistics without a VLM or a judge."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np

from cohort import SMALL
from edits import apply
from mechanics import parse, frames_of, read_video, visible_error
from fetch import CACHE
from score_grounding import aggregate, canonical, write

ROOT = Path(__file__).resolve().parent
SECOND = {"fixed":("S00","S01"), "reset":("S10","data_reset"),
          "live":("S11","reset","previous","sft","icl","data_live")}
CONTRASTS = [("S11","S10"), ("S11","S01"), ("S11","reset"), ("S11","previous"),
             ("S11","sft"), ("S11","icl"), ("data_live","data_reset"), ("best_S11","best_S10")]


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def check_pair(q, base):
    assert q["base"] == base
    codes = [apply(parse(base), c).code() for c in q["candidates"]]
    assert len(codes) == 3 and codes == q["codes"]
    i, j = q["chosen"]
    assert q["held"] == 3-i-j and i < j and q["selected"] == [q["candidates"][i], q["candidates"][j]]
    p = np.exp(np.array(q["scores"])-max(q["scores"]))
    p /= p.sum()
    values = q["pair_priorities"]
    assert {(x["i"],x["j"]) for x in values} == {(0,1),(0,2),(1,2)}
    for x in values:
        assert math.isclose(x["priority"], p[x["i"]]*p[x["j"]]*x["norm2"], abs_tol=1e-9)
    win = max(values, key=lambda x:x["priority"])
    assert (i,j) == (win["i"],win["j"])
    return [codes[i], codes[j]]


def choice(q):
    """Swap probabilities or geometry on the same three generated candidates."""
    def pick(s, geometry):
        # Pair priorities differ from exp(s_i+s_j)*norm2 by a common positive factor.
        win = max(geometry, key=lambda x: math.exp(s[x["i"]]+s[x["j"]])*x["norm2"])
        return [win["i"], win["j"]]
    a, b = q["selections"]["live"], q["same_candidates"]
    assert pick(b["reset_scores"], b["reset_priorities"]) == b["reset_chosen"]
    return dict(probability_only=int(pick(a["scores"], b["reset_priorities"]) != b["reset_chosen"]),
                geometry_only=int(pick(b["reset_scores"], a["pair_priorities"]) != b["reset_chosen"]))


def check_step(step, fraction):
    if step["skip"]:
        assert step["delta_norm"] == 0.
        return
    for key, d in (("before","gamma"), ("after","gamma_after")):
        a,b,c,e = step[key]
        assert math.isclose((a-b)-(c-e), step[d], abs_tol=1e-7)
    if step["delta_norm"]:
        assert math.isclose(max(step["train_relative"]), fraction, abs_tol=1e-5)
    for key in ("ask_alignment","held_alignment"):
        if step.get(key) is not None:
            assert abs(step[key]) <= 1.00001
    if "alpha" in step:
        alpha = step["alpha"]
        assert -1 <= alpha <= 1
        for key in ("constrained", "shadow"):
            if key not in step:
                continue
            x = step[key]
            assert math.isclose(x["error"], abs(x["source"]-alpha*x["response"]), abs_tol=1e-8)
            expected = abs(x["predicted_source"]-alpha*x["predicted_response"])
            assert math.isclose(x["linear_error"], expected, abs_tol=1e-5)
        assert math.isclose(step["constrained"]["response"], step["gamma_after"]-step["gamma"], abs_tol=1e-7)


def different_unordered(a, b):
    return not any(all(np.array_equal(u,v) for u,v in zip(a, order, strict=True)) for order in (b, b[::-1]))


def verify(r, fraction, source=None):
    common, selections, pred = r["common"], r["selections"], r["predictions"]
    assert set(selections) == set(SECOND)
    assert common["observed"] == 12 and common["from_frame"] == 1
    assert common["context"] == common["training_context"] == ""
    assert len({s["training_context"] for s in selections.values()}) == 1
    assert selections["fixed"]["context"] == ""
    assert selections["live"]["context"] == selections["reset"]["context"]
    assert selections["live"]["n_source_tokens"] == selections["reset"]["n_source_tokens"]
    first = check_pair(common, r["draft"])
    earlier = [r["draft"]]+first
    assert r["base"] == earlier[int(np.argmin(r["costs"]))]
    assert r["first_selected_ms"] < r["first_published_ms"] <= r["pending"]["live"]["begin_ms"]
    stream = r["stream"]
    assert len(stream["arrivals_ms"]) == 48
    assert all(x < y for x, y in zip(stream["arrivals_ms"], stream["arrivals_ms"][1:]))
    assert (stream["arrivals_ms"][-1] < r["read_live_ms"] < r["second_selected_ms"]
            < r["second_published_ms"] <= pred["S11"]["read_ms"] < pred["S11"]["commit_ms"])
    event = stream["event"]
    for proposal in r["pending"].values():
        assert proposal["cancelled"] == bool(event)
        if event:
            assert stream["arrivals_ms"][event["frame"]-13] <= event["abort_ms"] < r["read_live_ms"]
            if proposal["status"] == "during_decode":
                assert proposal["first_token_ms"] <= event["abort_ms"] <= proposal["returned_ms"]
            elif proposal["status"] == "revoked_ready":
                assert proposal["ready_ms"] <= event["abort_ms"]
            else:
                assert event["abort_ms"] < proposal["first_token_ms"]
        else:
            assert proposal["patch"] and proposal["status"] == "retained"
    for key in ("write1","write2","fixed_write","exchange_write","sft_first","sft_second"):
        check_step(r[key], fraction)
    for label in ("previous", "reset", "sft", "icl"):
        for name in ("executed", "proposed"):
            assert pred[label][name] == pred["S11"][name]
    assert len({pred[x]["tokens"] for x in ("S11","reset","previous","sft")}) == 1
    assert pred["data_live"]["tokens"] == pred["data_reset"]["tokens"]
    assert pred["S00"]["executed"] == pred["S01"]["executed"]
    assert pred["S00"]["proposed"] == pred["S01"]["proposed"]
    selected = {}
    rendered = {}
    def run(text, n):
        if (text, n) not in rendered:
            rendered[text, n] = np.stack(list(frames_of(parse(text), n, online=True)))
        return rendered[text, n]
    if source is not None:
        np.testing.assert_allclose([visible_error(source[:12], run(c,12)) for c in earlier], r["costs"], atol=1e-5)
    for name, labels in SECOND.items():
        obj = selections[name]
        assert obj["observed"] == 60 and 1 <= obj["from_frame"] <= 53
        selected[name] = check_pair(obj, r["base"])
        if source is not None:
            np.testing.assert_allclose([visible_error(source, run(c,60)) for c in selected[name]], obj["errors"], atol=1e-5)
        for label in labels:
            candidate = pred[label]
            assert candidate["executed"] == earlier+selected[name]
            assert apply(parse(r["base"]), candidate["patch"]).code() == candidate["code"]
            if "best_"+label in pred:
                post = pred["best_"+label]
                options = [r["base"]]+selected[name]+[candidate["code"]]
                assert post["code"] == options[np.argmin(post["errors"])]
                if source is not None:
                    np.testing.assert_allclose([visible_error(source, run(c,60)) for c in options], post["errors"], atol=1e-5)
    def changed(a,b):
        return int(canonical(parse(pred[a]["code"])) != canonical(parse(pred[b]["code"])))
    left = selections["live"]["from_frame"]-1
    def trajectories(name):
        return [run(text,60)[left:] for text in selected[name]]
    same_pool = r["same_candidates"]
    visible_change = different_unordered(trajectories("live"), trajectories("reset"))
    held = selections["live"]["codes"][selections["live"]["held"]]
    new_held = all(canonical(parse(held)) != canonical(parse(z)) for z in pred["S11"]["executed"])
    def responses(name):
        return sum(not np.array_equal(t, run(r["base"],60)[left:]) for t in trajectories(name))
    def new_fields(label):
        values = canonical(parse(pred[label]["code"]))[0]
        past = [canonical(parse(c))[0] for c in pred[label]["executed"]]
        return sum(all(p.get(k) != v for p in past) for k,v in values.items())
    probs = np.stack([same_pool["reset_scores"], selections["live"]["scores"]])
    probs = np.exp(probs-probs.max(1, keepdims=True))
    a,b = probs/probs.sum(1, keepdims=True)
    assert math.isclose(0.5*np.abs(a-b).sum(), same_pool["candidate_tv"], abs_tol=1e-10)
    return dict(id=r["id"], active_pair_changed=int(sorted(selected["live"]) != sorted(selected["reset"])),
                live_not_base=sum(c != r["base"] for c in selected["live"]),
                live_responses=responses("live"), reset_responses=responses("reset"),
                new_values=new_fields("S11"), closed_change=changed("S11","S10"), fixed_change=changed("S01","S00"),
                **choice(r),
                motion_changed=int(visible_change), same_pool_tv=same_pool["candidate_tv"],
                same_pool_pair_changed=int(same_pool["reset_chosen"] != selections["live"]["chosen"]),
                cumulative_change=changed("S11","reset"), final_step_change=changed("S11","previous"),
                data_change=changed("data_live","data_reset"), event=event["event"] if event else "none",
                aligned=int(event["aligned"]) if event else None, status=r["pending"]["live"]["status"],
                write1=r["write1"]["delta_norm"], write2=r["write2"]["delta_norm"],
                rank1=r["ranks"]["first"], rank2=r["ranks"]["second"], rank_steps=r["ranks"]["steps"],
                held_new=int(new_held), pred=r["write2"]["held_predicted"], actual=r["write2"]["held_actual"],
                relative_source=r["write2"]["source_relative"], time_s=r["seconds"], peak_mib=r["peak_mib"])


def check_scores(folder):
    with (folder/"per_case.csv").open(encoding="utf8") as file:
        raw = list(csv.DictReader(file))
    with (folder/"summary.csv").open(encoding="utf8") as file:
        summary = list(csv.DictReader(file))
    by_id = {sid:load(folder/(sid+".json"))["predictions"] for sid in SMALL}
    expected = {(sid,label) for sid, answers in by_id.items() for label in answers}
    assert len(expected) == len(raw) and expected == {(x["id"],x["label"]) for x in raw}
    assert Counter(x["label"] for x in summary) == Counter(list(by_id[SMALL[0]]))
    cache = {}
    for row in raw:
        key = (row["id"], by_id[row["id"]][row["label"]]["code"])
        result = tuple(row[k] for k in ("hits","matched","total","dino","xclip","tail_error"))
        assert cache.setdefault(key, result) == result
        assert 0 <= int(row["first_unproposed_hits"]) <= int(row["first_hits"]) <= int(row["hits"])
        assert int(row["family_hits"]) == int(row["correct_kind"])*int(row["hits"])
        for field, value in row.items():
            if field not in ("id","source","label","kind","reason") and not field.endswith("fields"):
                row[field] = float(value) if value else None
    for rec in summary:
        observed = aggregate([x for x in raw if x["label"] == rec["label"]])
        for k,v in observed.items():
            if k != "label":
                assert (rec[k] == "" if v is None else math.isclose(float(rec[k]), v))


def check_diagnosis(folder, cases):
    with (folder/"transfer.csv").open(encoding="utf8") as file:
        tests = list(csv.DictReader(file))
    assert tuple(r["id"] for r in tests) == SMALL
    for r, case in zip(tests, cases, strict=True):
        assert int(r["proposals_replayed"]) == case["active_pair_changed"]
        assert all(math.isfinite(float(r[k] or 0)) for k in ("mode_drift1","mode_drift2","source_drift"))
        assert (r["held_status"] != "repeat") == bool(case["held_new"])
        for field in ("held_before","held_paired","held_swapped"):
            if r["held_status"] == "eligible":
                assert math.isfinite(float(r[field]))
            else:
                assert not r[field]
        q = load(folder/(r["id"]+".json"))["selections"]["live"]
        assert int(r["p_changes_pair"]) == ([int(r["identity_i"]), int(r["identity_j"])] != q["chosen"])
    with (folder/"margins.csv").open(encoding="utf8") as file:
        tokens = list(csv.DictReader(file))
    assert {(row["id"],row["label"]) for row in tokens} == {(i,k) for i in SMALL for k in ("S11","reset")}
    assert all(0 <= float(r["margin"]) < math.inf and r["first"] != r["second"] for r in tokens)
    if (folder/"batching.json").exists():
        changed = load(folder/"batching.json")
        assert set(changed) == {r["id"] for r in cases if r["cumulative_change"] or r["final_step_change"]}
        for sid,audit in changed.items():
            example = load(folder/(sid+".json"))
            for key in ("S11","reset","previous"):
                assert audit["final"][key]["cached"] == example["predictions"][key]["patch"]
            for key in ("live","reset"):
                assert audit["acquisition"][key]["cached"] == example["selections"][key]["candidates"]


def contrasts(folder):
    with (folder/"per_case.csv").open(encoding="utf8") as file:
        rows = {(r["id"],r["label"]):r for r in csv.DictReader(file)}
    def values(label, key):
        return np.array([float(rows[i,label][key] or "nan") for i in SMALL])
    total = values("S11","total").sum()
    output = []
    for a,b in CONTRASTS:
        line = dict(a=a, b=b)
        for field in ("hits", "first_hits", "first_unproposed_hits", "dino", "xclip", "tail_error"):
            diff = values(a,field)-values(b,field)
            line[field] = float(np.nansum(diff)/total) if field.endswith("hits") else float(np.nanmean(diff))
            if field == "hits":
                line.update(win=int((diff>0).sum()), tie=int((diff==0).sum()), loss=int((diff<0).sum()))
        output.append(line)
    for key in ("hits","first_hits","first_unproposed_hits","dino","xclip","tail_error"):
        diff = values("S11",key)-values("S10",key)-values("S01",key)+values("S00",key)
        effect = np.nansum(diff)/total if key.endswith("hits") else np.nanmean(diff)
        print("Interaction", key, effect)
    write(folder/"contrasts.csv", output)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so verification is enabled.")
    p = argparse.ArgumentParser()
    p.add_argument("folder", nargs="?", type=Path, default=ROOT/"grounding-results")
    p.add_argument("--source", action="store_true", help="also check local source prefix errors")
    p.add_argument("--tables", action="store_true", help="write mechanism and paired effect tables")
    args = p.parse_args()
    config = load(args.folder/"run.json")
    assert tuple(config["ids"]) == SMALL and config["last"] == 60
    measurements, responses = [], []
    for sid in SMALL:
        data = load(args.folder/(sid+".json"))
        assert data["id"] == sid
        source = read_video(CACHE/"inputs"/(sid+".mp4"))[:60] if args.source else None
        measurements.append(verify(data, config["relative_step"], source))
        for m in (1, 2):
            w = data["write"+str(m)]
            if not w["skip"] and config.get("transport"):
                for key in ("constrained", "shadow"):
                    responses.append(dict(id=sid, step=m, reading=key, alpha=w["alpha"], **w[key]))
    if (args.folder/"per_case.csv").exists():
        check_scores(args.folder)
    if (args.folder/"transfer.csv").exists():
        check_diagnosis(args.folder, measurements)
    print(len(measurements), "verified")
    for field in ("status","motion_changed","cumulative_change","data_change"):
        print(field, dict(Counter(row[field] for row in measurements)))
    if args.tables:
        write(args.folder/"mechanism.csv", measurements)
        contrasts(args.folder)
        if responses:
            write(args.folder/"response.csv", responses)
