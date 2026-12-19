"""Replay numerical checks using sealed traces only. No models, inputs or judge."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, spearmanr

from cohort import EXECUTION_RESULTS as RESULTS, SMALL, VAL

ROOT = Path(__file__).resolve().parent
READERS = ("nonlinear", "linear", "lookup", "fixed_hidden", "softplus")


def rows(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def write(path, data):
    with path.open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=data[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def rho(x, y):
    if len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return float(spearmanr(x, y).statistic)


def calibration(name, predicted, actual):
    p, y = np.asarray(predicted), np.asarray(actual)
    if not len(y) or not np.isfinite(p+y).all():
        raise ValueError("empty or non-finite prediction")
    return dict(method=name, n=len(y), spearman=rho(p,y), sign=int(sum(p*y>0)),
                positive=int(sum(y>0)), predicted_positive=int(sum(p>0)),
                overshoot=int(sum(y<0)), rejected=int(sum((p<0)&(y<0))),
                mae=np.mean(abs(p-y)), zero_mae=np.mean(abs(y)))


def historical():
    # Identical IDs to the old eight. A tie in the original run excludes 122.
    old = {v:rows(ROOT/f"{v}-results"/"transfer.csv") for v in ("grounding","response")}
    used = [r["id"] for r in old["grounding"] if r["towards_lower_error"]]
    assert used == list(SMALL[:-1])
    report = []
    for path in ("boundary-check", "history"):
        folder = RESULTS if path=="history" else ROOT/"execution-results"
        data = rows(folder/f"{path}.csv")
        for version, records in old.items():
            x = [r for r in data if r["version"] == version]
            assert [r["id"] for r in x[::3]] == [r["id"] for r in records] == list(SMALL)
            v = lambda k: np.array([float(r[k]) for r in x]).reshape(-1,3)[:, :2]
            old_win = np.array([float(r["towards_lower_error"])>0 for r in records[:8]])
            delta = lambda k: v(k)[:,0]-v(k)[:,1]
            for k in ("joint", "dino", *READERS):
                win = (delta(k)*delta("visible") < 0)
                better = int(sum(win[:8] & ~old_win))
                worse = int(sum(~win[:8] & old_win))
                p = binomtest(better, better+worse, alternative="greater").pvalue if better+worse else 1.
                overshoot = v("joint") < 0
                rejected = overshoot & (v(k)<0)
                neutral = v("joint_motion")[:8]==0
                helpful = v("joint")[:8]>0
                report.append(dict(run=path, version=version, method=k, original=sum(old_win),
                    wins8=sum(win[:8]), wins9=sum(win), better=better, worse=worse, p_one_sided=p,
                    silent8=int(neutral.sum()), silent_nonzero8=int((v(k)[:8][neutral]!=0).sum()),
                    positive8=int(helpful.sum()), recognized8=int((v(k)[:8][helpful]>0).sum()),
                    overshoot8=int(overshoot[:8].sum()), rejected8=int(rejected[:8].sum()),
                    overshoot9=int(overshoot.sum()), rejected9=int(rejected.sum())))
    write(RESULTS/"pairs.csv", report)
    return next(r for r in report if (r["run"],r["version"],r["method"])==("history","response","nonlinear"))


def audit(r, scores):
    c = r["clock"]
    reads = c["reads"]
    arrivals = c["arrivals_ms"]
    assert len(arrivals)==48 and np.all(np.diff(arrivals)>=0)
    assert all(12<=j["at"]<=60 and 1<j["width"]<=64 for j in reads)
    assert all(j["at"]==12 or arrivals[j["at"]-13]<=j["ms"] for j in reads)
    assert all(abs(j["interaction"]-(j["live"]-j["early"]))<1e-7 for j in reads)
    assert all(j["at"]>12 or j["interaction"]==j["content"]==0 for j in reads)
    assert all(x["ms"]<c["release_ms"] for x in c["launches"])
    assert all(j["ms"]<=c["launches"][0]["ms"] for j in reads)
    assert (c["revoked"][0] or c["pending"][0]==c["launches"][0]["patch"])
    assert (c["revoked"][1] or c["pending"][1]==c["launches"][1]["patch"])
    assert len(c["launches"]) == 2 and all(t["at"] <= 60 for t in c["launches"])
    assert c["revoked"] != [True, False] or c["spare"] is not None
    assert all(x["joint_gap"]<1e-6 and x["dino_gap"]<1e-6 for x in r["calibration"])
    assert all((x["joint"]<0)==(x["joint_xi"] is not None and x["joint_xi"]<.5)
               for x in r["calibration"])
    predictions = r["predictions"]
    live, delay = predictions["live"], predictions["delay"]
    assert live["executed"][:-1] == delay["executed"][:-1]
    assert all(p["executed"]==live["executed"] for name,p in predictions.items()
               if name not in ("draft","delay"))
    assert scores["live"]["valid"] == scores["delay"]["valid"] == "1"
    def diff(key):
        return float(scores["live"][key])-float(scores["delay"][key])
    first = [j["at"] for j in reads if not j["attempt"]]
    return dict(id=r["id"], endpoint=int("endpoint" in r), active=r["active"],
        frames_during=max(first)-min(first), decisions=len(reads), max_legal=max(j["width"] for j in reads),
        max_interaction=max(abs(j["interaction"]) for j in reads),
        max_content=max(abs(j["content"]) for j in reads),
        raw_flips=sum(j["picks"][0]!=j["picks"][2] for j in reads),
        stale_flips=sum(j["picks"][1]!=j["picks"][2] for j in reads),
        content_flips=sum(j["picks"][3]!=j["picks"][2] for j in reads),
        common_veto=int(all(c["revoked"])), risk_only=int(c["revoked"]==[True,False]),
        pending_change=int(c["pending"][0]!=c["pending"][1]),
        launch_change=int(live["executed"][-1]!=delay["executed"][-1]),
        motion_change=int(not r["same_response"]),
        final_change=int(live["code"]!=delay["code"]),
        reset_change=int(live["code"]!=predictions["reset"]["code"]),
        launch_at=c["launch_at"], launch_ms=c["launches"][0]["ms"], last_ms=arrivals[-1],
        novel_launch=int(r["novel_launch"]), predicted=c["prelaunch"], realized=c["real_gain"],
        new_program=int(r["new_program"]), new_response=int(r["new_response"]),
        delta_tail=diff("tail_error"), delta_hits=diff("hits"),
        hidden_step=r["loss"]["hidden_step"], peak_mib=r["peak_mib"], seconds=r["seconds"])


def report(folder, ids):
    cases = [json.loads((folder/(i+".json")).read_text(encoding="utf8")) for i in ids]
    assert [r["id"] for r in cases]==list(ids)
    scores = rows(folder/"per_case.csv")
    audit_rows = [audit(r, {s["label"]:s for s in scores if s["id"]==r["id"]}) for r in cases]
    write(folder/"timing.csv", audit_rows)
    test = [r["calibration"][-1] for r in cases if r["new_program"] and r["new_response"]]
    held = []
    for r in cases:
        h = r["calibration"][-1]
        held.append(dict(id=r["id"], patch=h["patch"], eligible=int(r["new_program"] and r["new_response"]),
                         xi=h["joint_xi"], gain=h["joint"], predicted=h["nonlinear"],
                         energy=h["joint_motion"], estimated_energy=h["nonlinear_motion"],
                         dot=h["joint"]+.5*h["joint_motion"],
                         estimated_dot=h["nonlinear"]+.5*h["nonlinear_motion"],
                         **{name:h[name] for name in READERS[1:]}))
    write(folder/"held.csv", held)
    cal = [calibration(k, [r[k] for r in test], [r["joint"] for r in test])
           for name in READERS for k in (name, name+"_last")]
    active = [r["clock"] for r in cases if r["novel_launch"]]
    if active:
        cal.append(calibration("before_launch", [c["prelaunch"] for c in active],
                               [c["real_gain"] for c in active]))
    write(folder/"calibration.csv", cal)
    a = rows(folder/"alignment.csv")
    corr = []
    for tag, subset in (("all",a), ("same", [r for r in a if int(r["same_family"])]),
                        ("same_correct", [r for r in a if int(r["same_family"]) and int(r["family"])]),
                        ("different", [r for r in a if not int(r["same_family"])])):
        for feat in ("dino","joint"):
            row = dict(subset=tag, feature=feat, n=len(subset))
            for key in ("recovery","family_recovery","trajectory","rgb"):
                pairs = [(float(r[feat]),float(r[key])) for r in subset if r[key]]
                if key=="trajectory":
                    row["trajectory_n"] = len(pairs)
                row[key] = rho(*zip(*pairs)) if pairs else None
            corr.append(row)
    write(folder/"correlations.csv", corr)
    for k in ("decisions","raw_flips","stale_flips","content_flips","common_veto","risk_only",
              "launch_change","motion_change","final_change","reset_change","delta_hits","delta_tail"):
        print(k, sum(r[k] for r in audit_rows))
    print(cal[0])
    return cal[0]


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("cohort", choices=("dev", "val"))
    group = args.parse_args().cohort
    h = historical()
    v = report(RESULTS/group, SMALL if group=="dev" else VAL)
    if group=="val":
        direction = h["p_one_sided"]<.05 and v["spearman"] is not None and v["spearman"]>0 and 2*v["sign"]>v["n"]
        print("Direction gate:", "pass" if direction else "stop")
