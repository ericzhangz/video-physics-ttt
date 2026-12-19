"""CPU audit of the published training, interaction and offline scoring records."""
import csv
import json
import math
from statistics import mean, median

from cohort import FIT, HELD, INTERNAL_RESULTS as ROOT


def records(group, keys):
    files = sorted((ROOT/group).glob("*.json"))
    if [f.stem for f in files] != list(keys):
        raise ValueError(f"missing or unexpected {group} records")
    return [json.loads(f.read_text(encoding="utf8")) for f in files]


def audit():
    train = records("fit", [f"{i:02d}" for i in range(2*len(FIT))])
    paired, clock = (records(group, HELD) for group in ("held", "clock"))
    assert [x["id"] for x in train] == list(FIT)*2
    assert all(x["step"] == i and x["last_frame"] <= 48 and x["replay_error"] <= 1.e-5
               and math.isfinite(x["grad"]) for i,x in enumerate(train))
    assert not set(FIT).intersection(HELD)
    print("training episodes", len(train), "nonzero actor, code, total",
          [sum(x[k]>0 for x in train) for k in ("actor_grad","code_grad","grad")])
    with (ROOT/"held"/"per_case.csv").open(encoding="utf8") as f:
        table = list(csv.DictReader(f))
    judged = {(x["id"], x["label"]):x for x in table}
    assert len(table) == len(judged) == len(HELD)*len(paired[0]["predictions"])
    result = []
    for sid, case, real in zip(HELD, paired, clock, strict=True):
        assert case["id"] == real["id"] == sid
        assert not case["redirect"]["executed"] and case["redirect"]["frame"] == 16
        assert case["base"] == real["base"]
        p, actions = case["predictions"], case["probes"]
        assert p["reset"]["code"] == p["frozen"]["code"]
        assert p["reset"]["executed"] == p["live"]["executed"] == p["withhold"]["executed"]
        assert all(p[k]["executed"][-1] == a["code"] for k,a in actions.items())
        assert all(16 <= n <= 32 for n in case["timeline"]["probe"]["at"])
        assert all(36 <= n <= 48 for n in case["timeline"]["answer"]["at"])
        assert all(judged[sid,k]["valid"] == "1" for k in p)
        assert len(real["arrivals"]) == 48 and real["arrivals"] == sorted(real["arrivals"])
        command, = [e for e in real["events"] if e.get("command") == "motion"]
        abort, = [e for e in real["events"] if e.get("aborted") == "probe"]
        probe, final = [e for e in real["events"] if "released" in e]
        assert command["frame"] == 16 and probe["epoch"] == final["epoch"] == command["epoch"]
        assert command["ms"] <= abort["ms"] <= probe["ms"] <= real["executed"]["ms"] <= final["ms"]
        assert real["rechecks"][-1]["frame"] == final["frame"] == 60
        assert real["rechecks"][-1]["changed"] is None
        assert all(w["frame"] <= n for stage in ("probe","answer")
                   for n,i in real[stage]["reads"] for w in [real["writes"][i-1]])
        assert set(range(12,61,4)).issubset({w["frame"] for w in real["writes"]})
        actor, code = case["comparison"]["actor"], case["comparison"]["code"]
        row = dict(id=sid, base=case["anchor"], law=case["support"][1]["patch"],
                   probe=actions["live"]["patch"], delayed_probe=actions["delayed"]["patch"],
                   actor_tv=actor["delayed"]["tv"], actor_identity_tv=actor["identity"]["tv"],
                   gain_live=actions["live"]["motion"], gain_delayed=actions["delayed"]["motion"],
                   first=p["live"]["patch"], reset=p["reset"]["patch"], code_tv=code["reset"]["tv"],
                   code_identity_tv=code["identity"]["tv"], new_copy_tv=code["withhold"]["tv"],
                   abort_ms=round(abort["ms"]-command["ms"], 2), write_count=len(real["writes"]),
                   copy_ready=real["executed"]["frame"], checks=len(real["rechecks"]),
                   final_frame_ms=real["arrivals"][-1], release_ms=final["ms"])
        for arm in ("draft", "anchor", "live", "delayed", "reset", "identity"):
            for name in ("hits", "total", "first_hits", "tail_error"):
                row[arm+"_"+name] = judged[sid,arm][name]
        result.append(row)
    for stage in ("actor","code"):
        for arm in paired[0]["comparison"][stage]:
            rows = [r["comparison"][stage][arm] for r in paired]
            print(stage, arm, "changed", sum(x["changed"] for x in rows),
                  "mean TV", round(mean(x["tv"] for x in rows), 7))
    supports = [s for r in paired for at in r["readout"].values() for s in at["seen"]]
    nonzero = [s for s in supports if s["target"] != 0]
    print("support snapshots", len(supports),
          "linear max error", max(abs(s["linear"]-s["target"]) for s in supports),
          "native MAE", mean(abs(s["native"]-s["target"]) for s in supports),
          "same sign", sum(s["target"]*s["native"]>0 for s in nonzero), "/", len(nonzero))
    print("early vs delayed probe gain",
          mean(x["gain_live"] for x in result), mean(x["gain_delayed"] for x in result))
    print("median abort, frame 60, release (ms)", [median(x[k] for x in result) for k in
          ("abort_ms","final_frame_ms","release_ms")])
    print("clock traces with >1 write inside probe/answer", [sum(len({i for n,i in r[k]["reads"]})>1
          for r in clock) for k in ("probe","answer")])
    with (ROOT/"paired.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
    if (ROOT/"decisions.csv").is_file():
        with (ROOT/"shifts.csv").open(encoding="utf8") as file:
            shifts = list(csv.DictReader(file))
        assert len(shifts) == len(supports)
        for r, s in zip(shifts, supports, strict=True):
            assert float(r["target"]) == s["target"] and float(r["native"]) == s["native"]
            parts = sum(float(r[k]) for k in ("gradient_gap", "curvature", "read_gap"))
            assert abs(float(r["tangent"]) + parts - s["native"]) < 1.e-8
        print("mean absolute gradient, curvature and read differences",
              [mean(abs(float(r[k])) for r in shifts)
               for k in ("gradient_gap", "curvature", "read_gap")])
        with (ROOT/"decisions.csv").open(encoding="utf8") as file:
            tokens = list(csv.DictReader(file))
        for stage in ("probe","answer"):
            rows = [r for r in tokens if r["stage"] == stage]
            for r in rows:
                if r["max_fraction"]:
                    assert (float(r["max_fraction"]) >= 1) == bool(int(r["changed"]))
            print(stage, len(rows), "positions, max fraction of margin closed",
                  max(float(r["max_fraction"]) for r in rows if r["max_fraction"]))


if __name__ == "__main__":
    audit()
