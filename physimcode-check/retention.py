"""Offline counterfactual on sealed executions. Never use third-candidate or judge scores."""
import json
from pathlib import Path

from cohort import EXECUTION_RESULTS, SMALL, VAL

OUT = Path(__file__).resolve().parent / "physics-debug"


def retained(record):
    # The first two entries are actual support executions. The third is held out.
    trials = record["calibration"][:2]
    codes = [record["base"], *(t["code"] for t in trials)]
    if len(trials) != 2 or [t["patch"] for t in trials] != record["support"]:
        raise ValueError("support mismatch")
    if record["predictions"]["live"]["executed"][:3] != codes:
        raise ValueError("unwitnessed branch")
    gains = [0., *(t["joint"] for t in trials)]
    idx = max(range(3), key=gains.__getitem__)  # keep the incumbent on ties
    saved = dict(patch=([record["initial"]] + record["support"])[idx],
                 code=codes[idx], executed=codes, proposed=codes[1:])
    return dict(id=record["id"], index=idx, gains=gains, predictions={"retain": saved})


if __name__ == "__main__":
    for split, ids in (("dev", SMALL), ("val", VAL)):
        folder = OUT / split
        folder.mkdir(exist_ok=True, parents=True)
        for sid in ids:
            record = json.loads((EXECUTION_RESULTS / split / f"{sid}.json").read_text())
            result = retained(record)
            (folder / f"{sid}.json").write_text(json.dumps(result, indent=2) + "\n")
