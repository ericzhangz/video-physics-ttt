"""Offline only: score sealed programs and compare two representations on identical branches."""
import argparse
import sys

import numpy as np

from causal_blocks import LAST, position, simulate
from cohort import EXECUTION_RESULTS as RESULTS, SMALL, VAL
from fetch import CACHE
from mechanics import parse, points as projected, read_video, visible_error
from score_grounding import FAMILIES, read, score, write


def alignment(folder, ids):
    sys.path[:0] = [str(CACHE/"eval"), str(CACHE/"deps")]
    import eval_parameters as ep
    rows = []
    catalog = {r["id"]: r["rel"] for r in read(CACHE/"judge"/"index.json")}
    for sid in ids:
        record = read(folder/f"{sid}.json")
        ref = catalog[sid]
        family = FAMILIES[ref.split("/")[1]]
        gt = ep.gt_filtered_params(read(CACHE/"judge"/ref/"cot.json"))
        source = read_video(CACHE/"inputs"/f"{sid}.mp4")[:LAST]
        points = np.array([position(f) for f in source])
        valid = np.isfinite(points).all(-1)
        def metrics(code):
            program = parse(code)
            params = ep.evaluate_pair(gt, program.report())
            xy = np.array(list(projected(program, LAST, online=True)))
            # If the body never enters the image there is no observed red
            # trajectory. Keep the case for all other scores.
            dist = float(np.sqrt(((points[valid]-xy[valid])**2).sum(1).mean())) if valid.any() else None
            return dict(family=int(program.kind == family),
                        recovery=params["n_within_tolerance"]/len(gt),
                        trajectory=dist, rgb=visible_error(source, simulate(program, LAST)))
        base = metrics(record["base"])
        for j, item in enumerate(record["calibration"]):
            m = metrics(item["code"])
            rows.append(dict(id=sid, slot=j, observed=int(valid.sum()),
                             family=m["family"], same_family=int(parse(record["base"]).kind==parse(item["code"]).kind),
                             recovery=m["recovery"]-base["recovery"],
                             family_recovery=m["family"]*m["recovery"]-base["family"]*base["recovery"],
                             trajectory=base["trajectory"]-m["trajectory"] if valid.any() else None,
                             rgb=base["rgb"]-m["rgb"],
                             dino=item["dino"], joint=item["joint"],
                             fresh=int(j==2 and record["new_program"] and record["new_response"])))
    write(folder/"alignment.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", choices=("dev", "val"))
    args = parser.parse_args()
    ids = SMALL if args.cohort == "dev" else VAL
    folder = RESULTS/args.cohort
    if set(f.stem for f in folder.glob("*.json")) != set(ids):
        raise ValueError("score only after the complete cohort has been sealed")
    alignment(folder, ids)
    score(folder, ids, bf16_dino=True)
