"""Offline only. Score sealed first predictions, never select a patch or update a model."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from cohort import SMALL
from fetch import CACHE, MODELS
from mechanics import LEGAL, TERMS, parse, read_video, video, visible_error

FAMILIES = {"simple_pendulum": "pendulum", "projectile_bounce": "ball", "single_spring": "spring"}
NOVEL = ("novel_execution", "novel_proposal", "novel_mechanism")
FRESH = ("new_hits", "first_hits", "unproposed_hits", "first_unproposed_hits")
FIELDS = ("unseen_values", "unproposed_values", "recombination", "family_hits")


def canonical(program):
    """Normalize syntax and omit physically inactive options, including zero-frequency drive."""
    fields = program.values.copy()
    active = set()
    for term in LEGAL[program.kind]:
        names = TERMS[term]
        if all(fields.get(key, 0.) != 0. for key in names):
            active.add(term)
        else:
            for key in names:
                fields.pop(key, None)
    return fields, active


def novelty(program, matched, prediction, gt, ep, correct_kind):
    """Count new *values* and first successful GT fields within the correct family."""
    fields, terms = canonical(program)
    # Replacement constructors supply defaults. Only their explicit arguments
    # can be credited as newly written fields.
    written = fields.keys()
    patch = prediction.get("patch") or ""
    if patch.startswith(("ball(", "pendulum(", "spring(")):
        from edits import kwargs
        written = kwargs(patch)[1].keys() & fields.keys()
    seen, prior_terms, prior_hits = [], set(), set()
    correct = [m for m in matched if correct_kind and m["within_20pct"] and m["pred_name"] in written]
    counts = dict(hit_fields=" ".join(sorted(m["gt_name"] for m in matched if m["within_20pct"])))
    for history, flag, new, first in (("executed", NOVEL[0], *FRESH[:2]),
                                      ("proposed", NOVEL[1], *FRESH[2:])):
        # The second test includes executed programs, even when the base was never proposed.
        for text in prediction[history]:
            past = parse(text)
            if past.kind != program.kind:
                continue
            previous, mechanisms = canonical(past)
            if previous in seen:
                continue
            seen.append(previous)
            prior_terms.update(mechanisms)
            report = {k: v for k, v in past.report().items() if k in previous}
            older = ep.evaluate_pair(gt, report)
            prior_hits.update(m["gt_name"] for m in older["matched"] if m["within_20pct"])
        counts[flag] = int(fields not in seen)
        unseen = sorted(k for k in written if all(p.get(k) != fields[k] for p in seen))
        prefix = "unseen" if history == "executed" else "unproposed"
        counts[prefix+"_values"] = len(unseen)
        counts[prefix+"_fields"] = " ".join(unseen)
        fresh = [m for m in correct if all(p.get(m["pred_name"]) != m["pred_value"] for p in seen)]
        counts[new] = len(fresh)
        counts[first] = sum(m["gt_name"] not in prior_hits for m in fresh)
        counts[first+"_fields"] = " ".join(sorted(m["gt_name"] for m in fresh if m["gt_name"] not in prior_hits))
    counts["recombination"] = int(counts["novel_execution"] and not counts["unseen_values"])
    counts["family_hits"] = sum(m["within_20pct"] for m in matched) if correct_kind else 0
    # A new nonzero constructor within a known family, not a claim of new physics.
    counts["novel_mechanism"] = int(bool(correct_kind and seen and terms - prior_terms))
    return counts


def aggregate(rows):
    def ratio(a, b):
        return a/b if b else None

    def mean(key, subset):
        return ratio(sum(r[key] for r in subset), len(subset))

    valid = [r for r in rows if r["valid"]]
    out = dict(label=rows[0]["label"], n=len(rows), valid=len(valid))
    for key in ("correct_kind", "hits", "total", "matched", *FRESH, *FIELDS):
        out[key] = sum(r[key] for r in rows)
    out["end_to_end"] = ratio(out["hits"], out["total"])
    out["global_accuracy"] = ratio(out["hits"], out["matched"]) or 0.
    for key in FRESH:
        out[key+"_rate"] = ratio(out[key], out["total"])
        out[key+"_matched_rate"] = ratio(out[key], out["matched"])
    for key in ("dino", "xclip"):
        out[key+"_valid"] = mean(key, valid)
        out[key+"_zero"] = sum(r[key] for r in valid)/len(rows)
    out["tail_error_valid"] = mean("tail_error", valid)
    for tag in NOVEL:
        part = [r for r in valid if r[tag]]
        hits, total = (sum(r[k] for r in part) for k in ("hits", "total"))
        out[tag] = len(part)
        out[tag+"_hits"] = hits
        out[tag+"_total"] = total
        out[tag+"_all_rate"] = ratio(hits, out["total"])
        out[tag+"_end_to_end"] = ratio(hits, total)
        out[tag+"_dino"] = mean("dino", part)
        out[tag+"_xclip"] = mean("xclip", part)
    return out


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, rows):
    with path.open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score(folder, ids=SMALL, *, bf16_dino=False):
    cases = {sid: read(folder / f"{sid}.json") for sid in ids}
    labels = list(cases[ids[0]]["predictions"])
    for sid, case in cases.items():
        if not labels or case["id"] != sid or set(case["predictions"]) != set(labels):
            raise ValueError(f"unpaired predictions for {sid}")
        for item in case["predictions"].values():
            if not all(isinstance(item[k], list) for k in ("executed", "proposed")):
                raise ValueError(f"missing execution history for {sid}")
            if item["code"] is not None and not item["executed"]:
                raise ValueError(f"missing base program for {sid}")

    sys.path[:0] = [str(CACHE/"eval"), str(CACHE/"deps")]
    import eval_parameters as ep
    import score_video_similarity as vs
    import torch

    catalog = read(CACHE/"judge"/"index.json")
    index = {r["id"]: r["rel"] for r in catalog}
    if len(index) != len(catalog) or len({index[i] for i in ids}) != len(ids):
        raise ValueError("duplicate benchmark input")
    torch.set_num_threads(3)
    device = torch.device("cuda")
    dino = vs.DinoEncoder(device, str(MODELS/"dinov2-base"))
    xclip = vs.XClipEncoder(device, str(MODELS/"xclip-base-patch16"))
    if bf16_dino:
        dino.model.bfloat16().requires_grad_(False)

    @torch.no_grad()
    def features(path):
        a, b = (vs.read_video_uniform(path, n) for n in (vs.DINO_FRAMES, vs.XCLIP_FRAMES))
        if a is None or b is None:
            raise ValueError(f"video decode failed: {path}")
        if bf16_dino:
            from PIL import Image
            from torch.nn.functional import normalize
            pixels = dino.proc(images=[Image.fromarray(f) for f in a], return_tensors="pt").pixel_values
            pooled = dino.model(pixels.to(device, torch.bfloat16)).pooler_output.float()
            vec = normalize(normalize(pooled, dim=-1).mean(0), dim=0).cpu().numpy()
        else:
            vec = dino.encode(a)
        return vec, xclip.encode(b)

    rows, rendered = [], {}
    with TemporaryDirectory() as tmp:
        for sid, case in cases.items():
            source = index[sid]
            gt = ep.gt_filtered_params(read(CACHE/"judge"/source/"cot.json"))
            if not gt:
                raise ValueError(f"missing reference fields for {sid}")
            target = CACHE/"inputs"/f"{sid}.mp4"
            reference, tail = features(target), read_video(target)[-20:].copy()
            scores = {}
            for label in labels:
                record = case["predictions"][label]
                row = dict(id=sid, label=label, source=source, kind="", valid=0, reason="",
                           correct_kind=0, hits=0, total=len(gt), matched=0,
                           dino=None, xclip=None, tail_error=None, **dict.fromkeys(NOVEL+FRESH+FIELDS, 0),
                           hit_fields="", unseen_fields="", unproposed_fields="",
                           first_hits_fields="", first_unproposed_hits_fields="")
                rows.append(row)
                if record["code"] is None:
                    row["reason"] = "no_code"
                    continue
                try:
                    program = parse(record["code"])
                except (SyntaxError, ValueError, TypeError, OverflowError):
                    row["reason"] = "invalid_code"
                    continue
                key = program.code()
                if key not in rendered:
                    path = Path(tmp)/f"{len(rendered)}.mp4"
                    try:
                        video(program, path)
                    except ValueError as exc:
                        if str(exc) != "integration did not converge":
                            raise
                        row["reason"] = "integration_failure"
                        continue
                    rendered[key] = path, features(path)
                if key not in scores:
                    path, embeddings = rendered[key]
                    a, b = (vs.cos(x, y) for x, y in zip(reference, embeddings, strict=True))
                    error = visible_error(tail, read_video(path)[-20:])
                    if not all(map(math.isfinite, (a, b, error))):
                        raise FloatingPointError(f"invalid video score for {sid}/{label}")
                    scores[key] = dict(dino=a, xclip=b, tail_error=error)
                ok = program.kind == FAMILIES[source.split("/")[1]]
                rec = ep.evaluate_pair(gt, program.report())
                row.update(kind=program.kind, valid=1, correct_kind=int(ok), hits=rec["n_within_tolerance"],
                           matched=rec["n_matched"], **scores[key])
                row.update(novelty(program, rec["matched"], record, gt, ep, ok))
            print(sid, len(scores), "distinct valid programs", flush=True)

    write(folder/"per_case.csv", rows)
    write(folder/"summary.csv", [aggregate([r for r in rows if r["label"] == k]) for k in labels])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    score(parser.parse_args().folder)
