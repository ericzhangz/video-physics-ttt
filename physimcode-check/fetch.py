"""Materialize public model weights, benchmark input and independent scoring assets."""
import argparse
import concurrent.futures as cf
import json
import os
from pathlib import Path
import time

import requests

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / 'cache'
MODELS = Path(os.environ.get("PSC_MODELS", CACHE / "models"))
DS = "SourajaKundu123/PhySimCode"
FAMILIES = ("simple_pendulum", "projectile_bounce", "single_spring")
MODELNAMES = {"qwen": "Qwen/Qwen3-VL-2B-Instruct", "dino": "facebook/dinov2-base",
              "xclip": "microsoft/xclip-base-patch16"}


def download(url, file, expected=None):
    file.parent.mkdir(exist_ok=True, parents=True)
    if file.exists():
        if expected is not None and file.stat().st_size != expected:
            raise RuntimeError(f"Unexpected existing file size {file}")
        return
    partial = file.with_suffix(file.suffix + ".part")
    for attempt in range(7):
        try:
            start = partial.stat().st_size if partial.exists() else 0
            if expected and start == expected:
                partial.replace(file)
                return
            if not expected or expected < 20000000:
                start = 0
            headers = {"Range": f"bytes={start}-"} if start else {}
            with requests.get(url, stream=True, timeout=(15, 80), headers=headers) as r:
                r.raise_for_status()
                if r.status_code == 206:
                    if not r.headers["Content-Range"].startswith(f"bytes {start}-"):
                        raise ValueError("wrong offset")
                else:
                    start = 0
                if "text/html" in r.headers.get("Content-Type", ""):
                    raise ValueError("unexpected HTML")
                with partial.open("ab" if start else "wb") as f:
                    for chunk in r.iter_content(1024 * 1024):
                        f.write(chunk)
            if expected is not None and partial.stat().st_size != expected:
                raise ValueError(f"got {partial.stat().st_size} of {expected} bytes")
            if not partial.stat().st_size:
                raise ValueError("empty")
            partial.replace(file)
            if file.stat().st_size > 20000000:
                print("ready", file.name, file.stat().st_size, flush=True)
            return
        except (requests.RequestException, ValueError) as ex:
            print(file.name, type(ex).__name__, getattr(getattr(ex, "response", None), "status_code", None),
                  partial.stat().st_size if partial.exists() else 0, flush=True)
            if attempt == 6:
                raise RuntimeError(f"Could not retrieve {file}") from None
            time.sleep(min(10, 2**attempt))


def files_for(repo, dataset=False):
    kind = "datasets" if dataset else "models"
    r = requests.get(f"https://huggingface.co/api/{kind}/{repo}?blobs=true", timeout=45)
    r.raise_for_status()
    return {f["rfilename"]: f.get("size") for f in r.json()["siblings"]}


def model(repo):
    dst = MODELS / repo.split("/")[-1]
    files = files_for(repo)
    weight = "model.safetensors" if "model.safetensors" in files else "pytorch_model.bin"
    wanted = [n for n in files if "/" not in n and n.endswith((".json", ".txt"))] + [weight]
    print(repo, str(dst), [(k, files[k]) for k in wanted], flush=True)
    for key in wanted:
        download(f"https://huggingface.co/{repo}/resolve/main/{key}", dst / key, files[key])


def dataset(small=False):
    from cohort import SMALL
    files = files_for(DS, True)
    records, jobs = [], []
    for fam in FAMILIES:
        paths = [p for p in files if p.startswith(f"scipy/{fam}/") and p.endswith("/video.mp4")]
        assert len(paths) == 15, (fam, paths)
        for i, path in enumerate(sorted(paths, key=lambda p: int(p.split("/")[2]))):
            stem = path.rsplit("/", 1)[0]
            sample = f"{i:02d}{FAMILIES.index(fam)}"
            records.append({"id": sample, "rel": stem})
            if small and sample not in SMALL:
                continue
            jobs.append((path, CACHE / "inputs" / f"{sample}.mp4"))
            jobs.append((stem + "/cot.json", CACHE / "judge" / stem / "cot.json"))
    (CACHE / "judge").mkdir(parents=True, exist_ok=True)
    (CACHE / "judge/index.json").write_text(json.dumps(records, indent=2), encoding="utf8")
    def get(pair):
        fn, path = pair
        download(f"https://huggingface.co/datasets/{DS}/resolve/main/{fn}", path, files[fn])
    with cf.ThreadPoolExecutor(6) as pool:
        for i, _ in enumerate(pool.map(get, jobs)):
            if i % 10 == 9:
                print(i+1, "of", len(jobs), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("assets", nargs="+", choices=["data", "eval", *MODELNAMES])
    parser.add_argument("--small", action="store_true", help="fetch only the fixed nine videos and labels")
    args = parser.parse_args()
    for asset in args.assets:
        if asset == "data":
            dataset(args.small)
        elif asset == "eval":
            for script in ["eval_parameters.py", "score_video_similarity.py", "recover_cot.py"]:
                download("https://raw.githubusercontent.com/SourajaKundu/PhySimCode/main/eval/" + script,
                         CACHE / "eval" / script)
        else:
            model(MODELNAMES[asset])
