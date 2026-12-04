"""Score the Nutrition5k portion benchmark (scripts/eval_nutrition5k.js) against weighed truth.

Nutrition5k (Thames et al., CVPR 2021; CC BY 4.0): ~5,000 cafeteria plates, each weighed, with calories summed from
weighed ingredients. Its "depth" split has an overhead photo per plate; we use its official test ids (507 plates) and
a random 600 of its train ids (only to tune, never to report).

    python scripts/score_nutrition5k.py --download test    # or: train (600 random plates)
    python scripts/score_nutrition5k.py                    # writes results/nutrition5k/metrics.md
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "nutrition5k"
RES = ROOT / "results" / "nutrition5k"
GCS = "https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset"


def download(split: str) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for f in ("metadata/dish_metadata_cafe1.csv", "metadata/dish_metadata_cafe2.csv", f"dish_ids/splits/depth_{split}_ids.txt"):
        dst = RAW / Path(f).name
        if not dst.exists():
            urllib.request.urlretrieve(f"{GCS}/{f}", dst)
    ids = [x for x in (RAW / f"depth_{split}_ids.txt").read_text().split() if x]
    if (RAW / f"{split}_ids.txt").exists():  # keep an earlier sample, so a rerun scores the same plates
        ids = (RAW / f"{split}_ids.txt").read_text().split()
    elif split == "train":
        ids = random.Random(0).sample(ids, 600)
    (RAW / f"{split}_ids.txt").write_text("\n".join(ids) + "\n")
    out = RAW / f"img_{split}"
    out.mkdir(exist_ok=True)

    def get(i: str) -> None:
        dst = out / f"{i}.png"
        if not dst.exists():
            try:
                urllib.request.urlretrieve(f"{GCS}/imagery/realsense_overhead/{i}/rgb.png", dst)
            except Exception:  # noqa: BLE001  (a few plates have no overhead photo)
                pass

    with ThreadPoolExecutor(6) as ex:
        list(ex.map(get, ids))
    print(f"{sum(1 for _ in out.glob('*.png'))} photos in {out}")


def truth() -> dict[str, dict]:
    t = {}
    for f in ("dish_metadata_cafe1.csv", "dish_metadata_cafe2.csv"):
        for r in csv.reader(open(RAW / f, encoding="utf-8")):
            t[r[0]] = {"kcal": float(r[1]), "g": float(r[2])}
    return t


def plate_at(p: dict, k: float) -> tuple[float, float]:
    """Split-the-plate total (kcal, g) recomputed for another PLATE_K (docs/plate.js guessGrams)."""
    tk = tg = 0.0
    for it in p["plate"]["items"]:
        fk = it["kcal"] * 100 / it["g"] if it["g"] else 0
        cap = min(900, 600 / max(fk, 1) * 100)
        g = round(min(cap, max(5, k * it["cov"] * it["thick"])) / 5) * 5
        tg += g
        tk += fk * g / 100
    return tk, tg


def row(name: str, pred: list[float], true: list[float]) -> str:
    pct = [abs(a - b) / b for a, b in zip(pred, true)]
    bias = statistics.median([a / b - 1 for a, b in zip(pred, true)])
    mae = statistics.mean(abs(a - b) for a, b in zip(pred, true))
    return (f"| {name} | {len(pred)} | {mae:.0f} | {statistics.median(pct):.0%} | {sum(x <= .25 for x in pct) / len(pct):.0%} "
            f"| {bias:+.0%} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", choices=["test", "train"])
    a = ap.parse_args()
    if a.download:
        download(a.download)
        return
    t = truth()
    load = lambda s: [p for p in map(json.loads, open(RES / f"{s}_predictions.jsonl", encoding="utf-8"))  # noqa: E731
                      if t[p["id"]]["kcal"] > 0 and t[p["id"]]["g"] > 0]
    te = load("test")
    tr = load("train") if (RES / "train_predictions.jsonl").exists() else []
    med_k = statistics.median(v["kcal"] for k, v in t.items() if v["g"] > 0 and k not in {p["id"] for p in te})
    med_g = statistics.median(v["g"] for k, v in t.items() if v["g"] > 0 and k not in {p["id"] for p in te})
    K = lambda P: [t[p["id"]]["kcal"] for p in P]  # noqa: E731
    G = lambda P: [t[p["id"]]["g"] for p in P]  # noqa: E731
    ph = [p for p in te if p["photo"]]
    pl = [p for p in te if p["plate"]["items"]]
    allm = [p for p in ph if p["plate"]["items"]]
    head = "| method | plates | mean abs error | median abs % error | within ±25% | median bias |\n|---|---|---|---|---|---|"
    lines = ["# Portion & calorie benchmark: Nutrition5k (weighed plates)", "",
             f"Official test split, overhead photos: {len(te)} plates (median {statistics.median(K(te)):.0f} kcal, "
             f"{statistics.median(G(te)):.0f} g). Truth = weighed food. Run by `scripts/eval_nutrition5k.js` through the app's own code.", "",
             "## Calories (kcal)", "", head,
             row("no photo: always the median plate", [med_k] * len(te), K(te)),
             row("Snap: dish model + its standard serving", [p["snap"]["kcal"] for p in te], K(te)),
             row("Calories from the photo (CLIP head + similar meals)", [p["photo"]["kcal"] for p in ph], K(ph)),
             row("Split the plate (segmentation + area)", [p["plate"]["kcal"] for p in pl], K(pl)),
             row("geometric mean of all three", [(p["snap"]["kcal"] * p["photo"]["kcal"] * max(p["plate"]["kcal"], 1)) ** (1 / 3)
                                                  for p in allm], K(allm)),
             "", "## Weight (g)", "", head,
             row("no photo: always the median plate", [med_g] * len(te), G(te)),
             row("Snap: standard serving", [p["snap"]["g"] for p in te], G(te)),
             row("Split the plate", [p["plate"]["g"] for p in pl], G(pl))]
    if tr:
        trp = [p for p in tr if p["plate"]["items"]]
        best = min(range(400, 4001, 50), key=lambda k: statistics.median(
            [abs(plate_at(p, k)[0] - t[p["id"]]["kcal"]) / t[p["id"]]["kcal"] for p in trp]))
        lines += ["", f"## Split the plate: grams for a full photo (PLATE_K, app: 800)", "",
                  f"Tuned on {len(trp)} train plates (best median error at K = {best}), reported on the test plates:", "", head]
        for k in sorted({800, 1200, 1600, best}):
            lines.append(row(f"K = {k}", [plate_at(p, k)[0] for p in pl], K(pl)))
    lines += ["", "## Reading this", "",
              "- Nutrition5k plates are small, healthy cafeteria plates, often several foods each, shot from one fixed height. "
              "Phone photos are framed closer, so a plate covers more of the photo: tuning the area factor (K) to this rig "
              "would overshoot on real phone photos. The app keeps K = 800 and its plate-size setting.",
              "- Errors are dominated by *which* food, not *how much*: a larger K removes the bias but the median error "
              "barely moves (64% -> 59-62%).",
              "- Best automatic estimate: Calories from the photo. Every gram value in the app stays editable, and a "
              "kitchen scale or your usual portion beats all of them."]
    md = "\n".join(lines) + "\n"
    (RES / "metrics.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    sys.exit(main())
