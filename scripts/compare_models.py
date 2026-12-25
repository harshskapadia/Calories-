"""Compare two models on the photos both were tested on, with the same dish merges applied to both.

    python scripts/compare_models.py results/multi_world_v8_convnext_tiny results/multi_world_v10_convnext_small

Prints overall accuracy, accuracy per photo source, the dishes that changed most, and whether the gain is larger than
chance (95% range from resampling the photos).
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load(folder: Path) -> dict[str, tuple[str, str, list[str]]]:
    """photo -> (true dish, predicted dish, top five), after merging duplicates and leaving out dropped classes."""
    m = yaml.safe_load((ROOT / "data" / "class_merges.yaml").read_text(encoding="utf-8"))
    merge, drop = m.get("merge") or {}, set(m.get("drop") or [])
    out = {}
    with open(folder / "predictions.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            true = merge.get(r["true"], r["true"])
            if true in drop:
                continue
            top = []
            for part in r["top5"].split("|"):
                k = part.rsplit(":", 1)[0]
                k = merge.get(k, k)
                if k not in drop and k not in top:
                    top.append(k)
            out[re.sub(r"^([^/]+?)_\d+/", r"\1/", r["path"])] = (true, top[0] if top else "", top)
    return out


def macro_f1(rows: list[tuple[str, str]]) -> float:
    tp, fp, fn = Counter(), Counter(), Counter()
    for t, p in rows:
        if t == p:
            tp[t] += 1
        else:
            fn[t] += 1
            fp[p] += 1
    cls = {t for t, _ in rows}
    return sum(2 * tp[c] / (2 * tp[c] + fp[c] + fn[c]) for c in cls) / len(cls)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old", type=Path)
    ap.add_argument("new", type=Path)
    args = ap.parse_args()
    a, b = load(args.old), load(args.new)
    both = sorted(k for k in a.keys() & b.keys() if a[k][0] == b[k][0])
    if not both:
        raise SystemExit("these two models were not tested on the same photos")
    print(f"{len(both):,} photos both were tested on ({len(a):,} / {len(b):,}), {len({a[k][0] for k in both})} dishes\n")
    ok = np.array([[a[k][0] == a[k][1], b[k][0] == b[k][1], a[k][0] in a[k][2], b[k][0] in b[k][2]] for k in both], float)
    print(f"{'':22}{'old':>9}{'new':>9}{'change':>9}")

    def line(name: str, x: float, y: float) -> None:
        print(f"{name:22}{x:9.2%}{y:9.2%}{(y - x) * 100:+9.2f}")

    line("right first time", ok[:, 0].mean(), ok[:, 1].mean())
    line("in the top 5", ok[:, 2].mean(), ok[:, 3].mean())
    line("macro F1", macro_f1([a[k][:2] for k in both]), macro_f1([b[k][:2] for k in both]))
    print("\nright first time, per photo source")
    src = np.array([k.split("/")[0] for k in both])
    for s, n in Counter(src).most_common():
        i = src == s
        line(f"  {s} ({n:,})", ok[i, 0].mean(), ok[i, 1].mean())
    rng = np.random.default_rng(0)
    d = ok[:, 1] - ok[:, 0]
    boot = [d[rng.integers(0, len(d), len(d))].mean() * 100 for _ in range(500)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"\nchange in 'right first time': {d.mean() * 100:+.2f} points (95% range {lo:+.2f} to {hi:+.2f})")
    print("=> " + ("a real improvement" if lo > 0 else "worse" if hi < 0 else "no clear difference: keep the old model"))
    per = defaultdict(list)
    for k, x in zip(both, d):
        per[a[k][0]].append(x)
    ch = sorted(((np.mean(v), len(v), c) for c, v in per.items() if len(v) >= 10))
    for title, part in (("most improved", ch[::-1][:10]), ("most worsened", ch[:10])):
        print(f"\n{title}: " + ", ".join(f"{c} {m * 100:+.0f} ({n})" for m, n, c in part if m))


if __name__ == "__main__":
    main()
