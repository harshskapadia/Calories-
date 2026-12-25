"""Photo list for training on far more real photos: openly licensed Flickr photos whose owners tagged one of our dishes.

YFCC100M is an index of 100 million Flickr photos with the title, the tags and the licence their owners gave them, and
Amazon's open-data programme hosts the photos (bucket ``multimedia-commons``). This script keeps the photos that

  * are CC BY or CC BY-SA (free to use, also commercially, with credit),
  * are tagged or titled with exactly ONE dish the app knows, in any language (data/dish_aliases.yaml and the Wikidata
    names in data/dish_names_world.json), or whose AI description (CommonCatalog recaptions, CC BY 4.0) names exactly one,
  * and have a sign that it really is food: that description, or another food tag when there is none. (People name cats
    "Wonton" and tag Berlin, which is also a jam doughnut: two of three tagged photos turn out not to show a meal.)

It writes data/flickr_dishes.csv.gz: label, photo address, owner, licence. That list is committed, so training only
downloads the photos it names (data/prepare_food101.py, type ``flickr_photos``). Tags can be wrong, so these photos are
used for training only, never for testing, and a vision model checks them first (scripts/clean_photos.py).

    gcc -O2 -o yf scripts/yfcc_index.c                       # 1. filter the 65 GB index while it streams (~10-20 min)
    curl -s https://multimedia-commons.s3-us-west-2.amazonaws.com/tools/etc/yfcc100m_dataset.sql | ./yf | gzip -1 > idx/0.gz
    curl -L -o cc.parquet https://huggingface.co/datasets/BootsofLagrangian/commoncatalog-cc-by-recap-qwen3p5-35b-a3b/resolve/main/data/train-00000-of-00001.parquet
    python scripts/build_flickr_dishes.py --index idx --captions cc.parquet      # 2. match
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "flickr_dishes.csv.gz"
CAP_WEAK, CAP_KNOWN = 600, 200   # per dish; dishes with Food-101's 750 clean photos need fewer new ones
FILL_UP = 100                    # photos without a description are noisier: only for dishes that have fewer than this
PER_OWNER = 12                   # per dish, so one person's 200 shots of the same dinner don't dominate
DESCRIBED = 3                    # score of a photo whose description sounds like a meal (a tag and a food tag: 1 each)
OPENING = 400                    # characters of the AI description that say what the photo is of

FOOD_TAGS = set("""food foods foodporn foodie foodphotography foodpics cuisine cooking cooked homemade recipe dish meal dinner lunch
breakfast brunch supper restaurant eating eat yummy delicious tasty yum dessert desserts sweet sweets snack snacks streetfood
appetizer soup salad bread bakery baking baked pastry cake noodles noodle rice meat beef pork chicken fish seafood vegetable
vegetables vegetarian vegan fruit fruits cheese sauce plate bowl spicy fried grilled comida cena almuerzo nourriture essen
cibo cucina gastronomia gastronomy culinary comida eten mat ruoka yemek makanan 食べ物 料理 ごはん グルメ ランチ 美食 食物 음식
еда кухня cafe diner bistro drink tea coffee dimsum bento tapas curry pasta sandwich chocolate""".split())
FOOD_TEXT = re.compile(r"\b(plates?|plated|bowls?|dish(es)?|served|serving|food|meal|garnish\w*|topped|sauce|slices?|"
                       r"sliced|platter|skillet|dessert|pastry|pastries|baked|fried|grilled|roasted|cooked|snack|soup|"
                       r"stew|noodles|rice|bread|meat|cake|salad|crispy|broth|filling|dough|fruit|glass|cup|mug)\b", re.I)
NOT_MEAL = re.compile(r"\b(illustration|drawing|painting|cartoon|sketch|poster|advertisement|signboard|signage|storefront|"
                      r"billboard|book|magazine|screenshot|figurines?|toys?|plush|sculpture|costume|knitted|crochet\w*|"
                      r"embroider\w*|menu|facade|building|street scene|crowd|orchard|blossoms?|growing|garden|vineyard|"
                      r"tree|market stall|stall|vendors?|crates?|shelves|supermarket|packag\w+|box of|boxes|cans?|"
                      r"bottles?|raw|uncooked|unbaked|birds?|dogs?|cats?|horses?|insects?|"
                      r"(man|woman|person|child|boy|girl|men|women|people|baby|couple|chef)( \w+)? "
                      r"(sits?|stands?|smiles?|poses?|leans?|looks?|gazes?|wears?|wearing|holds?|standing|sitting))\b", re.I)


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower().replace("’", "'").replace("ı", "i").replace("ł", "l").replace("ø", "o"))
    return unicodedata.normalize("NFC", "".join(c for c in s if not ("\u0300" <= c <= "\u036f")))


def key(s: str) -> str:
    """Spelling without spaces and hyphens: Flickr tags are often written together ('padthai')."""
    return re.sub(r"[\s\-_'\".]+", "", norm(s))


def vocabulary() -> tuple[dict[str, str], dict[str, str], set[str], set[str]]:
    """(spelling -> dish) for titles, (joined spelling -> dish) for tags, the dishes that need a food tag, and the joined
    spellings that are our own names (not Wikidata's) and safe to look for in a description."""
    meta = json.loads((ROOT / "docs/model/meta.json").read_text(encoding="utf-8"))
    al = yaml.safe_load((ROOT / "data/dish_aliases.yaml").read_text(encoding="utf-8"))
    world = json.loads((ROOT / "data/dish_names_world.json").read_text(encoding="utf-8"))
    merge = meta.get("merge") or {}
    gone = set(meta.get("drop") or []) | set(al.get("skip") or [])
    only = set(al.get("only_aliases") or []) - set(al.get("needs_food") or [])   # those are safe with a food tag
    words: dict[str, str] = {}
    sure: set[str] = set()
    extra: dict[str, set[str]] = defaultdict(set)
    for k, name in zip(meta["classes"], meta["display_names"]):
        lab = merge.get(k, k)
        if k in gone or lab in gone:
            continue
        names = [*(al["names"].get(k) or [])] + ([] if k in only else [name])
        for n in names:
            n = norm(re.sub(r"\s*\bPAT\b", "", n)).strip()
            forms = {n}
            if n.isascii():
                forms |= {n + "s"} if not n.endswith("s") else ({n[:-1]} if not n.endswith("ss") else set())
                if n.endswith("y"):
                    forms.add(n[:-1] + "ies")
            for f in forms:
                words.setdefault(f, lab)
                sure.add(f)
        if k not in only:
            for n in world.get(k, []):
                n = norm(re.sub(r"\(.*?\)", "", n)).strip()
                # short Latin-script names mean too many other things ("poke", "gui"); two words of any script are fine
                if len(n) >= (5 if re.match(r"[a-z]", n) else 2):
                    extra[n].add(lab)
    blocked = {norm(b) for b in al.get("block") or []} | {norm(b) for b in al.get("block_world") or []}
    for n, labs in extra.items():   # a name that two dishes share, or that is another dish's main name, is no use
        if len(labs) == 1 and n not in sure and n not in blocked:
            words[n] = next(iter(labs))
    for b in blocked:
        words[b] = ""
    words = {" ".join(re.findall(r"[^\W_]+(?:'[^\W_]+)*", w)) or w: lab for w, lab in words.items()}
    tags: dict[str, str] = {}
    for w, lab in words.items():
        k = key(w)
        tags[k] = lab if tags.get(k, lab) == lab else ""
    own = {key(w) for w in sure} - {key(w) for w in al.get("not_in_descriptions") or []}
    return words, tags, set(al.get("needs_food") or []), own


_V = None
LONGEST = 6   # words in the longest dish name looked up in a title


def match(title: str, tags: str, described: bool = False) -> tuple[str, str, bool, bool] | None:
    """(dish, the spelling found, named by a tag, has another food tag) when title and tags name exactly one dish."""
    global _V
    if _V is None:
        _V = vocabulary()
    words, tagmap, needs, own = _V
    parts = [t.strip() for t in tags.split(",") if t.strip()]
    found = {k: tagmap[k] for t in parts if (k := key(t)) in tagmap and tagmap[k]}
    named = bool(found)
    tw = re.findall(r"[^\W_]+(?:'[^\W_]+)*", norm(title))
    i = 0
    while i < len(tw):   # longest name first, so "banana bread" is never a banana
        for n in range(min(LONGEST, len(tw) - i), 0, -1):
            w = " ".join(tw[i:i + n])
            if w in words:
                if words[w] and (not described or key(w) in own):
                    found[key(w)] = words[w]
                i += n - 1
                break
        i += 1
    if len(set(found.values())) != 1:
        return None
    lab = next(iter(found.values()))
    food = any(w in FOOD_TAGS for t in parts if tagmap.get(key(t)) != lab for w in norm(t).split())
    if lab in needs and not food and not described:
        return None
    return lab, min(found), named, food


def scan(piece: str) -> list[tuple]:
    """Index rows (one piece) that name one dish."""
    out = []
    with gzip.open(piece, "rt", encoding="utf-8", errors="ignore", newline="\n") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) == 5 and (m := match(c[3], c[4])):
                out.append((c[0], c[1], c[2], *m))
    return out


def photo_id(url: str) -> str:
    m = re.search(r"/(\d+)_[0-9a-f]+(_\w)?\.\w+$", url)
    return m.group(1) if m else ""


def is_meal(head: str) -> bool:
    return bool(FOOD_TEXT.search(head) and not NOT_MEAL.search(head))


def described(job: tuple[str, int, frozenset]) -> tuple[dict[str, bool], dict[str, tuple[str, str]]]:
    """One block of the descriptions: for the tagged photos, does it sound like a meal? And for every photo that does:
    the one dish the description names, if any."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    path, rg, ids = job
    t = pq.ParquetFile(path).read_row_group(rg, columns=["source_url", "caption_text"])
    pid = [photo_id(u or "") for u in t["source_url"].to_pylist()]
    heads = pc.utf8_slice_codeunits(t["caption_text"], 0, OPENING)
    likely = pc.fill_null(pc.match_substring_regex(heads, r"(?i)\b(plate|bowl|dish|served|serving|food|meal|garnish|topped|"
                          r"slice|platter|dessert|pastry|fried|grilled|baked|roasted|soup|noodle|cake|cooked)"), False)
    told, named = {}, {}
    for p, h, maybe in zip(pid, heads.to_pylist(), likely.to_pylist()):
        if not h or not p or not (maybe or p in ids):
            continue
        ok = is_meal(h)
        if p in ids:
            told[p] = ok
        elif ok and (m := match(h, "", described=True)):
            named[p] = m[:2]
    return told, named


def addresses(job: tuple[str, frozenset]) -> list[tuple[str, str, str]]:
    """Address, licence and owner of the photos with these ids, from one piece of the index."""
    piece, ids = job
    out = []
    with gzip.open(piece, "rt", encoding="utf-8", errors="ignore", newline="\n") as f:
        for line in f:
            c = line.split("\t", 3)
            if len(c) == 4 and photo_id(c[0]) in ids:
                out.append((c[0], c[1], c[2]))
    return out


def main() -> None:
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=Path, required=True, help="folder with the filtered index (*.gz)")
    ap.add_argument("--captions", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--keep-rows", type=Path, help="save/reuse the matched rows here (to try other limits quickly)")
    a = ap.parse_args()
    if a.keep_rows and a.keep_rows.exists():
        rows, seen = json.loads(a.keep_rows.read_text())
    else:
        with ProcessPoolExecutor() as ex:
            rows = [r for part in ex.map(scan, [str(p) for p in sorted(a.index.glob("*.gz"))]) for r in part]
        print(f"{len(rows):,} photos name one dish", flush=True)
        ids = frozenset(photo_id(r[0]) for r in rows)
        seen, named = {}, {}
        n = pq.ParquetFile(a.captions).num_row_groups
        with ProcessPoolExecutor() as ex:
            for told, more in ex.map(described, [(str(a.captions), i, ids) for i in range(n)]):
                seen.update(told)
                named.update(more)
            print(f"{len(seen):,} of them have a description; {sum(seen.values()):,} sound like a meal", flush=True)
            want = frozenset(named)
            for part in ex.map(addresses, [(str(p), want) for p in sorted(a.index.glob("*.gz"))]):
                rows += [(u, lic, o, *named[photo_id(u)], False, False) for u, lic, o in part]
        seen.update(dict.fromkeys(named, True))
        print(f"{len(named):,} more photos whose description names one dish", flush=True)
        if a.keep_rows:
            a.keep_rows.write_text(json.dumps([rows, seen]))
    own = vocabulary()[3]
    known = set((ROOT / "data/food101_classes.txt").read_text(encoding="utf-8").split())
    pool: dict[str, list] = defaultdict(list)
    # A name can be something else entirely ("Berlin" is also a jam doughnut, "Manta" a city): of the photos that have a
    # description, how many does it call food? Names below a third are not used.
    told: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for url, _, _, lab, word, _, _ in rows:
        if (d := seen.get(photo_id(url))) is not None:
            told[f"{lab}|{word}"][0] += d
            told[f"{lab}|{word}"][1] += 1
    bad = {k for k, (y, n) in told.items() if n >= 8 and y / n < 1 / 3}
    print(f"names that mostly show something else, used only with a description that fits ({len(bad)}): "
          + ", ".join(k.split("|")[1] for k in sorted(bad, key=lambda k: -told[k][1])[:80]))
    for url, lic, owner, lab, word, named, food in rows:
        d = seen.get(photo_id(url))
        if f"{lab}|{word}" in bad and word not in own:   # a meal in Berlin is still not a jam doughnut
            continue
        # no description: it needs a name that can be trusted, and another food tag unless that name nearly always is food
        y, n = told.get(f"{lab}|{word}", (0, 0))
        if d is False or (d is None and (f"{lab}|{word}" in bad or not (food or (n >= 3 and y / n >= 0.6)))):
            continue
        h = hashlib.md5(url.encode()).hexdigest()
        # best evidence first: described as food and tagged > described as food > tagged with other food words
        pool[lab].append((-(DESCRIBED * (d is True) + bool(named) + bool(food)), h, url, owner, lic))
    kept = Counter()
    with gzip.open(a.out, "wt", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["label", "url", "owner", "licence"])
        for lab in sorted(pool):
            per = Counter()
            for score, _, url, owner, lic in sorted(pool[lab]):
                if kept[lab] >= (FILL_UP if score > -DESCRIBED else CAP_KNOWN if lab in known else CAP_WEAK):
                    break
                if per[owner] < PER_OWNER:
                    per[owner] += 1
                    kept[lab] += 1
                    w.writerow([lab, url, owner, lic])
    print(f"{sum(kept.values()):,} photos of {len(kept)} dishes -> {a.out}")


if __name__ == "__main__":
    main()
