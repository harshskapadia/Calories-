"""Data preparation: your own photos (data/my_photos), merged / dropped classes and keeping an earlier run's split.
Everything runs on temporary folders: no dataset and no network needed."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
import prepare_food101 as P  # noqa: E402


def _photos(folder: Path, n: int, colour=(200, 120, 40)) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        Image.new("RGB", (640, 480), (colour[0], (colour[1] + 7 * i) % 255, colour[2])).save(folder / f"IMG_{i:04d}.jpg")


def test_dish_names_know_classes_and_world_dishes() -> None:
    names = P.dish_names()
    assert names["halal snack pack"] == "wd_Q24027629"
    assert names["paani puri"] == "paani_puri" and names["french fries"] == "french_fries"


def test_my_photos_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(P, "ROOT", tmp_path)
    (tmp_path / "docs" / "data").mkdir(parents=True)
    (tmp_path / "docs" / "data" / "foods.json").write_text((ROOT / "docs" / "data" / "foods.json").read_text(encoding="utf-8"),
                                                           encoding="utf-8")
    _photos(tmp_path / "my" / "Halal snack pack", 30)
    _photos(tmp_path / "my" / "pani_puri", 5)          # too few: skipped
    _photos(tmp_path / "my" / "Grandma's mystery stew", 20)  # unknown dish: skipped
    out = P.export_local_folder({"path": "my", "min_images": 15}, tmp_path / "out", 256)
    rows = list(csv.DictReader(open(out / "index.csv", encoding="utf-8")))
    assert {r["label"] for r in rows} == {"wd_Q24027629"} and len(rows) == 30
    assert 2 <= sum(r["split"] == "test" for r in rows) <= 12  # every 5th photo (by content) is for testing
    img = Image.open(out / rows[0]["path"])
    assert min(img.size) == 256


def test_exported_corrections_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The app's "Export my corrections" zip names folders "<name> [<key>]": the key wins, whatever the name says."""
    monkeypatch.setattr(P, "ROOT", tmp_path)
    (tmp_path / "docs" / "data").mkdir(parents=True)
    (tmp_path / "docs" / "data" / "foods.json").write_text((ROOT / "docs" / "data" / "foods.json").read_text(encoding="utf-8"),
                                                           encoding="utf-8")
    _photos(tmp_path / "my" / "Çörek [wd_Q24027629]", 16)      # name the old normaliser can't read
    _photos(tmp_path / "my" / "Whatever [not_a_dish_key]", 16)  # unknown key: skipped
    out = P.export_local_folder({"path": "my", "min_images": 15}, tmp_path / "out", 256)
    rows = list(csv.DictReader(open(out / "index.csv", encoding="utf-8")))
    assert {r["label"] for r in rows} == {"wd_Q24027629"} and len(rows) == 16


def test_dish_names_are_tidy() -> None:
    sys.path.insert(0, str(ROOT))
    from src.nutrition import nice_name

    assert nice_name("goose as food") == "Goose" and nice_name("gimbap") == "Gimbap" and nice_name("Vieta (dish)") == "Vieta"
    assert nice_name("Koba (sweet)") == "Koba (sweet)" and nice_name("iPhone cake") == "iPhone cake"
    import json

    meta = json.loads((ROOT / "docs" / "model" / "meta.json").read_text(encoding="utf-8"))
    assert not [n for n in meta["display_names"] if n[:1].islower()]


def test_merges_drops_and_kept_splits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    merges = yaml.safe_load((ROOT / "data" / "class_merges.yaml").read_text(encoding="utf-8"))
    dup, parent = "wd_Q152088", merges["merge"]["wd_Q152088"]  # fries -> french_fries
    gone = merges["drop"][1]
    monkeypatch.setattr(P, "CACHE", tmp_path)
    monkeypatch.setattr(P, "SPLITS", tmp_path / "splits")
    src = tmp_path / "src_256"
    src.mkdir()
    rows = [(f"train/{c}/{i}.jpg", c, "train") for c in (parent, dup, gone, "pizza") for i in range(40)]
    rows += [(f"test/{c}/{i}.jpg", c, "test") for c in (parent, "pizza") for i in range(25)]
    with open(src / "index.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("path", "label", "split"), *rows])
    monkeypatch.setattr(P, "load_sources", lambda: {"s": {"dir": "src_256"}})
    index = P.build_combined_index(["s"], 256, "t")
    labels = {r["label"] for r in csv.DictReader(open(index, encoding="utf-8"))}
    assert labels == {parent, "pizza"}  # the duplicate joined its parent, the vague class is gone

    # an earlier run put two of these train photos into its test set: they must stay there
    (tmp_path / "splits").mkdir()
    for split, paths in {"train": [], "val": [], "test": [f"src_256/train/{dup}/0.jpg", "src_256/train/pizza/1.jpg"]}.items():
        with open(tmp_path / "splits" / f"old_{split}.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([("path", "label"), *[(p, "x") for p in paths]])
    out = P.make_splits(tmp_path, name="new", index_file=index, keep_splits_from="old")
    test = {r["path"]: r["label"] for r in csv.DictReader(open(out["test"], encoding="utf-8"))}
    train = {r["path"] for r in csv.DictReader(open(out["train"], encoding="utf-8"))}
    assert test[f"src_256/train/{dup}/0.jpg"] == parent and "src_256/train/pizza/1.jpg" in test
    assert not ({f"src_256/train/{dup}/0.jpg", "src_256/train/pizza/1.jpg"} & train)


def test_photo_checks_leave_out_wrong_photos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """scripts/clean_photos.py: photos a vision model marked "no" are skipped; "unsure" ones are kept."""
    from types import SimpleNamespace as NS

    sys.path.insert(0, str(ROOT / "scripts"))
    import clean_photos as C

    monkeypatch.setattr(C, "CHECKS", tmp_path / "checks.csv.gz")
    C.save_checks({("s", "train/pizza/0.jpg"): {"source": "s", "path": "train/pizza/0.jpg", "label": "pizza",
                                                 "verdict": "no", "reason": "a restaurant", "model": "m"},
                   ("s", "train/pizza/1.jpg"): {"source": "s", "path": "train/pizza/1.jpg", "label": "pizza",
                                                 "verdict": "unsure", "reason": "", "model": "m"}})
    assert C.rejected() == {("s", "train/pizza/0.jpg")}

    monkeypatch.setattr(P, "CACHE", tmp_path)
    (tmp_path / "src_256").mkdir()
    with open(tmp_path / "src_256" / "index.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("path", "label", "split"), *[(f"train/pizza/{i}.jpg", "pizza", "train") for i in range(3)]])
    monkeypatch.setattr(P, "load_sources", lambda: {"s": {"dir": "src_256"}})
    paths = {r["path"] for r in csv.DictReader(open(P.build_combined_index(["s"], 256, "t"), encoding="utf-8"))}
    assert paths == {"src_256/train/pizza/1.jpg", "src_256/train/pizza/2.jpg"}

    # answers: a clean JSON verdict, a refusal and a cut-off answer (both keep the photo)
    msg = lambda stop, text: NS(stop_reason=stop, content=[NS(type="text", text=text)])  # noqa: E731
    assert C.parse(msg("end_turn", '{"verdict": "no", "reason": "raw dough"}')) == ("no", "raw dough")
    assert C.parse(msg("refusal", ""))[0] == "unsure"
    assert C.parse(msg("max_tokens", '{"verd'))[0] == "unsure"
    assert C.parse(msg("end_turn", "not json"))[0] == "unsure"


def test_photo_checks_never_starve_a_dish(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CLIP's "looks like another dish" is cancelled for a dish left with < 15 photos; "a market stall" never is."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import clean_photos as C

    def row(lab, i, verdict, reason):
        return (("s", f"{lab}/{i}.jpg"), {"source": "s", "path": f"{lab}/{i}.jpg", "label": lab, "verdict": verdict,
                                          "reason": reason, "model": "clip:ViT-L-14"})
    checks = dict([row("koba", i, "yes", "") for i in range(6)]
                  + [row("koba", 10, "no", "looks like sapin-sapin"), row("koba", 11, "no", "looks like a market stall")]
                  + [row("pizza", i, "yes", "") for i in range(20)] + [row("pizza", 50, "no", "looks like Sushi")])
    monkeypatch.setattr(C, "CHECKS", tmp_path / "c.csv.gz")
    C.save_checks(checks)
    assert C.rejected() == {("s", "koba/11.jpg"), ("s", "pizza/50.jpg")}


def test_new_image_size_keeps_the_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """v8 exports photos at 336 px: every photo v7 had (at 256 px) keeps its train/test split; Commons stays at 256."""
    assert P.same_photo("food101_336/train/pizza/train_000001.jpg") == "food101/train/pizza/train_000001.jpg"
    assert P.source_dir({"dir": "food101_256"}, 336) == "food101_336"
    assert P.source_dir({"dir": "commons_256", "max_short_side": 256}, 336) == "commons_256"
    monkeypatch.setattr(P, "CACHE", tmp_path)
    monkeypatch.setattr(P, "SPLITS", tmp_path / "splits")
    (tmp_path / "splits").mkdir()
    for split, paths in {"train": [], "val": [], "test": ["food101_256/train/pizza/3.jpg"]}.items():
        with open(tmp_path / "splits" / f"old_{split}.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([("path", "label"), *[(p, "pizza") for p in paths]])
    index = tmp_path / "index.csv"
    with open(index, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("path", "label", "split"),
                                 *[(f"food101_336/train/pizza/{i}.jpg", "pizza", "train") for i in range(60)],
                                 *[(f"food101_336/test/pizza/{i}.jpg", "pizza", "test") for i in range(25)]])
    out = P.make_splits(tmp_path, name="new", index_file=index, keep_splits_from="old")
    test = {r["path"] for r in csv.DictReader(open(out["test"], encoding="utf-8"))}
    train = {r["path"] for r in csv.DictReader(open(out["train"], encoding="utf-8"))}
    assert "food101_336/train/pizza/3.jpg" in test and "food101_336/train/pizza/3.jpg" not in train


def _noise(path: Path, seed: int, size: tuple[int, int] = (320, 240)) -> None:
    """A photo-like random picture (large soft blobs), different for every seed."""
    import random

    rng = random.Random(seed)
    small = Image.new("RGB", (8, 6))
    small.putdata([tuple(rng.randrange(256) for _ in range(3)) for _ in range(48)])
    path.parent.mkdir(parents=True, exist_ok=True)
    small.resize(size, Image.BICUBIC).save(path, quality=92)


def test_web_photos_only_train_and_same_exam(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Tagged web photos (train_only) never reach val/test, copies of test photos are left out, and keep_test_from gives
    exactly the earlier model's test photos, also when the image size of the export changed."""
    monkeypatch.setattr(P, "ROOT", tmp_path)
    monkeypatch.setattr(P, "SPLITS", tmp_path / "splits")
    root = tmp_path / "cache"
    rows = []
    for i in range(60):
        rel = f"good_336/{'test' if i < 10 else 'train'}/pizza/{i}.jpg"
        _noise(root / rel, i)
        rows.append((rel, "pizza", rel.split("/")[1]))
    for i in range(30):
        rel = f"web_336/train/pizza/{i}.jpg"
        _noise(root / rel, 1000 + i)
        rows.append((rel, "pizza", "train"))
    _noise(root / "web_336/train/pizza/copy.jpg", 3, size=(200, 150))   # test photo 3, smaller
    rows.append(("web_336/train/pizza/copy.jpg", "pizza", "train"))
    with open(root / "index.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("path", "label", "split"), *rows])
    exam = [f"good_256/{'test' if i < 10 else 'train'}/pizza/{i}.jpg" for i in (0, 1, 2, 3, 20, 21)]
    with open(tmp_path / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("path", "true"), *[(p, "pizza") for p in exam]])

    paths = P.make_splits(root, "x", keep_test_from="predictions.csv", train_only=("web_336",))
    got = {s: [r["path"] for r in csv.DictReader(open(p, encoding="utf-8"))] for s, p in paths.items()}
    assert {P.same_photo(p) for p in got["test"]} == {P.same_photo(p) for p in exam}
    assert not [p for p in got["val"] + got["test"] if p.startswith("web_")]
    web = [p for p in got["train"] if p.startswith("web_")]
    assert "web_336/train/pizza/copy.jpg" not in web and len(web) == 30
    assert len(got["train"]) + len(got["val"]) + len(got["test"]) == 60 + 30


def test_photo_address_on_amazon() -> None:
    # checked against the bucket: these addresses exist there
    assert P.yfcc_photo_url("http://farm1.staticflickr.com/38/76008300_c573cc6e42.jpg").count("/") == 7
    import hashlib

    u = "http://farm1.staticflickr.com/1/29060_e90c2a0c1c.jpg"
    plain = hashlib.md5(u.encode()).hexdigest()
    assert "0" in plain and len(P.yfcc_photo_url(u).split("/")[-1]) < len(plain) + 4   # leading zeros are left out


def test_flickr_tags_name_one_dish() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_flickr_dishes as F

    assert F.match("lunch", "padthai,thai food")[0] == "pad_thai"
    assert F.match("IMG_1", "lahmacun,istanbul")[0] == "lahmacun"
    assert F.match("Banana bread", "food,baking") is None              # a longer name that is something else
    assert F.match("dinner", "sushi,ramen") is None                    # two dishes: which one is it?
    assert F.match("My new laptop", "apple,macbook") is None           # needs a food tag
    assert F.match("Snack", "apple,fruit,food")[0] == "apple"


def test_drinks_and_fruit_prepare_themselves(tmp_path, monkeypatch):
    """On a new computer (a cloud GPU) the Food Recognition photos aren't there: the export prepares them itself, and
    the plate classes keep the numbers they had in the YOLO labels (0 = candy, without the background)."""
    import subprocess

    spec = P.load_sources()["frcitems"]
    monkeypatch.setattr(P, "CACHE", tmp_path)
    calls = []

    def fake_prepare(cmd, check):
        calls.append(cmd[-1])
        names = yaml.safe_load((ROOT / "data" / "foodseg103_classes.json").read_text(encoding="utf-8"))
        k = list(names.values()).index("banana") - 1
        for d in ("images/train", "labels/train", "labels/val"):
            (tmp_path / spec["root"] / d).mkdir(parents=True)
        Image.new("RGB", (400, 300), "yellow").save(tmp_path / spec["root"] / "images/train/frc_1.jpg")
        (tmp_path / spec["root"] / "labels/train/frc_1.txt").write_text(f"{k} 0.1 0.1 0.8 0.1 0.8 0.9\n")

    monkeypatch.setattr(subprocess, "run", fake_prepare)
    out = P.export_local_seg_crops({**spec, "min_images": 1}, tmp_path / "out", 256)
    assert calls and calls[0].endswith("prepare_foodrec.py")
    assert [r["label"] for r in csv.DictReader(open(out / "index.csv"))] == ["banana"]


def test_large_files_are_fetched_in_bulk_and_checked(tmp_path, monkeypatch):
    """Many small files come with one request per 200, are checked by hash, and finished ones aren't fetched again."""
    import hashlib
    import io
    import json
    import urllib.request

    files = {f"d/{i}.jpg": f"photo {i}".encode() for i in range(5)}
    (tmp_path / "d").mkdir()
    by_oid = {}
    for rel, data in files.items():
        oid = hashlib.sha256(data).hexdigest()
        by_oid[oid] = data
        (tmp_path / rel).write_text(f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {len(data)}\n")
    bad = hashlib.sha256(b"photo 4").hexdigest()
    asked = []

    def fake_open(req, timeout):
        if isinstance(req, str):
            oid = req.rsplit("/", 1)[1]
            return io.BytesIO(b"broken" if oid == bad else by_oid[oid])
        asked.append(json.loads(req.data)["objects"])
        return io.BytesIO(json.dumps({"objects": [
            {"oid": o["oid"], "actions": {"download": {"href": f"https://cdn/{o['oid']}"}}} for o in asked[-1]]}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_open)
    monkeypatch.setattr("time.sleep", lambda s: None)
    done = P.fetch_lfs_photos("https://x", tmp_path, list(files))
    assert sorted(done) == sorted(files)[:4] and len(asked) == 1   # the damaged file is not accepted
    assert all((tmp_path / r).read_bytes() == files[r] for r in done)
    P.fetch_lfs_photos("https://x", tmp_path, sorted(done))
    assert len(asked) == 1
