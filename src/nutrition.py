"""Food-101 class -> nutrition lookup and portion scaling.

Values come from ``data/nutrition.csv`` (built by ``data/build_nutrition.py`` from
USDA FoodData Central / FNDDS). All numbers are *estimates* for a typical recipe.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, asdict
from functools import lru_cache
from pathlib import Path

DEFAULT_CSV = Path(__file__).resolve().parents[1] / "data" / "nutrition.csv"   # dishes the model can recognise
SEARCH_CSV = Path(__file__).resolve().parents[1] / "data" / "food_search.csv"  # every USDA FNDDS food (~5,400)
# world dishes (wd_<Wikidata QID>, approximate nutrition) written by scripts/build_world_dishes.py; the dish model
# learns some of them from Wikimedia Commons photos (scripts/build_commons_dishes.py)
WORLD_JSON = Path(__file__).resolve().parents[1] / "docs" / "data" / "foods.json"

# Portion presets expressed as a multiple of the class's typical serving weight.
PORTION_MULTIPLIERS: dict[str, float] = {"small": 0.6, "medium": 1.0, "large": 1.5}

# Atwater general factors (kcal per gram of macronutrient).
KCAL_PER_G = {"protein": 4.0, "carbs": 4.0, "fat": 9.0}


@dataclass(frozen=True)
class FoodInfo:
    """Per-100 g nutrition facts plus the typical serving weight for one class."""

    name: str
    display_name: str
    kcal_per_100g: float
    protein_per_100g: float
    carbs_per_100g: float
    fat_per_100g: float
    serving_g: float
    match: str = "exact"
    source: str = ""
    notes: str = ""


@dataclass(frozen=True)
class NutritionEstimate:
    """Nutrition for a specific portion of a food."""

    name: str
    display_name: str
    grams: float
    kcal: float
    protein_g: float
    carbs_g: float
    fat_g: float

    def as_dict(self) -> dict[str, float | str]:
        return asdict(self)

    def macro_kcal(self) -> dict[str, float]:
        """Energy contributed by each macronutrient (useful for a pie/bar chart)."""
        return {
            "protein": self.protein_g * KCAL_PER_G["protein"],
            "carbs": self.carbs_g * KCAL_PER_G["carbs"],
            "fat": self.fat_g * KCAL_PER_G["fat"],
        }


class NutritionDB:
    """In-memory nutrition table keyed by Food-101 class name."""

    def __init__(self, foods: dict[str, FoodInfo]):
        if not foods:
            raise ValueError("nutrition table is empty")
        self._foods = foods

    @classmethod
    def from_csv(cls, path: str | Path = DEFAULT_CSV) -> "NutritionDB":
        foods: dict[str, FoodInfo] = {}
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                info = FoodInfo(
                    name=row["class"],
                    display_name=row["display_name"],
                    kcal_per_100g=float(row["kcal_per_100g"]),
                    protein_per_100g=float(row["protein_per_100g"]),
                    carbs_per_100g=float(row["carbs_per_100g"]),
                    fat_per_100g=float(row["fat_per_100g"]),
                    serving_g=float(row["serving_g"]),
                    match=row.get("match", ""),
                    source=row.get("fndds_description", ""),
                    notes=row.get("notes", ""),
                )
                if min(info.kcal_per_100g, info.protein_per_100g, info.carbs_per_100g,
                       info.fat_per_100g) < 0 or info.serving_g <= 0:
                    raise ValueError(f"invalid nutrition row for {info.name!r}")
                foods[info.name] = info
        return cls(foods)

    # ------------------------------------------------------------------ lookup
    @staticmethod
    def normalize(name: str) -> str:
        """Map user/display spellings ('Apple Pie', 'apple-pie') to the class key."""
        return name.strip().lower().replace("-", "_").replace(" ", "_")

    def __contains__(self, name: str) -> bool:
        return self.normalize(name) in self._foods

    def __len__(self) -> int:
        return len(self._foods)

    @property
    def classes(self) -> list[str]:
        return sorted(self._foods)

    def get(self, name: str) -> FoodInfo:
        key = self.normalize(name)
        if key not in self._foods:
            raise KeyError(f"unknown food class: {name!r}")
        return self._foods[key]

    # ---------------------------------------------------------------- portions
    def portion_grams(self, name: str, portion: str | float = "medium") -> float:
        """Resolve a portion preset ('small'|'medium'|'large') or explicit grams."""
        if isinstance(portion, str):
            key = portion.strip().lower()
            if key not in PORTION_MULTIPLIERS:
                raise ValueError(f"portion must be one of {list(PORTION_MULTIPLIERS)} or grams")
            return self.get(name).serving_g * PORTION_MULTIPLIERS[key]
        grams = float(portion)
        if grams < 0:
            raise ValueError("grams must be non-negative")
        return grams

    def estimate(self, name: str, portion: str | float = "medium") -> NutritionEstimate:
        """Nutrition for ``portion`` of ``name`` (linear scaling from per-100 g values)."""
        info = self.get(name)
        grams = self.portion_grams(name, portion)
        f = grams / 100.0
        return NutritionEstimate(
            name=info.name,
            display_name=info.display_name,
            grams=round(grams, 1),
            kcal=round(info.kcal_per_100g * f, 1),
            protein_g=round(info.protein_per_100g * f, 1),
            carbs_g=round(info.carbs_per_100g * f, 1),
            fat_g=round(info.fat_per_100g * f, 1),
        )


def total(estimates: list[NutritionEstimate]) -> dict[str, float]:
    """Sum several items (e.g. a multi-food plate)."""
    keys = ("grams", "kcal", "protein_g", "carbs_g", "fat_g")
    return {k: round(sum(getattr(e, k) for e in estimates), 1) for k in keys}


def nice_name(name: str) -> str:
    """Tidy a Wikidata label for display: "goose as food" -> "Goose", "Vieta (dish)" -> "Vieta", "gimbap" -> "Gimbap"."""
    n = re.sub(r"^(Category|Cookbook):", "", name.strip())
    n = re.sub(r"\s+as food$", "", n)
    n = re.sub(r"\s*\((food|dish)\)$", "", n, flags=re.I)
    return n[:1].upper() + n[1:] if n and not n[1:2].isupper() else (n or name)


def world_dishes(path: str | Path = WORLD_JSON) -> dict[str, FoodInfo]:
    """The wd_* world dishes from the web app's food table, keyed like NutritionDB keys (lower case)."""
    import json

    if not Path(path).exists():
        return {}
    out = {}
    for r in json.loads(Path(path).read_text(encoding="utf-8")):
        if r[0].startswith("wd_"):
            out[NutritionDB.normalize(r[0])] = FoodInfo(name=r[0], display_name=nice_name(r[1]), kcal_per_100g=r[2], protein_per_100g=r[3],
                                                        carbs_per_100g=r[4], fat_per_100g=r[5], serving_g=r[6], match=r[7],
                                                        source=r[8])
    return out


@lru_cache(maxsize=4)
def load_db(path: str | Path = DEFAULT_CSV) -> NutritionDB:
    """Cached loader used by the app and the prediction pipeline: recognisable dishes, plus the world dishes (some of
    which the model can recognise since v5). Table dishes win on clashes."""
    db = NutritionDB.from_csv(path)
    return NutritionDB({**world_dishes(), **db._foods}) if Path(path) == DEFAULT_CSV else db


@lru_cache(maxsize=1)
def load_full_db() -> NutritionDB:
    """Recognisable dishes + every searchable USDA food, for looking up anything the user types.

    Dish entries win on name clashes; USDA entries are keyed ``fndds_<fdc_id>``.
    """
    foods = dict(NutritionDB.from_csv(SEARCH_CSV)._foods) if Path(SEARCH_CSV).exists() else {}
    foods.update(load_db()._foods)
    return NutritionDB(foods)


def search(query: str, limit: int = 20) -> list[FoodInfo]:
    """Case-insensitive search over dishes + USDA foods: all query words must appear in the name.
    Recognisable dishes rank first, then shorter (more generic) USDA names."""
    words = [w for w in query.lower().replace("_", " ").split() if w]
    if not words:
        return []
    hits = [f for f in load_full_db()._foods.values() if all(w in f.display_name.lower() for w in words)]
    hits.sort(key=lambda f: (f.match == "usda", len(f.display_name), f.display_name))
    return hits[:limit]
