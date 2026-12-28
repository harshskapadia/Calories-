# 🍽️ NutriSnap: food photo → dish → portion → calories & macros

[![Try it live](https://img.shields.io/badge/demo-try%20it%20live-2a9d8f)](https://harshskapadia.github.io/Calories-/) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/harshskapadia/Calories-/blob/main/notebooks/nutrisnap_colab.ipynb) [![tests](https://img.shields.io/badge/tests-pytest-green)](tests/) ![python](https://img.shields.io/badge/python-3.11-blue) ![pytorch](https://img.shields.io/badge/PyTorch-timm-orange) ![gradio](https://img.shields.io/badge/demo-Gradio-ff7c00) [![license](https://img.shields.io/badge/license-AGPL--3.0-blue)](LICENSE)

Snap or upload a photo of a meal, or a whole plate, and track it against your own daily calorie target. NutriSnap recognises the dish (**228 Western, Indian, Central Asian, Turkish and East Asian dishes, drinks and fruits**), shows
**where the model looked** (Grad-CAM), estimates the **portion**, and returns **calories, protein, carbs and fat**,
with every number editable, because the model will sometimes be wrong. Anything it can't recognise can be looked
up in a **search over 5,500+ foods** (every USDA FNDDS food plus all 228 dishes).

**▶ Try it: [https://harshskapadia.github.io/Calories-/](https://harshskapadia.github.io/Calories-/)** (runs entirely in your browser; photos never leave your device)

<p align="center"><img src="assets/app_mobile.jpg" width="300" alt="NutriSnap on a phone"></p>

> ⚠️ **All nutrition values are estimates** (typical USDA recipe × estimated portion). Not medical or dietary advice.

---

## Contents
[Problem](#problem) · [Architecture](#architecture) · [Data](#data) · [Multi-cuisine & robustness](#multi-cuisine-model-and-robustness) · [In-browser version](#in-browser-version-free-on-device) · [Results](#results) · [Error analysis](#error-analysis) · [Portion estimation](#portion-estimation) · [Run on your GPU](#run-on-your-own-gpu-recommended) · [Deploy to Hugging Face Spaces](#deploy-to-hugging-face-spaces) · [Limitations](#limitations) · [Future work](#future-work) · [License](#license)

## Problem
Logging food is the step most people give up on in calorie tracking: searching a database and
guessing grams for every meal is tedious. NutriSnap turns it into one photo plus, at most, a correction:

1. **Classify** the dish from a photo (fine-tuned CNN on Food-101).
2. **Explain** the prediction (Grad-CAM) so users can tell when the model is looking at the wrong thing.
3. **Estimate the portion**: S/M/L presets based on USDA typical servings, a grams slider, or (experimental) a reference object in the photo.
4. **Look up nutrition** from a documented USDA FoodData Central table and scale by grams.

The design assumes the model *will* be wrong sometimes. It shows the top-3 predictions with confidence,
flags low-confidence predictions, and lets the user re-pick the dish, which re-computes the portion,
nutrition and Grad-CAM for the corrected class.

## Architecture

```mermaid
flowchart LR
    A[📷 Photo<br/>upload / camera] --> B[EXIF fix + resize 256<br/>center-crop 224]
    B --> C[ConvNeXt-Tiny or EfficientNet-B0<br/>fine-tuned on Food-101]
    C -->|softmax + flip TTA| D[Top-3 dishes<br/>+ confidence]
    C -->|gradients of top class| E[Grad-CAM overlay]
    D --> F{User confirms<br/>or corrects dish}
    F --> G[Portion<br/>S/M/L · grams · reference object]
    G --> H[USDA FNDDS table<br/>per-100 g × grams]
    H --> I[kcal · protein · carbs · fat<br/>+ macro chart]
```

| Path | What it does |
|---|---|
| `data/prepare_food101.py` | Streams `ethz/food101` from the HF Hub once, pre-resizes to 256 px, writes stratified train/val/test manifests (optionally subsets) |
| `data/build_nutrition.py` | Builds `data/nutrition.csv` from USDA FNDDS via a hand-curated class mapping ([sources & method](data/NUTRITION_SOURCES.md)) |
| `src/train.py` | Config-driven fine-tuning: AdamW, warmup + cosine, label smoothing, mixed precision (fp16 CUDA / bf16 CPU), early stopping, checkpoints, CSV + plots, optional W&B |
| `src/evaluate.py` | Top-1, top-5, macro-F1, per-class report, confusion matrix, most-confused pairs, CPU latency |
| `src/ablation.py` | Trains/evaluates several backbones on identical data → results table |
| `src/predict.py` | Single-image inference pipeline (top-k, TTA, Grad-CAM, nutrition) + CLI |
| `src/gradcam.py` | Backbone-agnostic Grad-CAM for any timm model |
| `src/nutrition.py` | Class → nutrition lookup, S/M/L presets, gram scaling |
| `src/portion.py` | Reference-object (card/coin) area-based portion estimate |
| `app/app.py` | Mobile-first Gradio app |
| `run_all.py` | One command for the whole pipeline (data → baseline → ablation → final model → evaluation → analysis → app model) |
| `notebooks/` | EDA, error analysis, Colab notebook for full-data GPU training |
| `configs/` | YAML experiment configs |
| `tests/` | Unit tests for nutrition, prediction pipeline and portion estimation |

## Data

**Images.** Datasets are registered in [`data/sources.yaml`](data/sources.yaml) and merged into one label space
(shared dishes such as pizza, samosa or Indian "burger" = Food-101 "hamburger" become one class):

| Dataset | Dishes | Images | Licence |
|---|---|---|---|
| [Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) (Bossard et al., ECCV 2014), `ethz/food101` | 101, mostly Western | 101,000 | research use |
| [Enhanced Indian Food Classification](https://huggingface.co/datasets/SohlHealth/enhanced-indian-food-classification) (SohlHealth) | 43 Indian (biryani, dosa, idli, chapati, dal makhani, chole, paneer dishes, poha, momos, gulab jamun, chai…) | 15,404 | CC-BY-4.0 |
| **Merged** (`configs/gpu/multi_convnext_tiny.yaml`) | **139** (5 shared) | 116,404 | |

Food-101's training images were intentionally left uncleaned and contain label noise. The Indian dataset is
web-scraped: some images carry watermarks, and its own test split is missing ~20 dishes, so for any class with
fewer than 20 test images a test set is held out of its training pool, so every class is evaluated (verified: no image
appears in two splits). Vietnamese and other datasets found on the Hub were left out because they state no licence.

| Split | Source | Used for |
|---|---|---|
| train | official train minus 10% (stratified, seed 42) | fitting |
| val | 10% held out of official train | early stopping / model selection |
| test | official test (250/class) | final numbers only |

Augmentations (train): RandomResizedCrop(224, scale 0.35–1), horizontal flip, RandAugment(2, 9),
ColorJitter(0.2), RandomErasing(0.1). Eval: resize 256 → center crop 224. No raw data is committed.

**Nutrition: USDA FoodData Central, FNDDS 2021–2023** (public domain). Every dish is mapped by hand to FNDDS
foods: 74 exact matches (FNDDS includes roti, idli, dosa, pakora, palak paneer, fish curry…), 20 close,
40 composite recipes (e.g. dal makhani = lentils + kidney beans + butter + cream) and 5 documented proxies.
Typical serving weights come from FNDDS portion data, or Indian-typical portions (1 katori, 2 chapatis) for new dishes.
All 5,431 FNDDS foods are also exported to `data/food_search.csv` for the app's search box. See
[data/NUTRITION_SOURCES.md](data/NUTRITION_SOURCES.md).

<p align="center"><img src="assets/nutrition_overview.png" width="760" alt="Nutrition table overview"></p>

## Multi-cuisine model and robustness

| Problem | What NutriSnap does |
|---|---|
| Food-101 is mostly Western | Adds 43 Indian dishes (139 total); new datasets plug in via `data/sources.yaml` |
| No model knows every dish | **Search any food**: 5,570 entries (all dishes + every USDA FNDDS food), and a clear *"not sure: pick or search"* message below 40% confidence |
| Real phone photos are blurry, compressed and tilted | `phone_aug`: random perspective, Gaussian blur, JPEG re-compression (q 30–90), occasional greyscale, on top of RandAugment / ColorJitter / RandomErasing |
| Some dishes have 100 photos, others 1,000 | `balanced_sampling`: sample weight ∝ 1/√(class count) |
| Raw softmax confidence is over-confident | **Temperature scaling** fitted on the validation set after every training run (and `python -m src.calibrate` for existing checkpoints); the app shows calibrated confidence and the evaluation reports ECE |

### Multi-cuisine results (139 dishes, 26,836 test images)

Trained with `python run_all.py --final-config configs/gpu/multi_convnext_tiny.yaml --steps data final evaluate analysis export summary --batch-size 16 --workers 2`
on a laptop **RTX 3050 Ti (4 GB)**: ConvNeXt-Tiny, 10 epochs × ~10.5 min, phone-photo augmentation, balanced sampling.

| Model | Dishes | Test top-1 | Test top-5 | Macro-F1 |
|---|---|---|---|---|
| ConvNeXt-Tiny, Food-101 only | 101 | 89.2% | 98.1% | 0.892 |
| **ConvNeXt-Tiny, Food-101 + Indian** (app model) | **139** | **88.8%** | **97.7%** | **0.893** |

Adding 38 Indian dishes (and the harder phone-photo augmentation) kept accuracy level while extending coverage by 38%.
The two test sets differ (the 139-dish one adds Indian test images), so this is a like-for-like *coverage* comparison,
not an identical-benchmark one. Per-class scores, the confusion matrix and calibration (ECE before/after temperature
scaling) are in [`results/multi_convnext_tiny/`](results/multi_convnext_tiny/).

A CPU smoke test of the same pipeline (12 random dishes from both datasets) showed temperature scaling cutting
expected calibration error from 0.21 to 0.09 on validation.

### More world dishes (155): Indian Foods + Central Asian Food Scenes

`configs/gpu/multi_world_convnext_tiny.yaml` adds two openly licensed datasets to the 139-dish model:

| Source | License | What it adds |
|---|---|---|
| [Indian Foods Dataset](https://huggingface.co/datasets/bharat-raghunathan/indian-foods-dataset) (4,770 photos, 15 dishes) | CC0 | new: vada pav, dabeli, malai kofta, dal tadka; more photos for biryani, chole bhature, dosa, pav bhaji, pani puri, naan… |
| [Central Asian Food Scenes](https://huggingface.co/datasets/issai/Central_Asian_Food_Scenes_Dataset) (21,306 table photos, boxes) | CC-BY-4.0 | each named dish's box is cropped into a training photo: plov, lagman, beshbarmak, samsa, borscht, cheburek, khachapuri, vareniki, syrniki, Olivier salad, shorpa, doner kebab; manti/khinkali → dumplings, shashlik → kebab, plus pizza, sushi, burgers… |

The 16 new dishes have USDA-based nutrition in `data/nutrition_mapping.csv` (single foods or recipe mixes, tested).
Training **warm-starts from the current app model** (`model.init_from`): the backbone and the 139 known dishes' classifier
rows are copied by name, so only the new dishes start from scratch; in a CPU check one short epoch already reached 94%
validation accuracy on a small sample. It is also tuned for speed on a 4 GB laptop GPU: each epoch is a fresh *balanced
random sample of 40k photos* (`train.samples_per_epoch`) instead of all ~110k, the stem and first two ConvNeXt stages stay
frozen (`train.freeze_stages`: generic edges/textures; less backward compute and less forgetting), fp16 runs in the
channels-last layout with cuDNN autotuning, and running loss/accuracy stay on the GPU (no per-step sync). Expect roughly
4-5 min per epoch, ~30 min for 6 epochs plus the one-time dataset download:

```bash
python run_all.py --final-config configs/gpu/multi_world_convnext_tiny.yaml --steps data final evaluate export --batch-size 16 --workers 2
python scripts/build_web.py && python scripts/stamp_sw.py
```

**Result (the app model now):** 6 epochs on the RTX 3050 Ti, tested on **28,739 held-out photos of 155 dishes: 88.6% top-1,
97.5% top-5, macro-F1 0.887, ECE 0.043 after temperature scaling** (`results/multi_world_convnext_tiny/`). That matches the
139-dish model (88.8% / 97.7%) while adding 16 dishes; in browser checks held-out photos of plov and lagman were recognised at
99%, and biryani and masala dosa stayed at 99%. Data: 91,310 training photos (9,279 of them dish crops from Central Asian
Food Scenes: kebab 1,559, plov 837, samsa 709 … khachapuri 64).

### v3: drinks and fruit (172 dishes)

`configs/gpu/multi_world_v3_convnext_tiny.yaml` adds **17 everyday items** the dish model could not name, cut out of the
Food Recognition 2022 phone photos already converted for the plate model (`frcitems` in `data/sources.yaml`, exporter
`export_local_seg_crops`): coffee, tea, juice or soda, milk, wine or beer, banana, orange, strawberries, grapes, kiwi,
pear, peach, pineapple, watermelon, mango, cherries, blueberries. Only classes whose source labels are clean are used:
the plate data's "apple" also holds plums and fruit salad, "bread" holds crepes and waffles and "egg" overlaps omelette,
so those were left out rather than teach the model wrong answers. Their test photos are the dataset's own validation
split, i.e. **real phone photos**, reported per class in `results/multi_world_v3_convnext_tiny/per_class.csv`. When the
model says coffee, tea, juice/soda, milk or wine/beer, the app offers the common variants (black coffee 4 kcal vs. iced
latte 97 vs. bottled iced coffee 242 per serving). Warm-started from the 155-dish model; ~35-45 min on the laptop GPU.

**Result: 88.4% top-1 / 97.4% top-5 on 29,445 test photos of 172 classes** (macro-F1 0.879,
ECE 0.053). The 155 existing dishes held their accuracy (88.5% vs 88.6%). On **706 real phone photos** of the 17 new
items, top-1 is **83.3%**: fruit is strong (kiwi 93%, grapes 93%, banana 91%, strawberries 98%, orange 90%), while drinks
in a cup or glass get confused with each other: tea → coffee 13% of the time, milk only 41% recall, juice/soda 59%. Whole
photos of milky coffee still mostly come out as *chai* (95–99% in browser checks): the two are close to identical
in a cup and the Indian data has many chai photos. So the app treats every drink answer, chai and lassi included, as a starting point:
it lists the variants with calories per serving and a one-tap "Not tea? Coffee · Milk · Juice/soda · Wine/beer" switch,
and *Learns from you* remembers the user's own cups.

### v4: Turkish dishes and everyday Asian meals from phone photos (228 classes)

`configs/gpu/multi_world_v4_convnext_tiny.yaml` adds two more openly licensed sources:

| Source | License | What it adds |
|---|---|---|
| [TurkishFoods-25](https://huggingface.co/datasets/yunusserhat/TurkishFoods-25) (11,461 photos) | Apache-2.0 | 22 new dishes: lahmacun, börek, gözleme, simit, kuru fasulye, yaprak sarma, çiğ köfte, karnıyarık, mantı → dumplings, kebap → kebab… |
| [MM-Food-100K](https://huggingface.co/datasets/Humanbased-AI/MM-Food-100K) (crowd-sourced phone photos) | OpenRAIL | 34 new dishes (noodle soup, hot pot, stir-fried noodles, meat/shrimp/vegetable stir-fries, fried chicken, braised pork, steamed/fried/grilled fish, steamed buns, egg tart, mapo tofu, boiled eggs, apple, lychee, congee…) |

MM-Food's dish names are AI-written and human-reviewed, so only frequent, unambiguous names are used, merged into one
label each (e.g. *apple* + *apples*, nine stir-fry wordings → *meat stir-fry*); vague ones ("mixed asian cuisine",
"meat stew", "birthday cake") are skipped, 100 photos per new dish (its photos are full-size, ~1.45 MB each, so this keeps
the download near 5 GB; no extra photos for already-known dishes), and identical photos listed under several URLs are
removed (10 of 40 egg-tart photos in a sample were duplicates), so none leak into the test split. Durian and mangosteen
were left out: USDA has no nutrition for them. All 56 new dishes have USDA-based nutrition (single foods or recipe
mixes), tested. Warm-started from the 172-class model.

**Result (the app model now): 87.5% top-1 / 96.9% top-5 on 31,570 test photos of 228 classes** (macro-F1 0.853,
ECE 0.056), 6 epochs in 30.5 min on the RTX 3050 Ti. The 172 existing classes held their accuracy (88.0% vs 88.4% in v3).
The 56 new dishes average **80.2%** recall: the 22 Turkish dishes **87.9%** (best: hünkâr beğendi 96%, içli köfte
94%, yaprak sarma 93%, simit 93%, lahmacun 91%) and the 34 MM-Food dishes **72.6%** on messy crowd-sourced phone photos,
with only ~90 training photos each. Distinctive ones are strong (corn on the cob 96%, egg tart 96%, boiled eggs 96%,
tomato-egg stir-fry 93%, lychee 92%, mapo tofu 89%); look-alike groups are weak (fruit salad 34%, fried chicken 41%,
vegetable soup 42%, congee 50%, meat stir-fry 51%, fried fish 53%), since soups, stir-fries and fried dishes look alike from
above. The most-confused pairs are still Food-101's near twins (steak ↔ filet mignon, chocolate mousse ↔ cake). Per-class
numbers: `results/multi_world_v4_convnext_tiny/per_class.csv`.

### v5: hundreds of world dishes from Wikimedia Commons

No openly licensed dataset has 1,000+ dish classes: Food2K (2,000 dishes) and ISIA Food-500 are research-only, and
MM-Food-100K has only ~300 dish names with 50+ photos. But most of the ~5,500 Wikidata world dishes the app already
knows (for *Identify anything*) link to a **Wikimedia Commons** photo category, and Commons photos are freely licensed
(CC BY / CC BY-SA / public domain, per file). `scripts/build_commons_dishes.py` turns them into training data:

1. **cats**: each dish's Commons category (Wikidata property P373; if Wikidata is busy, a name check on Commons that
   only accepts a category Commons links to that very dish);
2. **files**: up to 260 files per dish, plus files one sub-category down unless that sub-category is another dish;
3. **manifest** (`data/commons_dishes.csv.gz`): JPEG photos only, at least 300 px, no logos/menus/drawings/packaging by
   file name, no photo filed under two dishes, a stable 10% test split. A dish with **40+ usable photos** becomes the
   class `wd_<QID>` (up to 150 photos); dishes the model already knows by name get up to 80 extra photos. Dishes whose
   borrowed nutrition is clearly wrong (calories that don't match the macros, e.g. a dish whose nearest food was rum)
   are left out. *Halal snack pack*, asked for by a user, is kept with its ~15 photos.

Only small thumbnails (330 px, ~30 KB) are downloaded, a few at a time, waiting whenever Wikimedia asks. The new
classes use the world dishes' **approximate** nutrition (borrowed from the most similar food, or a hand-checked recipe
in `RECIPES` of `scripts/build_world_dishes.py`), and the app says so under the result. Commons photos are more varied
than phone photos (restaurant shots, markets, home cooking), so expect lower accuracy on these classes than on Food-101:
the honest per-class numbers will be in `results/multi_world_v5_convnext_tiny/per_class.csv`.

```bash
python run_all.py --final-config configs/gpu/multi_world_v5_convnext_tiny.yaml --steps data final evaluate export --batch-size 16 --workers 2
```

**Result.** 2,131 dishes had a Commons category; 245 had 40+ usable photos and became classes (473 in all).
On 38,273 test photos: **79.6% top-1 / 91.0% top-5** (macro-F1 0.662, ECE 0.051), 10 epochs in ~95 min.
That headline mixes two very different groups, so per group:

| | v4 (228 classes) | v5 alone | **app: v5 + v4 helper** |
|---|---|---|---|
| The 228 earlier dishes (30,161 shared test photos) | 87.6% | 86.1% | **87.4%** |
| The new Commons dishes (~6,500 photos) | n/a | 52% | ~52% |

Two things went wrong and were fixed in the app without retraining:

- **Duplicates.** Some "new" dishes were old ones under another name (*fries* / French Fries, *onion ring*, *carbonara*,
  *burger*, *Panipuri*, *chow mein*) or varieties an old class already covers (Margherita, pepperoni, Hawaiian pizza;
  chicken, mutton, Hyderabadi biryani; mala hot pot…). They split the votes. `data/class_merges.yaml` folds 28 of them
  into their parent dish (the app adds their probabilities) and drops one non-dish (*list of apple dishes*), leaving
  **444 distinct dishes** (428 once v6's clean-up list also hides 16 vague groups); the next photo list gives their photos to the parent class.
- **The 228 earlier dishes lost ~2 points** to the 245 look-alike newcomers. The app therefore also runs the v4 model
  as a **helper**: v5 decides how likely the photo is one of the dishes both models know, and inside that share the
  two models get an equal say (`combineProbs` in `docs/app.js`). That brings those dishes back to v4's accuracy while
  keeping the new ones, for a second 34 MB download and ~2x the time per photo (~0.7 s → ~1.4 s in desktop Chrome).

The new dishes are uneven: median 52% top-1, 55 of them at 70%+ (dangmyeon 96%, phat kaphrao 94%, ensaymada 94%,
unadon 89%, champon 88%), 109 below 50%, mostly vague Commons categories (*Doces do Brasil* 3%, *tartlet* 17%) or
regional variants of a known dish. *Halal snack pack* did not make it: Commons has fewer than 10 usable photos of it.
Per-class numbers: `results/multi_world_v5_convnext_tiny/per_class.csv`.

### v6: v5 cleaned up, plus your own photos

`configs/gpu/multi_world_v6_convnext_tiny.yaml` retrains on the same photos (nothing new to download) with the fixes
learned from v5 applied at the source, in `data/class_merges.yaml`:

- the 28 duplicate classes train **as their parent dish** (their Commons photos become extra photos of French Fries, Pizza,
  Biryani…);
- **17 classes are left out**: vague Commons groups (*Doces do Brasil*, *street food in South Korea*, *Thirteen desserts*,
  *tartlet*…) and ones v5 almost never got right (recall or precision under 25%). The live v5 app already hides them,
  so it names 428 distinct dishes;
- **your own photos**: `data/my_photos/<dish name>/*.jpg` (any dish the app has nutrition for, e.g. *Halal snack pack*,
  which Commons barely has). 15+ photos per dish, every 5th kept for testing; never committed (`.gitignore`). See
  `data/my_photos/README.md`;
- v6 warm-starts from v5, so it **keeps v5's train/test split for every photo v5 had** (`keep_splits_from`): otherwise
  merging classes would reshuffle held-out photos and v6 could be tested on photos v5 trained on.

```bash
python run_all.py --final-config configs/gpu/multi_world_v6_convnext_tiny.yaml --steps data final evaluate export --batch-size 16 --workers 4
```

## In-browser version (free, on-device)

The live demo is a static site in [`docs/`](docs/) (GitHub Pages) that runs the 139-dish model **inside the visitor's browser**
with [ONNX Runtime Web](https://onnxruntime.ai/): no server, no GPU, no cost, and photos are never uploaded.

| Model file | Size | Test top-1 (2,000-image sample) | Top-5 | CPU time / image |
|---|---|---|---|---|
| PyTorch → ONNX fp32 | 112 MB | 88.8% | 97.9% | 43 ms |
| **ONNX, int8 weights (dynamic quantization of MatMul/Gemm)** | **34 MB** | **89.0%** | **97.8%** | **25 ms** |

The quantized model agrees with fp32 on 99% of images, so quantization is free here. In the browser (single-threaded
WebAssembly, flip test-time augmentation, calibrated softmax) the page reproduced the Python predictions on all 9
example photos (confidence within 0.5 points) at ~1 s per photo. The page has camera input, top-3, the
"not sure" warning, dish correction, portion presets/grams, macro breakdown and the 5,570-food search. Grad-CAM stays in the
Gradio app (`python app/app.py`).

### Identify anything: open-vocabulary recognition (any cuisine, shakes, drinks)

The 139-dish classifier can't know every dish, so the page has a second, **open-vocabulary** recogniser: a CLIP image
encoder ([open_clip](https://github.com/mlfoundations/open_clip) ViT-B/32, DataComp-XL weights) compared against
pre-computed text embeddings of **5,139 food names**, i.e. every dish plus every USDA FNDDS food (milkshakes, smoothies, Mexican,
Asian, Puerto Rican… dishes), each linked to its nutrition. Only the image encoder runs in the browser (int8 ONNX, 96 MB,
downloaded once when the user taps **🌍 Identify anything**); the text side is built offline by `scripts/build_openvocab.py`.

| Zero-shot test (1,000–2,000 of our test photos, no training on them) | Top-1 | Top-5 |
|---|---|---|
| CLIP candidates vs. the 139 dish names: OpenAI ViT-B/32 / LAION-2B / **DataComp-XL** | 80.2% / 81.4% / **85.0%** | 95.9% / 95.4% / **96.9%** |
| DataComp-XL, int8 ONNX (as shipped), 139 names | 83.8% | 95.9% |
| DataComp-XL, int8, **all 5,139 names** (correct = same dish or its exact USDA food) | 46.0% | 72.6% |

The last row is the honest open-world number, and a lower bound (USDA lists near-duplicates such as "onion rings" vs
"fried onion rings", which count as wrong). So the app shows the **top-5 as suggestions to tap**, not an automatic answer,
and keeps the trained classifier (88.8% on its 139 dishes) as the first opinion. In the browser it reproduced the Python
results on 9/9 examples (~1.5 s per photo after loading). There is no licensed test set of shakes/drinks photos, so
accuracy on those categories is not measured.

### World dishes: 10,621 foods from a photo

`scripts/build_world_dishes.py` adds **5,482 dishes from [Wikidata](https://www.wikidata.org)** (CC0) to the open-vocabulary
list, each with its cuisine (19 regions: 1,176 Indian & South Asian, 735 Southeast Asian, 414 Italian & Mediterranean,
315 African…). CLIP prompts include the Wikidata description ("a photo of bún chả, Vietnamese dish of grilled pork and
noodles"). Wikidata has no nutrition, so each dish borrows the values of the most similar food in our table (by text
similarity of name + description); the app labels these **approximate**, flags weak links (similarity < 0.70, ~¼ of dishes)
and links to the Wikidata entry. Spot checks: rogan josh → beef curry, aish baladi → pita, red beans and rice → beans and
rice are good; some are poor (a Bengali sweet linked to a sausage), hence the flag. A **cuisine filter** narrows the
search. A photo-based accuracy test across thousands of world dishes was planned with Wikimedia Commons images, but
Wikimedia rejects bulk thumbnail downloads (HTTP 429, robot policy), so it was not run.

### Calories for food that is in no dataset: estimated straight from the photo

The table lookup (dish name → per-100 g values × typical serving) fails on food it doesn't know, and real portions differ
from "typical servings". So the app also predicts **kcal and macros directly from the photo**: a linear head plus a
nearest-neighbour vote over the CLIP embeddings of **29,998 real meal photos** from
[MM-Food-100K](https://huggingface.co/datasets/Humanbased-AI/MM-Food-100K) (OpenRAIL; ~99% phone photos, 8,370 dish names).

Test: **5,920 photos of 1,650 dish names that never appear in training** (20% of dish names held out).

| Method | Median error | Mean error | Within ±25% | Within ±50% |
|---|---|---|---|---|
| Constant (training median) | 41.7% | 191 kcal | 35% | 75% |
| Name → USDA table × typical serving (previous approach) | 55.9% | 260 kcal | 17% | 41% |
| Linear head on CLIP embedding | 19.2% | 103 kcal | 61% | 88% |
| **Linear head + 10 most similar real meals (shipped)** | **16.7%** | **92 kcal** | **67%** | **90%** |

Macro error (mean): protein 6.4 g, carbs 13.4 g, fat 5.3 g. Scaling the training set from 4.8k to 24k photos moved the
linear head only from 19.8% to 19.2% (it has saturated); the nearest-neighbour vote is what helped.

**Read these numbers carefully:** MM-Food-100K's nutrition labels were produced by GPT-4o / Qwen and then reviewed by crowd
annotators (dataset card), so "error" means *disagreement with reviewed AI estimates*, not with weighed food.
**Robustness:** single-image estimates moved ~10% just by changing the resize interpolation; training on 4 views per photo
(bicubic, mirrored, bilinear, cropped) and averaging original + mirror at prediction time fixed the browser/Python
mismatch (now within 2% on the examples). In the app, "📸 Calories estimated from the photo" shows kcal, macros and
"looks similar to: …" (dish names of the closest real meals), and **Set portion from photo** rescales the chosen dish to
match. The deployed head is refit on all 29,998 photos; the metrics above are from the held-out experiment
(`scripts/calorie_model.py`, `results/calorie_model.json`).

### Whole plate: every food on the plate (YOLO26 segmentation)

Real meals are rarely one dish. **"Split the plate"** runs an [Ultralytics YOLO26](https://docs.ultralytics.com) instance
segmentation model, trained on [FoodSeg103](https://xiongweiwu.github.io/foodseg103.html) (7,118 photos with pixel masks
for 103 foods and ingredients from many cuisines: rice, noodles, bread, egg, steak, tofu, broccoli, sauces…), in the browser:

1. **Segment**: the photo is letterboxed to 640 px; YOLO returns boxes, class scores and 32 mask coefficients per candidate;
   JavaScript does the NMS and builds each mask from the 32 prototypes (`docs/plate.js`).
2. **Portion**: each food's share of the photo × a per-food thickness factor (soup/drinks 2.5, dense mains 1.2, leafy
   greens 0.4…) × 800 g gives a rough weight, capped at ~600 kcal per food. Overlapping masks count each pixel once.
   **This is a rough guess with no depth or scale; every gram value is editable.**
3. **Nutrition**: each of the 103 classes is mapped to a USDA FNDDS food (CLIP text matching + 27 hand corrections,
   `scripts/build_plate_nutrition.py` → `docs/model/plate_foods.json`); the page shows an outlined photo, one editable row per
   food and the whole-plate total. Tapping a food opens its full nutrition card.

Train it on your GPU (dataset ~1.2 GB; ~5 h for `yolo26s-seg` on a 4 GB RTX 3050 Ti; `--resume` continues a stopped run):

```bash
python scripts/prepare_foodseg.py          # FoodSeg103 masks -> YOLO polygons (data/cache/foodseg103)
python scripts/train_plate.py              # trains, validates (box/mask mAP), exports docs/model/plate_seg.onnx + plate_meta.json
python scripts/stamp_sw.py                 # tell installed apps to fetch the new model
```

**Results, first model** (`yolo26s-seg`, 60 epochs at 640 px on an RTX 3050 Ti 4 GB, ~5 h; FoodSeg103 validation split,
2,135 photos, 11,781 food regions): **mask mAP50 0.368, mask mAP50-95 0.292** (box mAP50 0.368). It was then fine-tuned on
real phone photos (below). FoodSeg103 is hard: 103 fine-grained,
often mixed ingredients. In practice large, distinct foods (rice, bread, meat, shrimp, broccoli, fries) are found reliably
and small or blended ones (sauces, garnish, mixed stir-fries) are often missed or confused. The exported ONNX is 42 MB and
runs in ~2 s per photo in the browser (single-threaded WebAssembly on a laptop CPU).

**More data: Food Recognition 2022.** To make the plate model work better on everyday phone photos, it can be fine-tuned on
[Food Recognition 2022](https://datasetninja.com/food-recognition) (MyFoodRepo: tens of thousands of real smartphone meal photos with a polygon
per item; CC0 on Dataset Ninja, CC-BY-4.0 originally, [paper](https://www.frontiersin.org/journals/nutrition/articles/10.3389/fnut.2022.875143/pdf)).
Its 498 classes are mapped onto the app's 103 by ordered keyword rules (`scripts/foodrec_map.py`, unit-tested; water and
ice are left as background), so the app and its nutrition table stay the same. Training starts from the FoodSeg103 model,
so it needs far fewer epochs, and `--hours` fits the schedule into a time budget:

```bash
python scripts/prepare_foodrec.py              # download + convert (once)
python scripts/train_plate.py --mix --hours 8  # fine-tune on both datasets
```

The new model is scored on FoodSeg103 val (comparable with the first model) **and** on Food Recognition's own val set of
phone photos, next to the old model's score. It is exported for the app only if it beats the old model on the phone photos.

**Result (the model now in the app):** 11 epochs on 41,894 photos (36,911 Food Recognition + 4,983 FoodSeg103), ~6 h on the
RTX 3050 Ti, starting from the FoodSeg103 model:

| Mask mAP50 | FoodSeg103-only model | + Food Recognition 2022 |
|---|---|---|
| Real phone photos (Food Recognition val, 923 photos) | 0.158 | **0.375** |
| FoodSeg103 val (2,135 photos) | **0.368** | 0.326 |

On everyday phone photos it is 2.4× better; on FoodSeg103's own photos it lost a little, the usual trade-off when a model is
tuned toward a new photo style. The phone-photo test set comes from the same app as the new training data (same photo
style and labelling habits), which flatters the new model somewhat. In browser checks, separate foods on a plate are found
well (chicken, rice, bread, potato, asparagus, tomato); mixed bowls and small items are still often missed or low-confidence.

**Mixed dishes.** FoodSeg103 labels *ingredients*, so a biryani comes out as "rice + cucumber" and chole as "bread + shrimp".
The dish classifier (139 dishes, calibrated) fills that gap: it already labels the whole photo, and after *Split the plate* it
also checks each outlined area. The app offers **"Count as one dish"** only with evidence beyond the whole-photo guess: two or
more areas look like that dish (≥ 70%), the area that does covers most of the food, or nothing separate was found (then the
dish's typical serving is used). On held-out photos it offered Biryani, Chole Bhature, Masala Dosa and Pad Thai (96–97%) and
stayed quiet on plates of separate foods (chicken dinner, shrimp with vegetables). Single areas also get a one-tap
"Looks like …" suggestion. When the dish model has no confident answer (≥ 75% is required), **🌍 Match the whole dish** sends
the area covered by the outlined foods to the open-vocabulary matcher (10k+ USDA foods and Wikidata world dishes, honouring
the cuisine filter) and offers the top 3 as one-tap whole dishes; e.g. a meatball, rice and tomato-sauce bowl matched
"Sausage and rice with tomato-based sauce". It runs automatically only when no separate foods were found and the matcher
is already downloaded, so there is no surprise 96 MB download.

**Drinks.** The dish classifier has no coffee, tea or juice classes, so a drink comes out as its nearest dish (every
coffee photo tested came out as "chai 99%"). The plate model does know coffee, tea, juice, milk, milkshake and wine: when
a drink covers most of the photo it offers the common variants with calories per serving (black coffee 4 kcal vs. latte
155, iced mocha 186, bottled iced coffee 242). A chai or lassi result points to *Split the plate*, or runs it straight away
if that model is already downloaded. On 6 held-out Food Recognition photos the drink was named correctly every time
(tea 92%, coffee 55-90%, orange juice 67%).

The section appears on the site only once `docs/model/plate_meta.json` exists and is not a `--smoke` test model.

### My day: calorie target and food log

The **📊 My day** tab turns the app into a calorie-deficit tracker:

- **Daily target.** Enter sex, age, height, weight, activity level and goal (kg·cm or lb·ft; US English browsers start in
  lb·ft). Resting energy uses the **Mifflin-St Jeor** equation (the one dietitians default to), × an activity factor
  (1.2–1.9) = maintenance calories. The goal sets the deficit: 0.25 / 0.5 / 0.75 kg a week ≈ 275 / 550 / 825 kcal a day
  (7,700 kcal per kg of fat). It also shows BMI, a protein aim (1.6 g/kg while losing, at a BMI-25 reference weight
  for higher BMIs) and the date the optional goal weight would be reached.
- **Safety limits.** No deficit for under-18s or when BMI is already under 18.5 (target = maintenance, with a message
  to see a doctor). Targets never go below 1,200 kcal (women / unspecified) or 1,500 kcal (men), and the slower
  resulting rate is shown. It warns if the goal weight would be underweight. Not for pregnancy, breastfeeding, eating
  disorders or medical diets.
- **Food log.** **➕ Add to today** on any food, product or search result, and **Add whole plate to today** after
  *Split the plate*. The ring shows kcal left (or over); there are protein/carb/fat totals, a 7-day bar chart against
  the target, and delete/clear.
- **🥗 Plate balance score** (after *Split the plate*): the segmented areas are grouped into vegetables & fruit, protein
  and carbs and compared with the Harvard *Healthy Eating Plate* (½ / ¼ / ¼). You get a 0–100 score and one concrete tip.
  Because it uses the measured share of each food, it needs the segmentation model; it isn't a guess from a dish name.
- **💡 What can I still eat?** From 35 everyday foods from many cuisines (eggs, Greek yogurt, dal, idli, salmon, fruit…),
  suggests portions that fit the calories left today, high-protein first while the protein aim isn't met. One tap logs them.
- **⚡ Quick add** chips for the last foods you logged, and **🔥 energy equivalents** ("≈ 42 min brisk walk") on every food
  and plate, from the user's own weight and MET values from the Compendium of Physical Activities.
- **Private by design.** Profile and log are stored only in the browser (`localStorage`, last 60 days); nothing is uploaded.

### ✍️ Type or say what you ate, and ⚖️ weight with a self-adjusting target

**Type or say it.** "2 roti, dal and a glass of lassi" becomes three foods with portions (`docs/quicklog.js`): quantities
in numbers or words ("two", "half"), units (g, ml, cup, bowl, katori, glass, slice, piece, tbsp…), sizes (small/large),
plurals, and splitting on commas, "and", "with" and "on", except for known dishes such as "mac and cheese" or "fish and
chips". Each phrase is matched against the 11k-food list with a scorer that prefers plain foods ("1 apple" → *Apple, raw*,
not apple pie), ranks baby foods and diet products last, and knows ~40 everyday words (toast, coke, black coffee, oats,
curd, roti, dal…). Countable foods use a typical piece weight (roti 40 g, idli 40 g, egg 50 g). Every match and gram value
can be changed before **Add to today**. 🎤 uses the browser's speech recognition where available.

**Weight log and measured burn.** Weigh-ins are kept on the phone and plotted with a smoothed trend line. After at least
14 days with 4 weigh-ins and 10 fully logged days (≥ 800 kcal), `weight.js` estimates the real daily energy use as
*average intake − weight trend × 7,700 kcal/kg* (least-squares slope over the last 4 weeks). If that differs from the
Mifflin-St Jeor estimate by ≥ 150 kcal it offers to use it; the safety floors still apply and "Back to the formula" undoes
it. In a browser check with 3 weeks of simulated data (1,600 kcal a day, −0.49 kg a week) it estimated 2,140 kcal/day vs the
formula's 1,980 and moved the target from 1,430 to 1,590 kcal.

### 🍳 Meals, editing and favourites

The day's log is grouped into **Breakfast, Lunch, Dinner and Snacks** (each food goes to the meal of the time it was
added; entries from before meals existed are placed the same way). **Tap a logged food** to change its amount (every
value scales with it) or move it to another meal, and to add it to **favourites** (★, at the front of Quick add; kept in
backups). **"↻ Yesterday's breakfast"** (any meal eaten yesterday and not logged yet today) copies the whole meal in one
tap.

### 📄 Read a nutrition label from a photo, and a faster start

**Label photo** (Packaged food → *Photo of the nutrition label*): for packets that aren't in Open Food Facts. The text is
read **on the phone** with [Tesseract.js](https://github.com/naptha/tesseract.js) (Apache-2.0, self-hosted in
`docs/ocr/`, ~7 MB downloaded the first time it's used; the photo is never uploaded). The image is upscaled ×2 and turned
black-and-white (Otsu threshold) and read as one block of text, which on our test labels got the most numbers right.
`parseLabel` in `docs/labelscan.js` then reads energy (kcal, or kJ ÷ 4.184), protein, carbohydrate, sugars (total, not
"added"), fat, saturated fat, fibre and sodium (mg, or salt × 400); takes the per-100 g column on Indian/EU labels and
ignores %RDA / %DV columns; converts US-style per-serving labels with the serving size; and corrects the usual OCR slips
("(g)" read as "(9)", "37g" as "379", "Og" for "0g", comma decimals). **Nothing is used unchecked**: an editable review
form shows every value, flags ones that don't add up (protein + carbs + fat vs energy, sugars above carbs, a 559 g
"serving"), and correcting a per-serving size re-converts all values from the numbers on the pack. Saved labels become
your own foods (search, logging, favourites; `nutrisnap.labels.v1`, in backups). Tests: `tests/test_labelscan.py` runs
the real parser on clean label text and on Tesseract's actual output for our test photos.

**Faster start**: the dish model now downloads at once, in parallel with the food data, and the app is ready as soon as
it's in (the helper model joins quietly later); a photo taken while it's still downloading is shown straight away and
checked automatically when ready (before, it was refused); one silent warm-up run makes the first real photo faster.
On a 20 Mbit/s connection, time to ready went from **35.4 s to 22.2 s**; later visits load from the phone's cache.

### 🍳 Standard recipes instead of borrowed nutrition

200 of the dishes the photo model knows came from Wikimedia Commons and only had nutrition *borrowed from the most
similar USDA food*, matched by text similarity. About a third were clearly wrong: *pesto pasta* was "Pesto sauce"
(580 kcal per 100 g), *çörek* and *pastırma* were "Turkish coffee" (27 kcal), *curd rice* was "Coconut chutney",
*tonkatsu* was fish tempura. `data/dish_recipes.yaml` gives **81 of them a standard recipe** built from USDA ingredients
(SR Legacy cooking staples and FNDDS foods; rice, noodles, pasta and meats taken cooked, absorbed oil for fried food,
a cooked-weight factor where baking or simmering removes water), or points them at the right USDA food. Examples, per
100 g: pesto pasta 580 → 216, çörek 27 → 342, curd rice 238 → 116, rendang 113 → 268, tonkatsu 177 → 282, gingerbread
83 → 416. The app shows the recipe under the result ("estimated from a typical recipe: pasta 200 g, pesto 30 g…").
`scripts/dish_recipes.py` applies them (calories, macros, fibre, sugars, saturated fat, sodium) and runs inside
`build_web.py`, `build_micros.py` and `build_world_dishes.py`, so a rebuild never loses them. Turkish delight was merged
into *lokum*, and two non-dish classes ("lower leg", "street food of Thailand") are hidden: **425 distinct dishes**.

### 🤔 "This might be a dish I don't know", and a second opinion

The dish model can be confidently wrong about a dish it was never trained on (a halal snack pack came out as *Nachos
94%*). Measured on **234 phone photos of 120 dishes it was never trained on** (MM-Food-100K dish names outside its
classes) and 1,000 test photos of dishes it knows:

| Check | Unknown dishes caught | Known dishes flagged |
|---|---|---|
| Low confidence only (< 40%, the old "Not sure") | 57% | 5% |
| **+ unusually low raw score** (max logit < 5th percentile on known photos; `scripts/calibrate_unknown.py`) | **65%** | 6% |
| Identify anything (CLIP) disagrees: its best match is not in the dish's name family by > 0.04 | 88% | 13% |

The first two run on every photo for free and show *"This might be a dish I don't know yet"*. The CLIP check costs a
~110 MB one-time download and ~1 s per photo, and disagrees on 13% of known dishes, so it is a **second opinion, never
an error**: tick *Double-check every photo* in ⚙️ Settings (when the app is unsure, *Identify anything* is offered right
under the answer anyway) and, when the two
disagree, the app shows "this looks more like *X*" with **Use it** / **Keep *Y*** (using it also teaches *Learns from
you*); when they agree it says so. Limits, honestly: some photos fool both models (the snack pack also looks like nachos
to CLIP, and a brownie came out as chocolate cake 98%); CLIP's own suggestion can be wrong for foods it doesn't know
either (goji berries -> pinto beans). Only training photos fix those.

### 🍽️ Your portions and how it was cooked

- **Learns your portions**: when you add a food, NutriSnap remembers the amount; next time that food is recognised it
  starts at **your usual** (median of your last 5), with *Small / Medium / Large* one tap away and "Your usual: 300 g"
  to go back.
- **How it was cooked**: *Light / Normal / Rich* for cooked food with some fat. It changes the fat (oil, ghee, butter,
  cream, cheese) by −30% / +40%, and the calories and saturated fat with it; protein and carbs stay the same. Logged as
  e.g. "Pizza (rich)", and remembered per food with your portion.
- **Your plate** (Split the plate): Small / Standard / Large scales the area-based gram guesses (×0.7 / ×1 / ×1.35).

### 🍲 My recipes

A tab for dishes you cook at home. Name the dish, set how many servings it makes, and add ingredients the way a recipe
is written: "400 g pasta", "2 tbsp olive oil", "1 medium onion", "2 cloves garlic". The card grows its own **Nutrition
Facts label per serving** as you go (calories, fat and saturated fat, sodium/salt, carbohydrate, fibre, sugars,
protein). Weigh the finished dish to log it by grams; without that, the dish is split evenly by raw weight. Saved recipes
are your own foods: first in search (tagged *my recipe*), one tap to log a serving, and usable for favourites and photo
corrections ("Learns from you"). Stored on the phone (`nutrisnap.recipes.v1`), in backups.

Ingredients: the USDA survey database the app uses for dishes (FNDDS) describes food *as eaten* and has no raw dal,
flour, semolina, salt or spices, so `scripts/build_ingredients.py` adds ~100 raw cooking staples from **USDA SR Legacy**
(`data/recipe_ingredients.csv`: friendly names and search aliases), with USDA's own kitchen measures (1 cup pigeon peas
205 g, 1 tbsp oil 13.6 g, 1 tsp salt 6 g, 1 medium onion 110 g); every other food in the app can be an ingredient too.
Each recipe keeps its own copy of the values, so it never changes behind your back.

### 💧 Water

A glass of ink in My day that fills as you drink: **+ Glass** (250 ml / 8 fl oz) or **+ Bottle** (500 ml / 16 fl oz), or tap
the row of small glasses to say how many you've had (tap the last full one to take it back). The daily goal starts at
~35 ml per kg of your weight (1.5–4 L; EFSA puts adults at ~2–2.5 L a day from drinks) and can be changed with − / +.
Each tap drops water into the glass, rings the surface and sloshes the wave; reaching the goal gets one small
celebration a day. Stored on the phone (`nutrisnap.water.v1`) and included in backups.

### 🧂 Fibre, sugars, salt and saturated fat

The result label also lists **saturated fat, sodium (with the salt equivalent), fibre and sugars**, in the order of a
printed Nutrition Facts label. `scripts/build_micros.py` takes them from the same USDA FNDDS recipes as the calories
(`docs/data/micros.json`, 11,137 foods: every dish the model knows, every USDA food, the world dishes via the food or
recipe their nutrition comes from); packaged products use their Open Food Facts values. My day adds them up against
daily guidance: **fibre 25 g or more**, **salt under 5 g** (WHO), **saturated fat under 10% of your calorie target**;
sugars are shown as a total (it includes the natural sugar in fruit and milk, so there is no single limit for it). Foods
logged before this existed have no values, and the day says how many foods the totals are based on.

### 🔥 Streaks and 📅 weekly report

*My day* shows the current logging streak (a day counts when anything is logged; today's streak holds until midnight)
and the best one, with a one-time message at 3, 7, 14, 30, 50, 100… days. **Your week** covers the last 7 full days:
days logged (vs the week before), average calories vs the target, days on target (between 80% and 105% of it) and days
over, average protein vs the protein aim, weight change from the weight log, the most-logged foods, and one tip picked by
priority (log more days → too many days over → low protein → eating far below target). Computed on the phone from the
food log, which is now kept for ~13 months.


### 📱 Built for Android phones

Checked in a real browser at Galaxy S8 (360 px) and Pixel 7 (412 px) sizes:

- **The back button / gesture works inside the app.** Tabs, Settings, packaged food, the recipe editor and the tour are
  history steps, so *back* returns to the previous screen instead of closing the app (and asks before discarding a
  recipe with unsaved ingredients); the on-screen "Back" buttons step back the same way.
- **Bottom bar** in thumb reach: Snap · Recipes · My day, with line icons, the label's heavy ink rule along its top
  edge and the selected section as an inverted block; it clears the gesture bar (safe area) and steps aside while the
  keyboard is open.
- **First screen = the camera**: a one-line headline and one sentence, then the photo area and *Take photo*. After a
  photo, the picture shrinks and the page scrolls to the answer; **Add to today stays pinned** above the bar while you
  read the label. Before any food is chosen, that card shows only search.
- **48 dp touch targets** for every control the audit measured (portion, folding rows, steppers, back links, chips,
  water glasses, log buttons, slider), label values never wrap at 360 px, pressed states instead of the grey tap flash,
  and a light vibration when something is saved.
- **Home-screen shortcuts** (long-press the installed app): *Snap a meal*, *My day*, *Scan a barcode* (`?go=`).

### 🧭 Three tabs, one answer first

The app keeps every feature but shows little at once. **📸 Snap · 🍲 Recipes · 📊 My day**, with **⚙️ Settings** in the top
bar (calorie target, double-check, learned photos, backup & privacy) and packaged food as a link under the photo
buttons that swaps the photo card for barcode scan and product search (one phone screen, "Back to photo"). After a photo you see the dish, its Nutrition Facts label, the portion and **Add to today**; other matches,
*Split the plate* and *Identify anything* sit behind **"Not right, or more than one food?"**, which opens by itself when
the app is unsure. Cooking style, fibre/salt totals and "What can I still eat?" are one-line rows that open on tap.
New users get a one-tap "Set your daily calorie target" card instead of the whole form. Measured at phone size, the
photo screen got 20% shorter and My day 43% shorter.

### ✨ Look and motion

Black ink on white paper (white on black in dark mode), borrowed from the thing people already trust for calories: the
printed **Nutrition Facts label**. The result is set as one, with heavy rules, a condensed black typeface and a large
calorie number; everything around it stays quiet. Type is **Archivo** (variable width, SIL Open Font License,
self-hosted in `docs/fonts/` so the app works offline): extra-condensed black for the label voice, normal width for text.
Colour appears only where it means something (macros, plate outlines, scores).

Motion (`docs/motion.js` + the motion block in `style.css`, no library) has **one orchestrated moment**: when a photo is
recognised, the label prints, rule by rule, while the calories count up. Everything else answers what you do: a pill
slides behind the tab or portion you pick, panels slide in from that side, a scan line sweeps the photo while the AI
looks, numbers count to their new value, log items slide in and fold away, tour cards follow your swipe, and confetti
marks streak milestones. All of it is off when the phone asks for reduced motion.

### 🧠 Learns from you (on-device personalisation)

When you correct a photo (another dish from the top 3, a search result, an *Identify anything* match, a drink variant, a
whole-dish pick), the app stores the dish model's **768-number image embedding** (int8, ~1 KB) with your answer in this
browser's storage; the photo itself is never kept and nothing is uploaded. For each new photo it compares the embedding
with your memories and, if one is close (cosine ≥ 0.8), shows *"You corrected a similar photo to …: Use it / No"*. The
closest memory wins and "No" stores the kept answer, so wrong suggestions correct themselves. *My day* shows how much it
has learned, with **Forget all**.

The embedding is a second output of the same ONNX model (identical logits, so no accuracy change and no extra compute).
The threshold was chosen on held-out photos: re-shots of the same meal (crop, rotation, lighting) score 0.77–0.99 (median
0.97) and 93% clear 0.8; pairs of different dishes never did (max 0.55). The model was never trained on coffee, so coffee and chai
embeddings sit close (median 0.72), which is why it only *suggests*: in the browser check, a coffee correction was
offered for a re-shot of the same cup but not for a real chai photo.

### Packaged foods and drinks (barcode + product search)

For anything in a package (biscuits, chips, shakes, lassi, protein drinks…) the page looks the product up in
[Open Food Facts](https://world.openfoodfacts.org), the open database of ~3 million products (data under the ODbL,
credited on the page):

- **📷 Live barcode scanning** with the phone camera: the browser's built-in `BarcodeDetector` where available
  (Chrome on Android), otherwise [zxing-wasm](https://github.com/Sec-ant/zxing-wasm) (vendored, loaded only when needed).
  Also works from a **barcode photo** or by **typing the number**.
- **Search by name** ("Amul lassi", "protein shake").
- A **full nutrition label** per portion and per 100 g / 100 ml: energy, fat, saturates, carbs, sugars, fibre, protein, salt,
  plus **Nutri-Score**, **NOVA** processing group, ingredients and allergens; drinks automatically switch to ml.

Tested end to end in Chromium with real products: typed barcode (Britannia 5050, Nutri-Score E), a barcode photo and a
**live camera stream** (fake video device showing an EAN-13; decoded and looked up in 1.8 s), and name search. Open Food Facts
rate-limits search (~10/min) and occasionally answers 503, so requests retry with backoff and then show a clear "busy" message.

Rebuild after retraining with `python scripts/build_web.py` (or `make web`); preview with `python -m http.server -d docs 8000`.

## Results

All numbers are on **held-out test images** (official Food-101 test split, never used for training or model selection).

### Development runs (CPU only, 4 cores; small subsets for fast iteration)

| Run | Classes | Train imgs | Backbone | Test top-1 | Test top-5 | Macro-F1 | CPU latency |
|---|---|---|---|---|---|---|---|
| Baseline (`configs/baseline_subset.yaml`) | 10 | 2,000 | EfficientNet-B0 | **89.6%** | 99.6% | 0.895 | 23 ms |
| + RandAugment, ColorJitter, RandomErasing, more data (`configs/ablation_effnet_b0.yaml`) | 20 | 5,000 | EfficientNet-B0 | **91.0%** | 98.8% | 0.910 | 25 ms |

<p align="center"><img src="results/baseline_subset/curves.png" width="640" alt="Baseline training curves"></p>

### Full Food-101: backbone ablation (101 classes, 68k train / 25,250 test images)

Trained with `python run_all.py` on a laptop **RTX 3050 Ti (4 GB)**: batch size 16, AMP, 6 epochs, RandAugment +
ColorJitter + RandomErasing. Same data, schedule and augmentation for both; only the backbone (and its standard
learning rate) changes.

| Backbone | Test top-1 | Test top-5 | Macro-F1 | Params | CPU latency (bs 1) | GPU train time / epoch |
|---|---|---|---|---|---|---|
| EfficientNet-B0 | 83.5% | 96.4% | 0.833 | 4.1 M | 23 ms | 4.9 min |
| **ConvNeXt-Tiny** | **89.2%** | **98.1%** | **0.892** | 27.9 M | 55 ms* | 8.5 min |

**Takeaways**
- ConvNeXt-Tiny is **+5.7 points top-1** (about 35% fewer errors) for 7× the parameters and 2.4× the CPU latency.
  At 55 ms/image it is still interactive on a free CPU Space, so it is the better app model.
- EfficientNet-B0 remains the choice for on-device or very low-latency use (4 M params, ~8 MB in fp16).
- The most-confused pairs on the full set are sensible look-alikes: steak ↔ filet mignon, chocolate mousse ↔ chocolate cake,
  pork chop ↔ filet mignon, ice cream ↔ frozen yogurt.

\* Laptop CPU timings vary a lot with power mode and background load: the same architecture measured 55 ms in the ablation run and 243 ms in the multi-cuisine run.

Raw outputs: [`results/ablation_gpu.md`](results/ablation_gpu.md), per-model folders in [`results/`](results/).

### v10: a bigger model and 41,000 new open photos (free cloud GPU)

v9 showed that training again on the same photos gains nothing (it tied v8), so v10 changes the photos and the model.
Trained on Kaggle's free GPUs (2 × T4, 4 epochs in 7.5 hours), and now the model in the app.

| Same 36,391 test photos, 407 dishes | v8 | **v10** | change |
|---|---|---|---|
| Top-1 | 85.25% | **87.24%** | **+1.99** (95% range +1.68 to +2.33) |
| Top-5 | 95.19% | **96.71%** | +1.52 |
| Macro F1 | 0.753 | **0.789** | +0.036 |
| Top-1, Food-101 photos (25,250) | 88.8% | **90.1%** | +1.3 |
| Top-1, world dishes from Commons (4,925) | 63.6% | **69.6%** | +6.0 |
| Top-1, MM-Food phone photos (921) | 71.4% | **83.5%** | +12.1 |
| Top-1, Indian dishes, 43 classes (1,527) | **92.4%** | 90.7% | -1.7 |
| Top-1, drinks and fruit (701) | **86.0%** | 84.9% | -1.1 |

MM-Food test photos were only checked for exact copies of training photos, so part of that gain could be near-identical
photos. Validation accuracy was still rising in the last epoch, so longer training may add a little more.

**In the app:** one 57 MB int8 file replaces the two 34 MB ones. On 1,620 test photos that neither model had trained on
(Food-101, Central Asian and phone photos, 45 from Commons), the app's v8 + v4 helper got 87.2%, v10 alone 89.1% and
v10 + helper 89.4%; the helper's +0.3 is within chance, so it was dropped. Time per photo is unchanged (~0.5 s on one desktop
core, both mirrored views).

- **Where v8 is weak:** 89% right on Food-101 photos but only 64% on the world dishes from Wikimedia Commons, which had
  ~70 training photos each.
- **New photos:** `scripts/build_flickr_dishes.py` searched all 100 million photos of YFCC100M (Flickr) for openly
  licensed ones (CC BY / CC BY-SA) named after exactly one of our dishes, in any language, and kept those that an AI
  description or a second food tag confirms: **41,377 photos of 349 dishes** (`data/flickr_dishes.csv.gz`, with each
  photo's owner and licence). About 50 rare dishes (rendang, jollof rice, bigos...) still get only a handful: open
  photos of them hardly exist. MM-Food phone photos go from 100 to up to 400 per dish.
- **Fair test:** the new photos only train, never test; copies of test photos are found by picture hash and left out;
  `keep_test_from` gives v10 exactly the photos v8 was tested on. `scripts/compare_models.py` says whether a
  difference is larger than chance.
- **Model and recipe:** ConvNeXt-Small (50M parameters, pretrained on ImageNet-12k) at 288 px, with mixup/cutmix and
  averaged weights (EMA), which cope better with imperfect labels. `max_hours` plans the epochs to fit a free session.

**Run it** (about 9-11 hours, free): on kaggle.com choose *Create → New Notebook → File → Import Notebook* and give it
`notebooks/train_v10_kaggle.ipynb`; set *Accelerator: GPU T4 x2* and *Internet: On*; then *Save Version → Save & Run All*.
Download `v10_results.zip` from the Output tab when it is done. The photo sets that need other websites are fetched first, so
a blocked download shows up early.

## Error analysis

Full analysis: [`notebooks/02_error_analysis.ipynb`](notebooks/02_error_analysis.ipynb) (EfficientNet-B0, 20-class run, 3,000 test images).

<p align="center"><img src="assets/confused_pairs.png" width="49%" alt="Most confused pairs"> <img src="assets/per_class_f1.png" width="49%" alt="Per-class F1"></p>

**Why it fails**
1. **Fine-grained siblings**: ramen ↔ pho, miso ↔ hot-and-sour soup, cheesecake ↔ strawberry shortcake ↔ carrot cake, beef carpaccio ↔ tartare ↔ caprese. The distinguishing cues (broth clarity, a strawberry layer, the cut of meat) are a few pixels at 224 px.
2. **Label noise and ambiguous photos**: some test "pho" bowls are indistinguishable from ramen, and a "cup_cakes" image is a plated cake slice. Food-101 deliberately contains noise.
3. **Context shortcuts**: in several confident mistakes Grad-CAM sits on a garnish, lemon wedge or plate decoration instead of the food.
4. **Lighting**: dark or coloured restaurant light removes the colour cues that separate raw beef from cooked pork.

<p align="center"><img src="assets/failure_cases.jpg" width="760" alt="Most confident mistakes with Grad-CAM for the predicted vs. true class"></p>

**What it means for the product**

| Finding | Number | Design consequence |
|---|---|---|
| Top-3 accuracy | 97.7% | show the top-3 list, one tap to correct |
| Errors with the true dish in the top-3 | 74% | most mistakes are fixable without typing |
| Accuracy when confidence < 0.4 (6% of images) | 43% vs 94% | the low-confidence warning targets the right images |
| Misclassifications within 20% of the true kcal | only 27% (median error ~120 kcal) | errors are expensive in calories, so the correction UI matters more than another +1% accuracy |

<p align="center"><img src="assets/confidence.png" width="760" alt="Confidence analysis"></p>

## Portion estimation

Three levels, from most to least reliable:

1. **Presets**: *small / medium / large* = 0.6× / 1× / 1.5× the USDA typical serving for the selected dish.
2. **Grams slider**: the user sets an exact weight (e.g. from a kitchen scale).
3. **Reference object (experimental)**: put a credit card (85.6 × 54 mm) or a US quarter (24.26 mm) next to the plate
   and shoot from above. OpenCV finds the reference (a 4-sided contour with the card's aspect ratio, or a Hough
   circle) → pixels per cm → GrabCut segments the food → area in cm² → grams via a per-dish "grams per cm²"
   factor (≈ thickness × density: deep soups 4.0, cakes 3.0, flat foods 0.9, salads 0.6, default 1.5).
   This step is tested on synthetic scenes; on real photos it's a rough estimate (no depth information).

**Measured on weighed food (Nutrition5k).** 506 overhead photos of weighed cafeteria plates (Google's Nutrition5k test
split, CC BY 4.0), run through the web app's own code (`scripts/eval_nutrition5k.js`, `scripts/score_nutrition5k.py`,
full tables in `results/nutrition5k/metrics.md`):

| calories from one photo | median error | within ±25% |
|---|---|---|
| no photo: always the median plate | 65% | 11% |
| Snap: dish model + standard serving | 63% | 18% |
| **Calories from the photo** (CLIP head + similar meals) | **49%** | **31%** |
| Split the plate (segmentation + area) | 64% | 17% (52% too low) |

Single-photo portions are hard: errors come mostly from *which* foods (a cafeteria plate of several small items), not
the area-to-grams factor, which barely helped when tuned (64% → 59–62%) and is kept as is because phone photos are
framed closer than this fixed rig. That is why every amount stays editable and the app remembers your usual portions.

## Run on your own GPU (recommended)

Tested path: an NVIDIA GPU with ≥ 6 GB VRAM (e.g. a gaming laptop), Windows or Linux, Python 3.11, ~15 GB free disk.

**1. Get the code and create an environment**

```bash
git clone https://github.com/harshskapadia/Calories-.git nutrisnap
cd nutrisnap
# Windows (PowerShell):            # Linux / macOS:
py -3.11 -m venv .venv             # python3.11 -m venv .venv
.venv\Scripts\activate             # source .venv/bin/activate
```

**2. Install PyTorch with CUDA first, then the rest**

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt nbconvert ipykernel
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"   # must print True + your GPU
```
(If it prints `False`, update the NVIDIA driver; pick the CUDA wheel matching your driver at https://pytorch.org/get-started/locally/.)

**3. Run everything with one command**

```bash
python run_all.py --quick     # optional smoke test: 1-epoch runs on small subsets (still downloads the dataset once)
python run_all.py             # the real thing
```

| Step | What happens | Rough time on a laptop RTX 3060/4060 |
|---|---|---|
| `check`, `test` | GPU check, 29 unit tests | 1 min |
| `data` | downloads Food-101 from Hugging Face (~5 GB), pre-resizes to 256 px, builds splits | 15–25 min (network-bound) |
| `baseline` | 10-class baseline | 2–3 min |
| `ablation` | EfficientNet-B0 vs ConvNeXt-Tiny on **all 101 classes, full data** → `results/ablation_gpu.md` | ~1.5–3 h |
| `final` / `evaluate` | final model (ConvNeXt-Tiny by default; reused from the ablation) on the 25,250-image test split | minutes |
| `analysis` | executes the error-analysis notebook for the final model | 2 min |
| `export` | fp16 app model → `app/model/nutrisnap.pt` | seconds |
| `summary` | `results/SUMMARY.md` | seconds |

Useful flags: `--steps data ablation` (run selected steps; finished steps are skipped on re-runs),
`--final-config configs/gpu/ablation_effnet_b0.yaml` (ship the smaller, faster EfficientNet-B0 instead of the default ConvNeXt-Tiny), `--batch-size 16`
(if you see *CUDA out of memory*), `--workers 2` (fewer DataLoader processes; use it if Windows shows error 1455 "paging file is too small").

**4. Use the app and publish your results**

```bash
python app/app.py                    # open http://localhost:7860 (not the printed 0.0.0.0 address); GRADIO_SHARE=1 gives a phone link
python -m src.predict meal.jpg --portion large --cam-out cam.jpg     # CLI
git add results app/model notebooks && git commit -m "Full Food-101 results" && git push
```

<details><summary>Individual commands (Makefile, Linux/macOS)</summary>

```bash
make setup && make test
make data CONFIG=configs/gpu/ablation_effnet_b0.yaml
make train CONFIG=configs/gpu/ablation_effnet_b0.yaml
make evaluate CKPT=checkpoints/gpu_ablation_effnet_b0/best.pt
make export-model CKPT=checkpoints/gpu_ablation_effnet_b0/best.pt
make run-app
# any config value can be overridden:
python -m src.train --config configs/full_gpu.yaml --set train.epochs=20 train.batch_size=48
```
</details>

**No GPU?** Open [`notebooks/nutrisnap_colab.ipynb`](https://colab.research.google.com/github/harshskapadia/Calories-/blob/main/notebooks/nutrisnap_colab.ipynb) in Colab (free T4): it trains on full Food-101, evaluates, and launches the app with a public link.

## Deploy

**In-browser site (free, recommended).** The site in `docs/` is served by **GitHub Pages**: repo *Settings → Pages →
Build and deployment → Source: Deploy from a branch → Branch: `main`, folder: `/docs` → Save*. It appears at
https://harshskapadia.github.io/Calories-/ a minute later and updates on every push. The same site can also go to a free Hugging Face *static* Space:

```bash
hf auth login                                                        # once: token with WRITE access
python scripts/deploy_space.py --space <your-hf-username>/nutrisnap --static
```

**Gradio app (with Grad-CAM).** `python scripts/deploy_space.py --space <your-hf-username>/nutrisnap-gradio` builds and uploads
`build/space/`. Hugging Face now requires a PRO plan for Gradio Spaces on CPU; free accounts older than 30 days can host
up to 2 ZeroGPU Spaces instead.

## Limitations

- **One dish per photo (dish model).** Food-101 is single-label, so a plate with steak *and* fries gets one label; use *Split the plate* for mixed plates. Its 103 FoodSeg classes are ingredients and simple foods, not composed dishes, and its portions come from photo area only.
- **Closed set of dishes.** A photo of a dish the model wasn't trained on is forced into the nearest known class, sometimes *confidently* (in testing, a 12-dish model called a biryani "bhindi masala" at 83%). Calibration, the "not sure" message and the search-any-food box mitigate this; they don't solve it.
- **Recipe variance.** Nutrition is a *typical US recipe*. Oil, dressing, cheese and restaurant portions can change calories by ±30–50%.
- **Portion is the biggest error source.** A single photo has no depth. Presets are population averages, and the reference-object method assumes a typical thickness.
- **Training-data bias.** Food-101 is scraped from foodspotting.com: mostly Western restaurant dishes, well-lit and photographed from a typical angle.
- **Benchmark vs. real world.** Test accuracy is measured on Food-101's test split, which shares the training images' style (restaurant photos from one website). Accuracy on your own phone photos will be lower; see *Future work*.

## Future work

- **Better plate portions**: calibrate the area→grams factor on photos with weighed portions (e.g. Nutrition5k), add depth.
- **Depth-aware portions**: monocular depth (e.g. Depth Anything) or phone LiDAR to estimate volume instead of area.
- **Larger and more diverse label space**: Food-2K, UECFood-256 or ISIA Food-500 for non-Western dishes; open-vocabulary recognition with CLIP-style models.
- **Calibration**: temperature scaling so the low-confidence threshold maps to a known error rate.
- **On-device inference**: export to ONNX or Core ML, int8 quantisation.
- **Learn from corrections**: log user corrections (opt-in) as hard examples for re-training.

## License

**AGPL-3.0** ([LICENSE](LICENSE)). The whole-plate model is trained with [Ultralytics](https://github.com/ultralytics/ultralytics)
YOLO, which is AGPL-3.0, so this project and the models exported from it are AGPL-3.0 too: if you run a modified
version as a public service you must publish its source. Datasets keep their own terms (Food-101: research use; SohlHealth:
CC-BY-4.0; FoodSeg103: Apache-2.0; MM-Food-100K: OpenRAIL; Open Food Facts: ODbL).

## Acknowledgements
Ultralytics YOLO26 (AGPL-3.0) · FoodSeg103 (Wu et al., 2021, Apache-2.0) · Food-101 (Bossard, Guillaumin & Van Gool, 2014) · Enhanced Indian Food Classification dataset (SohlHealth, CC-BY-4.0) · USDA FoodData Central · timm (Ross Wightman) · Grad-CAM (Selvaraju et al., 2017) · Gradio.

Example photos in `app/examples/` are held-out test images from Food-101 (research use) and the SohlHealth Indian dataset (CC-BY-4.0).
