# Portion & calorie benchmark: Nutrition5k (weighed plates)

Official test split, overhead photos: 506 plates (median 228 kcal, 161 g). Truth = weighed food. Run by `scripts/eval_nutrition5k.js` through the app's own code.

## Calories (kcal)

| method | plates | mean abs error | median abs % error | within ±25% | median bias |
|---|---|---|---|---|---|
| no photo: always the median plate | 506 | 177 | 65% | 11% | -40% |
| Snap: dish model + its standard serving | 506 | 183 | 63% | 18% | +32% |
| Calories from the photo (CLIP head + similar meals) | 506 | 118 | 49% | 31% | +28% |
| Split the plate (segmentation + area) | 465 | 160 | 64% | 17% | -52% |
| geometric mean of all three | 465 | 130 | 47% | 29% | -14% |

## Weight (g)

| method | plates | mean abs error | median abs % error | within ±25% | median bias |
|---|---|---|---|---|---|
| no photo: always the median plate | 506 | 116 | 52% | 20% | -11% |
| Snap: standard serving | 506 | 113 | 53% | 24% | -1% |
| Split the plate | 465 | 116 | 51% | 17% | -47% |

## Split the plate: grams for a full photo (PLATE_K, app: 800)

Tuned on 483 train plates (best median error at K = 950), reported on the test plates:

| method | plates | mean abs error | median abs % error | within ±25% | median bias |
|---|---|---|---|---|---|
| K = 800 | 465 | 160 | 64% | 17% | -52% |
| K = 950 | 465 | 151 | 61% | 20% | -43% |
| K = 1200 | 465 | 148 | 59% | 24% | -28% |
| K = 1600 | 465 | 158 | 62% | 22% | -12% |

## Reading this

- Nutrition5k plates are small, healthy cafeteria plates, often several foods each, shot from one fixed height. Phone photos are framed closer, so a plate covers more of the photo: tuning the area factor (K) to this rig would overshoot on real phone photos. The app keeps K = 800 and its plate-size setting.
- Errors are dominated by *which* food, not *how much*: a larger K removes the bias but the median error barely moves (64% -> 59-62%).
- Best automatic estimate: Calories from the photo. Every gram value in the app stays editable, and a kitchen scale or your usual portion beats all of them.
