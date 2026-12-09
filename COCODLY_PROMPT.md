# Prompt for redesigning NutriSnap's UI

## What to give the AI tool

1. **The live app link:** https://harshskapadia.github.io/Calories-/
2. **Phone screenshots** of each screen: Snap (before and after a photo), the result card, My day, Recipes, Settings, and the "Scan or search a product" sheet.
3. **These two files** from `docs/`: `index.html` (layout) and `style.css` (all colours and styles).
   Don't send the `.js` files or `docs/model/`. The tool doesn't need them, and changing them would break the app.
4. **The prompt below**, copied in full.

---

## Prompt (copy everything below this line)

You are a world-class mobile UI/UX designer. Redesign the look and feel of my app, **NutriSnap**, so it feels bold, premium and fun, the kind of app people screenshot and show friends. Keep it simple to use.

### What the app is
NutriSnap is a free calorie tracker that runs in the phone's browser and can be installed as an app (a PWA). The user takes a photo of food. An AI model running **on the phone** (no server, photos never uploaded) names the dish and shows calories, protein, carbs and fat. The user confirms the dish, adjusts the portion, and adds it to their day. It works offline.

### Who uses it
Everyday people, mostly on cheap Android phones, often one-handed. Many have never used a calorie app. They want to log a meal in under 10 seconds.

### Screens (keep all of them; same features, new look)
1. **Snap (home):** big "take a photo" area → result card with the top guess and confidence. If unsure, it shows the top 3 and a "Close call: it could also be X" button. Then calories and macros, portion (Small / Medium / Large and grams), and an "Add to today" button. It also has "Not right?" corrections, "Identify anything", "Whole plate" (splits the plate into foods), a barcode or product scan, a typed meal, and quick add.
2. **Recipes:** my saved recipes plus "New recipe".
3. **My day:** daily calorie ring or bar against the target, macros, meals list (edit or delete), ‹ › arrows to switch days, water tracker, "Your week" bar chart (tap a day to open it), and a weight log.
4. **Settings:** calorie target, photo options, "Learned from you", backup and privacy, and delete all data.
5. Also: a first-time tour, a privacy page, light and dark mode.

### Design goals
- **A memorable visual identity.** Pick one strong direction (e.g. vibrant food-inspired gradients, playful 3D or glass cards, or bold editorial type) and use it everywhere. No generic templates.
- **Delightful motion:** a scanning or shimmer animation while the AI thinks, the result card springing in, the calorie ring filling up, a satisfying confirm when food is added. Keep animations short (150–400 ms) and respect `prefers-reduced-motion`.
- **The result screen is the hero.** Dish name, calories and confidence must be instantly readable. Give the macros a colourful visual such as chips, a ring or bars.
- **Thumb-friendly:** main actions in the bottom half of the screen, tap targets at least 48 px, a bottom tab bar.
- **Less clutter:** don't add new features, buttons or screens. Hide advanced options behind "More" where sensible.

### Hard rules (the app breaks if you ignore these)
- **Keep every element `id`, `data-*` attribute, `name`, and `role`/`aria-*` attribute exactly as they are.** The JavaScript finds elements by them. You may change classes, wrappers, order within a section, text styling and CSS freely.
- Keep it **plain HTML + CSS**: no React, Tailwind build step, or framework. CSS animations and Google Fonts are fine.
- **Accessibility, WCAG 2.2 AA:** text contrast of at least 4.5:1, visible focus rings, labels on icon buttons, and no information shown by colour alone.
- **Light and dark mode:** define colours as CSS variables on `:root` and override them in `@media (prefers-color-scheme: dark)`.
- **Fast on cheap phones:** no huge images or videos, no heavy blur on large areas, total CSS under about 80 KB.
- Must look right from 360 px wide phones to tablets, with no sideways scrolling.

### What to give me back
1. A short description of the design direction (colours, fonts, motion) and why it fits.
2. The full new `style.css`.
3. The full new `index.html`, with every id kept.
4. A list of anything you changed in the HTML structure.
