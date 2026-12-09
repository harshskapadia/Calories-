# Putting NutriSnap on the Play Store

The Play Store app is a thin Android "shell" around the website: it opens https://harshskapadia.github.io/Calories-/
full-screen, with no browser bar. Updates to the website reach the Play Store app automatically; you rebuild the
shell only to change its name, icon or package.

Total cost: the one-time $25 Google fee. Everything else is free.

---

## Step 1: open the Google Play developer account (today; verification can take a few days)

1. Go to https://play.google.com/console/signup and choose **Personal** (for yourself, not a company).
2. Pay the $25 fee and verify your identity (ID document plus phone number).
3. **Developer name:** shown publicly on the store. "NutriSnap" or your name both work.
4. **Contact email:** shown publicly. A new Gmail just for the app (e.g. nutrisnap.app@gmail.com) keeps your personal one private.

Tell me when the account is verified.

## Step 2: build the Android app with PWABuilder (free, in the browser, ~10 minutes)

1. Open https://www.pwabuilder.com and enter `https://harshskapadia.github.io/Calories-/`. Press **Start**.
2. Press **Package for stores**, then **Android**, then **Generate package**. Before generating, open **Options** and set:
   - **Package ID:** `app.nutrisnap`. It can never be changed later, and it doesn't contain your username.
   - **App name:** `NutriSnap`, **Launcher name:** `NutriSnap`
   - **Signing key:** *Create new*, and fill in your name and a strong password
   - Leave the rest as it is.
3. Download the zip. Inside are:
   - `*.aab`: the file you upload to Google Play
   - `signing.keystore` and `signing-key-info.txt`: **your signing key and its passwords.** Back them up in two
     places (e.g. Google Drive plus a USB stick). Without them you can't update the app. **Never put them in the git repo.**
   - `assetlinks.json`: the proof that the website is yours (step 3)

## Step 3: prove the website is yours

Android only opens the app full-screen if `https://harshskapadia.github.io/.well-known/assetlinks.json` exists.

1. On GitHub, create a new **public** repository named exactly `harshskapadia.github.io`.
2. Send me the `assetlinks.json` from the zip by pasting its text in the chat; it has no secrets, only a fingerprint.
   I'll add it to the new repo together with the file that makes GitHub publish the `.well-known` folder.
3. After step 5, Google shows a second fingerprint (Play Console → your app → Test and release → App integrity →
   App signing key certificate → SHA-256). Send me that too; it has to be added to the same file.

## Step 4: create the app in Play Console

**Create app:** name `NutriSnap`, default language English, **App**, **Free**.

Then fill in **App content** (left menu):

| Section | Answer |
|---|---|
| Privacy policy | `https://harshskapadia.github.io/Calories-/privacy.html` |
| Ads | No ads |
| App access | All functionality available without special access |
| Content rating | Fill in the questionnaire honestly: no violence, no user chat, no gambling. Expect "Everyone". |
| Target audience | 18 and over (the app sets weight-loss targets) |
| Data safety | Most likely **No data collected or shared**: photos, log and settings never leave the phone. Barcode and product searches go straight to Open Food Facts and aren't stored by you. Read Google's questions carefully; you're the one declaring it. |
| Health apps | Tick **Nutrition and weight management**. It's a tracker, not a medical device. |
| Government app / financial features / news | No |

## Step 5: store listing (Grow users → Store presence → Main store listing)

Everything is ready in this `store` folder:

| Field | Use |
|---|---|
| App icon (512 × 512) | `docs/icons/icon-512.png` |
| Feature graphic (1024 × 500) | `store/feature-graphic.png` |
| Phone screenshots | `store/phone-1-snap.png` … `phone-5-week.png` (upload all 5, in order) |
| App name | NutriSnap: Calories from a Photo |
| Short description | below |
| Full description | below |
| Category | Health & Fitness |

**Short description** (80 characters max):

> Snap your meal, get calories and macros in a second. Private: photos stay on your phone.

**Full description:**

> Take a photo of your meal and NutriSnap tells you what it is and how many calories, protein, carbs and fat it has, in
> about a second. The AI runs on your phone, so your photos are never uploaded.
>
> WHAT YOU CAN DO
> • Snap a meal: recognises 400+ dishes from around the world, and suggests the close call when two dishes look alike
> • Identify anything: matches thousands more dishes and foods, and estimates calories straight from the photo
> • Whole plate: outlines every food on a mixed plate and adds them up
> • Scan a barcode, or photograph a nutrition label, for packaged food
> • Type or say what you ate ("two eggs and toast") and it finds each food
> • Search 10,000+ foods with nutrition from USDA FoodData Central
> • Recipes: add a dish you cook once, and every serving is worked out for you
> • My day: a daily calorie target from your age, height, weight and goal, plus macros, water, weight trend and a
>   weekly report
> • Learns from you: correct a photo once and it remembers next time
> • Works offline once loaded
>
> PRIVATE BY DESIGN
> No account, no ads, no analytics. Your food log, weight and photos are stored only on your phone. Back them up to a
> file whenever you like.
>
> FREE
> No subscription and no in-app purchases.
>
> Calorie values are estimates from typical recipes and portions; real meals vary. NutriSnap is not medical advice.
> If you are pregnant, under 18 or have a medical condition, talk to a doctor before changing your diet.

## Step 6: closed test with 12 testers for 14 days (required for new personal accounts)

1. **Test and release → Testing → Closed testing → Create track.** Upload the `.aab` from step 2.
2. Add testers by email: at least **12 people**, each with a Gmail or Google account on an Android phone.
   Friends, family and classmates all count.
3. Send them the opt-in link that Play Console gives you. Each tester must tap **Become a tester**, then install the app.
4. They must **keep it installed for 14 days in a row**. Ask them to use it a few times and send you feedback.
5. After 14 days, **Apply for production** in the Dashboard. Google asks a few questions about the test, and review
   usually takes a few days.

## Before production: one thing to decide

The dish model is partly trained on **Food-101**, whose photos are licensed for research use. For a free app with no
ads, the risk is small but not zero. If you want it gone completely, a future model can be trained without Food-101
(accuracy would drop a little). It's your call. The test can start either way.
