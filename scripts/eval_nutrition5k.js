// Portion & calorie benchmark: Nutrition5k overhead photos of weighed cafeteria plates (Google, CC BY 4.0) through the
// web app's own code in a headless browser: Snap (dish + standard serving), "Calories from the photo" (CLIP head) and
// "Split the plate" (segmentation + area). Resumable; one JSON line per plate. Score with scripts/score_nutrition5k.py.
//
//   python scripts/score_nutrition5k.py --download test        # ~200 MB into data/raw/nutrition5k (metadata + photos)
//   python -m http.server -d docs 8765                          # in another terminal
//   node scripts/eval_nutrition5k.js test                       # ~1 h on a laptop CPU (507 plates)
//   python scripts/score_nutrition5k.py
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');
const split = process.argv[2] || 'test';
const RAW = path.join(__dirname, '..', 'data', 'raw', 'nutrition5k');
const IMG = path.join(RAW, `img_${split}`);
const ids = fs.readFileSync(path.join(RAW, `${split}_ids.txt`), 'utf8').split(/\s+/).filter((id) => id && fs.existsSync(path.join(IMG, `${id}.png`)));
const OUT = path.join(__dirname, '..', 'results', 'nutrition5k', `${split}_predictions.jsonl`);
const done = new Set(fs.existsSync(OUT) ? fs.readFileSync(OUT, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l).id) : []);
(async () => {
  const b = await chromium.launch();
  // no service worker: it would answer the photo requests below from its cache
  const p = await (await b.newContext({ viewport: { width: 390, height: 844 }, serviceWorkers: 'block' })).newPage();
  p.on('pageerror', (e) => console.log('pageerror', e.message));
  await p.route('**/n5k/*.png', (r) => r.fulfill({ path: path.join(IMG, path.basename(new URL(r.request().url()).pathname)), contentType: 'image/png' }));
  await p.goto(process.env.APP_URL || 'http://localhost:8765/');
  await p.evaluate(() => localStorage.setItem('nutrisnap.tour.v1', 'done')); await p.reload();
  await p.waitForFunction(() => typeof state !== 'undefined' && state.session && state.helper, null, { timeout: 180000 });
  const clip = split === 'test'; // the CLIP estimate isn't tuned here, so the train split skips it (3x faster)
  await p.evaluate(async (clip) => { if (clip) await loadOpenVocab(); await loadPlate(); }, clip);
  for (const id of ids) {
    if (done.has(id)) continue;
    const r = await p.evaluate(async ({ id, clip }) => {
      await analyze(await (await fetch(`n5k/${id}.png`)).blob());
      const f = state.foods.get(state.key);
      const snap = { key: state.key, name: f.name, conf: state.lastTop[0][0], g: state.grams, kcal: f.kcal * state.grams / 100 };
      let photo = null;
      if (clip) { ov.est = null; await identifyAnything(); photo = ov.est ? { kcal: ov.est.kcal } : null; }
      await analyzePlate();
      const items = plate.items.map((it) => ({ name: it.food.name, g: it.grams, kcal: it.food.kcal * it.grams / 100, cov: it.coverage, thick: it.food.thick }));
      return { id, snap, photo, plate: { g: items.reduce((a, x) => a + x.g, 0), kcal: items.reduce((a, x) => a + x.kcal, 0), items } };
    }, { id, clip });
    fs.appendFileSync(OUT, JSON.stringify(r) + '\n');
  }
  console.log('done', ids.length);
  await b.close();
})();
