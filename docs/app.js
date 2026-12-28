/* NutriSnap in the browser: ONNX Runtime Web inference + USDA nutrition lookup. No data leaves the device. */
"use strict";

const $ = (id) => document.getElementById(id);
const state = { meta: null, foods: new Map(), foodList: [], session: null, key: null, preset: "medium", grams: 0, micros: {}, style: "normal", tab: "meal" };

// ---------------------------------------------------------------- your portions and cooking style
// NutriSnap remembers how much of a food you log (median of your last 5) and how you cook it, per food, on this phone.
const PORTIONS_KEY = "nutrisnap.portions.v1";
// cooking style changes the fat (oil, ghee, butter, cream, cheese): light = 30% less, rich = 40% more (restaurant-style)
const STYLES = { light: 0.7, normal: 1, rich: 1.4 };
function portionMemory() { try { return JSON.parse(localStorage.getItem(PORTIONS_KEY) || "{}") || {}; } catch { return {}; } }
function rememberPortion(key, grams, style) {
  if (!key || !(grams > 0)) return;
  const m = portionMemory(), r = m[key] || { g: [] };
  r.g = [...(r.g || []), Math.round(grams)].slice(-5);
  r.style = style;
  r.t = Date.now();
  m[key] = r;
  const keys = Object.keys(m).sort((a, b) => m[b].t - m[a].t); // keep the 300 most recent foods
  try { localStorage.setItem(PORTIONS_KEY, JSON.stringify(Object.fromEntries(keys.slice(0, 300).map((k) => [k, m[k]])))); } catch { /* storage full */ }
}
function usualPortion(key) {
  const r = portionMemory()[key];
  if (!r || !r.g || !r.g.length) return null;
  const g = [...r.g].sort((a, b) => a - b);
  return { grams: g[Math.floor(g.length / 2)], style: STYLES[r.style] ? r.style : "normal", n: g.length };
}
/** Cooking style only means something for cooked food with some fat (not fruit, drinks, packaged foods or your recipes). */
function styleAllowed(food) { return !!food && !["off", "recipe", "label"].includes(food.match) && food.f >= 2; }
/** The food as you cooked it: per-100 g values with the cooking style applied (protein and carbs stay the same). */
function effectiveFood(food) {
  if (!styleAllowed(food) || state.style === "normal") return food;
  const k = STYLES[state.style], f = food.f * k, mi = microsOf(food);
  return { ...food, f, kcal: Math.max(0, food.kcal + (f - food.f) * 9), styled: state.style,
    styleMicros: mi ? [mi[0], mi[1], mi[2] == null ? null : mi[2] * k, mi[3]] : null };
}

// ---------------------------------------------------------------- loading
async function fetchWithProgress(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const total = Number(res.headers.get("content-length")) || 0;
  if (!res.body || !total) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const out = new Uint8Array(total);
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (got + value.length > out.length) { // content-length was compressed size: fall back to growing buffer
      const chunks = [out.subarray(0, got), value];
      for (;;) { const r = await reader.read(); if (r.done) break; chunks.push(r.value); }
      const all = new Uint8Array(chunks.reduce((n, c) => n + c.length, 0));
      let o = 0; for (const c of chunks) { all.set(c, o); o += c.length; }
      return all;
    }
    out.set(value, got);
    got += value.length;
    onProgress(got / total);
  }
  return out.subarray(0, got);
}

function setStatus(text, frac = null, ready = false) {
  $("status-text").textContent = text;
  if (frac !== null) $("bar-fill").style.width = `${Math.round(frac * 100)}%`;
  $("status").classList.toggle("ready", ready);
}

async function init() {
  if (typeof WebAssembly !== "object") {
    setStatus("Sorry, this browser doesn't support WebAssembly, which the model needs.");
    return;
  }
  ort.env.wasm.wasmPaths = new URL("ort/", location.href).href; // absolute: required by the dynamic import
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

  // start the dish model download right away, alongside the food data (it's the long part of the first visit)
  const opts = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
  state.loadProgress = 0;
  const mainModel = fetchWithProgress("model/nutrisnap.int8.onnx", (f) => {
    state.loadProgress = f;
    setStatus(state.pendingBlob ? `Got your photo. I'll check it as soon as the model is ready (${Math.round(f * 100)}%)…`
      : `Downloading the model… ${Math.round(f * 100)}% (57 MB, once; then it's on your phone)`, f);
  });
  const [meta, foods] = await Promise.all([
    fetch("model/meta.json").then((r) => r.json()),
    fetch("data/foods.json").then((r) => r.json()),
  ]);
  // fibre, sugars, saturated fat, sodium per 100 g (scripts/build_micros.py); the label shows "–" until it arrives
  fetch("data/micros.json").then((r) => r.json()).then((m) => { state.micros = m.per100g; render(); if (typeof renderToday === "function") renderToday(); })
    .catch(() => {});
  state.meta = meta;
  prepareMeta(meta);
  if ($("dish-count")) $("dish-count").textContent = dishCount().toLocaleString("en-US");
  for (const [key, name, kcal, p, c, f, serving, match, source] of foods) {
    const item = { key, name, kcal, p, c, f, serving, match, source, lower: name.toLowerCase() };
    state.foods.set(key, item);
    state.foodList.push(item);
  }
  if (typeof registerRecipes === "function") registerRecipes(); // your own dishes join search and logging
  if (typeof registerLabels === "function") registerLabels(); // and the package labels you photographed
  buildDishSelect();
  $("nutrition").hidden = false;

  // ready as soon as the main model is in; the helper model (it double-checks dishes both know) follows quietly
  setStatus("Downloading the model… (57 MB, once; then it's on your phone)", state.loadProgress);
  state.session = await ort.InferenceSession.create(await mainModel, opts);
  state.helper = null;
  setStatus(`Ready: ${dishCount()} dishes, running on this device.`, 1, true);
  warmUp(); // one silent run, so the first real photo isn't slowed by one-time setup
  if (state.pendingBlob) { const b = state.pendingBlob; state.pendingBlob = null; analyze(b); }
  if (meta.helper) {
    fetch(`model/${meta.helper.file}`).then((r) => r.arrayBuffer()).then((buf) => ort.InferenceSession.create(new Uint8Array(buf), opts))
      .then((h) => { state.helper = h; }).catch(() => { /* offline or low memory: the main model works alone */ });
  }
}

async function warmUp() {
  try {
    const S = state.meta.img_size;
    await state.session.run({ image: new ort.Tensor("float32", new Float32Array(2 * 3 * S * S), [2, 3, S, S]) });
  } catch { /* not needed for correctness */ }
}

/** Index tables for merged/dropped classes and the helper model (see data/class_merges.yaml, scripts/build_web.py). */
function prepareMeta(m) {
  const idx = new Map(m.classes.map((k, i) => [k, i]));
  m.mergeIdx = Object.entries(m.merge || {}).filter(([a, b]) => idx.has(a) && idx.has(b)).map(([a, b]) => [idx.get(a), idx.get(b)]);
  m.dropIdx = (m.drop || []).filter((k) => idx.has(k)).map((k) => idx.get(k));
  // a helper dish the main model merged away (v9: filet mignon) counts for its parent (steak)
  if (m.helper) m.helper.idx = m.helper.classes.map((k) => idx.get(k) ?? idx.get((m.helper.parent || {})[k]));
}

/** Distinct dishes the model can name (merged duplicates and dropped classes don't count). */
function dishCount() {
  const m = state.meta;
  return m.classes.length - m.mergeIdx.length - m.dropIdx.length;
}

/** Final dish probabilities: drop non-dishes, fold duplicate classes into their parent dish, and let the helper model
    re-rank the dishes both models know (it gets half the say inside the probability the main model gives them). */
function combineProbs(p, helperProbs) {
  const m = state.meta, out = Float64Array.from(p);
  for (const k of m.dropIdx) out[k] = 0;
  if (helperProbs && m.helper) {
    const hp = new Map(); // main-model dish -> helper probability (two helper dishes can share one parent)
    m.helper.idx.forEach((j, i) => { if (j !== undefined) hp.set(j, (hp.get(j) || 0) + helperProbs[i]); });
    let mass = 0;
    for (const j of hp.keys()) mass += out[j];
    for (const [j, q] of hp) out[j] = 0.5 * out[j] + 0.5 * mass * q;
  }
  // after the helper, which also knows some merged dishes (Food-101's filet mignon, beignets): fold them into the parent
  for (const [a, b] of m.mergeIdx) { out[b] += out[a]; out[a] = 0; }
  const s = out.reduce((a, b) => a + b, 0) || 1;
  return Array.from(out, (v) => v / s);
}

// ---------------------------------------------------------------- preprocessing (matches the PyTorch eval transform)
async function toTensor(blob, opts = {}) {
  const { size: S, resize: R, mean, std, flip } = { size: state.meta.img_size, resize: state.meta.resize,
    mean: state.meta.mean, std: state.meta.std, flip: true, ...opts };
  const bmp = await createImageBitmap(blob, { imageOrientation: "from-image" }); // honour phone EXIF rotation
  // "Resize short side to R, then center-crop S x S" == draw the centred (S/scale)^2 square of the original into S x S
  const scale = R / Math.min(bmp.width, bmp.height);
  const crop = S / scale;
  const sx = (bmp.width - crop) / 2, sy = (bmp.height - crop) / 2;
  const canvas = typeof OffscreenCanvas !== "undefined"
    ? new OffscreenCanvas(S, S)
    : Object.assign(document.createElement("canvas"), { width: S, height: S });
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bmp, sx, sy, crop, crop, 0, 0, S, S);
  bmp.close?.();
  const { data } = ctx.getImageData(0, 0, S, S);
  const n = S * S;
  const B = flip ? 2 : 1;
  const out = new Float32Array(B * 3 * n); // batch of 2 = original + horizontal flip (test-time augmentation)
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const i = (y * S + x) * 4;
      const o = y * S + x, of = y * S + (S - 1 - x);
      for (let ch = 0; ch < 3; ch++) {
        const v = (data[i + ch] / 255 - mean[ch]) / std[ch];
        out[ch * n + o] = v;
        if (flip) out[3 * n + ch * n + of] = v;
      }
    }
  }
  return new ort.Tensor("float32", out, [B, 3, S, S]);
}

function softmax(logits, T) {
  const m = Math.max(...logits.map((v) => v / T));
  const e = logits.map((v) => Math.exp(v / T - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

// ---------------------------------------------------------------- inference
async function analyze(blob) {
  if (!state.session) {
    // still downloading: show the photo now and check it the moment the model is ready
    state.pendingBlob = blob;
    state.lastBlob = blob;
    $("preview").src = URL.createObjectURL(blob);
    $("preview").hidden = false;
    $("photo-clear").hidden = false;
    $("drop-hint").hidden = true;
    setStatus(`Got your photo. I'll check it as soon as the model is ready (${Math.round((state.loadProgress || 0) * 100)}%)…`, state.loadProgress || 0);
    return;
  }
  state.lastBlob = blob;
  $("ov-results").hidden = true;
  $("photo-est").hidden = true;
  if ($("plate-view")) { $("plate-view").hidden = true; $("plate-status").textContent = ""; }
  $("preview").src = URL.createObjectURL(blob);
  $("preview").hidden = false;
  $("photo-clear").hidden = false;
  $("drop-hint").hidden = true;
  setStatus("Looking at your meal…", 1);
  const t0 = performance.now();
  const input = await toTensor(blob);
  const out = await state.session.run({ image: input });
  const { logits } = out;
  state.lastEmb = null;
  if (out.embedding) { // image fingerprint (original + mirrored, averaged, unit length) for "Learns from you"
    const E = out.embedding.data, D = E.length / 2, v = new Float32Array(D);
    let n = 0;
    for (let d = 0; d < D; d++) { v[d] = (E[d] + E[D + d]) / 2; n += v[d] * v[d]; }
    n = Math.sqrt(n) || 1;
    for (let d = 0; d < D; d++) v[d] /= n;
    state.lastEmb = v;
  }
  const C = state.meta.classes.length, L = logits.data;
  const avg = Array.from({ length: C }, (_, k) => (L[k] + L[C + k]) / 2);
  let helperProbs = null;
  if (state.helper) {
    const h = state.meta.helper;
    // the helper keeps its own input size (v4: 224 px) when the main model runs at another (v8: 288 px)
    const hin = (h.img_size || 224) === state.meta.img_size ? input
      : await toTensor(blob, { size: h.img_size || 224, resize: h.resize || 256 });
    const H = h.classes.length, HL = (await state.helper.run({ image: hin })).logits.data;
    helperProbs = softmax(Array.from({ length: H }, (_, k) => (HL[k] + HL[H + k]) / 2), state.meta.helper.temperature);
  }
  const probs = combineProbs(softmax(avg, state.meta.temperature), helperProbs);
  // "might be a dish I don't know": the main model's strongest raw score is unusually low for a dish it knows
  // (threshold = the 5th percentile on known test photos; scripts/calibrate_unknown.py). The low-confidence rule below
  // covers the rest. With v5 they flagged ~65% of photos of unknown dishes and ~6% of known ones.
  const maxLogit = Math.max(...avg);
  state.unknownish = !!(state.meta.ood && maxLogit < state.meta.ood.max_logit);
  const top = probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, 3);
  const ms = Math.round(performance.now() - t0);
  setStatus(`Ready: ${dishCount()} dishes, running on this device.`, 1, true);
  state.lastTop = top;
  $("drop").classList.add("has-photo");
  requestAnimationFrame(() => { // phones: the answer, not the photo, is what you came for
    const r = $("results").getBoundingClientRect();
    if (r.top > innerHeight * 0.55) $("results").scrollIntoView({ behavior: "smooth", block: "start" });
  }); // used by "Split the plate" to spot a single mixed dish
  renderTop3(top, ms);
  selectFood(state.meta.classes[top[0][1]]);
  if (typeof onDishResult === "function") onDishResult(state.meta.classes[top[0][1]]);
  if (typeof learnSuggest === "function") learnSuggest(state.meta.classes[top[0][1]]);
  state.lastTopKey = state.meta.classes[top[0][1]];
  if (typeof maybeSecondOpinion === "function") {
    maybeSecondOpinion(blob, state.lastTopKey, top[0][0] < state.meta.low_confidence || state.unknownish);
  }
}

function renderTop3(top, ms) {
  const list = $("top3");
  list.innerHTML = "";
  for (const [p, i] of top) {
    const li = document.createElement("li");
    const b = document.createElement("button");
    b.textContent = state.meta.display_names[i];
    b.title = "Use this dish";
    b.addEventListener("click", () => {
      selectFood(state.meta.classes[i]);
      if (typeof learnRemember === "function") learnRemember(state.meta.classes[i]);
    });
    const pct = document.createElement("span");
    pct.className = "pct";
    pct.textContent = `${(p * 100).toFixed(p < 0.1 ? 1 : 0)}%`;
    const track = document.createElement("div");
    track.className = "track";
    track.innerHTML = `<div class="fill" style="width:${(p * 100).toFixed(1)}%"></div>`;
    li.append(b, pct, track);
    list.append(li);
  }
  const best = top[0][0];
  const warn = $("warn");
  const unsure = best < state.meta.low_confidence;
  warn.hidden = !unsure && !state.unknownish;
  setMore(!warn.hidden); // unsure: show other matches and tools right away
  warn.innerHTML = unsure
    ? `🤔 <b>Not sure</b> (best guess ${(best * 100).toFixed(0)}%). This may be a dish I wasn't trained on. ` +
      `Try <b>🌍 Identify anything</b> below, tap the right dish, or <b>search any food</b>.`
    : `🤔 <b>This might be a dish I don't know yet.</b> It looks most like ${escapeHtml(state.meta.display_names[top[0][1]])}, ` +
      `but the photo doesn't match my examples well. Check with <b>🌍 Identify anything</b> below, or search.`;
  // close call (2nd guess >= 20%, ~4% of photos): offer it as one tap. On test photos that 2nd guess is right 36% of the time
  const close = $("close"), [p2, i2] = top[1] || [0, -1];
  close.hidden = unsure || state.unknownish || p2 < 0.2;
  if (!close.hidden) {
    const n2 = escapeHtml(state.meta.display_names[i2]);
    close.dataset.key = state.meta.classes[i2];
    close.innerHTML = `<span>Close call: it could also be <b>${n2}</b> (${(p2 * 100).toFixed(0)}%).</span>
      <button type="button" class="btn ghost small-btn">It's ${n2}</button>`;
  }
  $("timing").textContent = `Recognised on this device in ${ms} ms.`;
  $("results").hidden = false;
}

// ---------------------------------------------------------------- nutrition
function buildDishSelect() {
  const sel = $("dish");
  const hidden = new Set([...state.meta.mergeIdx.map(([a]) => a), ...state.meta.dropIdx]);
  const opts = state.meta.classes.map((k, i) => [state.meta.display_names[i], k]).filter((_, i) => !hidden.has(i))
    .sort((a, b) => a[0].localeCompare(b[0]));
  sel.innerHTML = `<option value="">— pick a dish —</option>` + opts.map(([n, k]) => `<option value="${k}">${escapeHtml(n)}</option>`).join("");
  sel.addEventListener("change", () => sel.value && selectFood(sel.value));
}

function selectFood(key, fromPreset = false) {
  const food = state.foods.get(key);
  if (!food) return;
  const changed = state.key !== key;
  state.key = key;
  $("dish").value = state.meta.classes.includes(key) ? key : "";
  const usual = usualPortion(key);
  if (changed) state.style = usual ? usual.style : "normal";
  // a new food starts at your usual amount if you've logged it before; Small/Medium/Large still work as before
  const useUsual = usual && !fromPreset;
  $("usual-hint").textContent = usual ? `Your usual: ${usual.grams} ${food.unit || "g"} (from your log)${useUsual ? "" : ". Tap here to use it."}` : "";
  $("usual-hint").dataset.grams = usual ? usual.grams : "";
  $("usual-hint").classList.toggle("linkish", !!usual && !useUsual);
  document.querySelectorAll(".seg button[data-preset]").forEach((b) => {
    const on = !useUsual && b.dataset.preset === state.preset;
    b.classList.toggle("on", on); b.setAttribute("aria-checked", on);
  });
  setGrams(useUsual ? usual.grams : Math.round(food.serving * state.meta.portion_multipliers[state.preset]));
}

function setGrams(g) {
  state.grams = Math.max(0, Number(g) || 0);
  $("grams").value = state.grams;
  $("grams-range").value = Math.min(state.grams, 1200);
  render();
}

/** Fibre, sugars, saturated fat (g) and sodium (mg) per 100 g of a food, or null when unknown. Packaged products bring
    their own from Open Food Facts (salt g -> sodium mg: salt = 2.5 x sodium). */
function microsOf(food) {
  if (!food) return null;
  if (food.styleMicros) return food.styleMicros;
  if (food.match === "recipe" || food.match === "label") return food.micros || null;
  if (food.match === "off") {
    const x = food.extra && food.extra.per100;
    if (!x || [x.fiber, x.sugars, x.sat, x.salt].every((v) => v == null)) return null;
    return [x.fiber, x.sugars, x.sat, x.salt == null ? null : x.salt * 400];
  }
  return state.micros[food.key] || null;
}

function render() {
  const base = state.foods.get(state.key);
  $("nutrition").classList.toggle("has-food", !!base);
  $("search-label").textContent = base ? "Not this food? Search any food" : "Search any food";
  if (!base) return;
  const food = effectiveFood(base);
  // cooking style (only for cooked food with some fat)
  const canStyle = styleAllowed(base);
  $("style-field").hidden = !canStyle;
  document.querySelectorAll(".seg button[data-style]").forEach((b) => {
    const on = b.dataset.style === (canStyle ? state.style : "normal");
    b.classList.toggle("on", on); b.setAttribute("aria-checked", on);
  });
  $("style-sum").textContent = `How it was cooked: ${{ light: "Light", normal: "Normal", rich: "Rich" }[state.style] || "Normal"}`;
  if (canStyle) {
    const d = ((food.kcal - base.kcal) * state.grams) / 100;
    $("style-hint").textContent = state.style === "light" ? `Less oil, ghee or butter: ${Math.round(d)} kcal for this portion.`
      : state.style === "rich" ? `More oil, ghee, butter or cream, like most restaurants: +${Math.round(d)} kcal for this portion.`
      : "As a typical recipe. Change it if yours used much less or more oil, ghee or butter.";
  }
  const k = state.grams / 100;
  const P = food.p * k, C = food.c * k, F = food.f * k, kcal = food.kcal * k;
  const unit = food.unit || "g";
  $("unit").textContent = unit;
  $("food-name").textContent = food.styled ? `${food.name}, ${food.styled === "rich" ? "rich" : "light"}` : food.name;
  $("nf-grams").textContent = `${Math.round(state.grams)} ${unit}`;
  $("kcal").textContent = Math.round(kcal);
  $("p").textContent = `${Math.round(P)} g`;
  $("c").textContent = `${Math.round(C)} g`;
  $("f").textContent = `${Math.round(F)} g`;
  const e = { p: P * 4, c: C * 4, f: F * 9 };
  const max = Math.max(e.p, e.c, e.f, 1);
  for (const m of ["p", "c", "f"]) {
    $(`b${m}`).style.width = `${(e[m] / max) * 100}%`;
    $(`k${m}`).textContent = `${Math.round(e[m])} kcal`;
  }
  const mi = microsOf(food), g = (i, unit = "g", dp = 1) => (mi && mi[i] != null ? `${(mi[i] * k).toFixed(mi[i] * k < 10 ? dp : 0)} ${unit}` : "–");
  $("nf-fb").textContent = g(0); $("nf-sg").textContent = g(1); $("nf-sf").textContent = g(2);
  $("nf-na").textContent = g(3, "mg", 0);
  $("nf-salt").textContent = mi && mi[3] != null ? `${((mi[3] * k * 2.5) / 1000).toFixed(1)} g salt` : "";
  const tot = e.p + e.c + e.f;
  const donut = $("donut");
  donut.classList.toggle("empty", tot <= 0);
  donut.style.setProperty("--p", tot ? (e.p / tot) * 100 : 0);
  donut.style.setProperty("--c", tot ? (e.c / tot) * 100 : 0);
  if (typeof renderProductInfo === "function") renderProductInfo(food, state.grams);
  if (typeof renderBurn === "function") renderBurn(kcal);
  if (food.match === "off") { $("source").innerHTML = food.sourceHtml; return; }
  if (food.match === "recipe") {
    $("source").textContent = `Your recipe: ${food.source}. Ingredient values from USDA. Change it in the Recipes tab.`;
    return;
  }
  if (food.match === "label") { $("source").textContent = food.source; return; }
  if (food.match === "approx") {
    const [src, desc, qid, sim] = food.source.split("|");
    const recipe = sim === "recipe", rough = !recipe && Number(sim) < 0.7;
    $("source").innerHTML = `${desc ? `<b>${escapeHtml(food.name)}</b>: ${escapeHtml(desc)}. ` : ""}` +
      (recipe ? `Nutrition is <b>estimated from a typical recipe</b> (USDA values): ${escapeHtml(src)}.`
        : `Nutrition is <b>approximate</b>: borrowed from the most similar USDA food, "${escapeHtml(src)}".`) +
      (rough ? ` ⚠️ Rough match: check it or use search.` : "") +
      ` <a href="https://www.wikidata.org/wiki/${qid}" target="_blank" rel="noopener">About this dish</a> (Wikidata).`;
    return;
  }
  $("source").textContent = food.match === "usda" ? "Nutrition: USDA FoodData Central (FNDDS)."
    : food.match === "exact" ? `Nutrition: USDA FNDDS "${food.source}".`
    : `Nutrition: ${food.match} match from USDA FNDDS (${food.source}).`;
}

// Remove the photo and its results so a new one can be taken (the nutrition card and today's log are kept)
function clearPhoto() {
  state.lastBlob = null;
  state.pendingBlob = null;
  $("drop").classList.remove("has-photo");
  if ($("second")) $("second").hidden = true;
  state.lastEmb = null;
  $("learn").hidden = true;
  $("drink-pick").hidden = true;
  const img = $("preview");
  if (img.src.startsWith("blob:")) URL.revokeObjectURL(img.src);
  img.removeAttribute("src");
  img.hidden = true;
  $("photo-clear").hidden = true;
  $("drop-hint").hidden = false;
  $("top3").innerHTML = "";
  $("results").hidden = true;
  $("warn").hidden = true;
  $("ov-results").hidden = true;
  $("ov-status").textContent = "";
  $("photo-est").hidden = true;
  if ($("plate-view")) { $("plate-view").hidden = true; $("plate-status").textContent = ""; }
  if (state.session) setStatus(`Ready: ${dishCount()} dishes, running on this device.`, 1, true);
  $("panel-meal").scrollIntoView({ behavior: "smooth", block: "start" });
}

// ---------------------------------------------------------------- search
// Everyday names -> the dish they usually mean (ranked first when the query matches)
const ALIASES = {
  roti: "chapati", phulka: "chapati", fulka: "chapati", rice: "white_rice", chawal: "white_rice",
  dahi: "lassi", chai: "chai", tea: "chai", golgappa: "paani_puri", panipuri: "paani_puri", puchka: "paani_puri",
  pakora: "pakode", bhajji: "pakode", burger: "hamburger", fries: "french_fries", chips: "french_fries",
  momo: "momos", dosa: "masala_dosa", kebab: "kebab", rajma: "rajma_curry", chole: "chole", chana: "chole",
};

/** Foods matching every word of q, best first (also used by "Type what you ate"). */
function rankFoods(q) {
  const words = q.toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return [];
  const hits = [];
  for (const f of state.foodList) {
    if (words.every((w) => f.lower.includes(w))) hits.push(f);
  }
  // rank: exact name > name starts with the query > a word starts with it > anywhere;
  // then recognised dishes > USDA foods > approximate world dishes; then shorter names
  const phrase = words.join(" ");
  const alias = ALIASES[phrase];
  if (alias && state.foods.has(alias) && !hits.some((f) => f.key === alias)) hits.push(state.foods.get(alias));
  const wordStart = new RegExp(`\\b${phrase.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}`);
  const rank = (f) => {
    const n = f.lower;
    const pos = n === phrase ? 0 : n.startsWith(phrase) ? 1 : wordStart.test(n) ? 2 : 3;
    const kind = f.match === "recipe" || f.match === "label" ? -1 : f.match === "usda" ? 1 : f.match === "approx" ? 2 : 0; // your recipes first
    if (alias && f.key === alias) return -1;
    return pos * 10 + kind;
  };
  return hits.sort((a, b) => rank(a) - rank(b) || a.name.length - b.name.length);
}

function search(q) {
  const box = $("search-results");
  if (!q.trim()) { box.hidden = true; return; }
  const hits = rankFoods(q);
  box.innerHTML = hits.length
    ? hits.slice(0, 25).map((f) => `<li><button type="button" data-key="${f.key}">${escapeHtml(f.name)}` +
        `<span class="tag">${f.match === "recipe" ? "my recipe" : f.match === "label" ? "my label" : f.match === "usda" ? "USDA" : f.match === "approx" ? "world dish" : "dish"} · ${Math.round(f.kcal)} kcal/100 g</span></button></li>`).join("")
    : `<li><button type="button" disabled>No match. Try a simpler word (e.g. "lentil", "rice").</button></li>`;
  box.hidden = false;
}

function escapeHtml(s) { return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }

// ---------------------------------------------------------------- events
const TABS = ["meal", "recipes", "day"];
/** Snap, Recipes, My day, plus Settings (opened from the top bar; no tab of its own). */
function showTab(which) {
  if (which !== "settings") state.tab = which;
  for (const t of TABS) {
    const on = t === which;
    $(`tab-${t}`).classList.toggle("on", on);
    $(`tab-${t}`).setAttribute("aria-selected", on);
    $(`panel-${t}`).hidden = !on;
  }
  $("panel-settings").hidden = which !== "settings";
  document.querySelector(".hero").hidden = which !== "meal"; // the big headline belongs to Snap only
  $("panel-pack").hidden = which !== "meal" || !state.packOpen;
  if (which === "meal" && state.packOpen) $("panel-meal").hidden = true; // packaged food takes the photo card's place
  $("results").hidden = which !== "meal" || !$("top3").children.length;
  $("nutrition").hidden = which !== "meal";
  if ((which === "day" || which === "settings") && typeof renderDay === "function") renderDay();
  if (which === "recipes" && typeof renderRecipeList === "function") renderRecipeList();
  navPush(which === "meal" && state.packOpen ? "meal:pack" : which);
}

// ---------------------------------------------------------------- Android back button / gesture
// Every screen change (tab, Settings, packaged food, recipe editor, tour) is a history step, so "back" moves back
// through the app instead of closing it. Buttons that close a screen step back too, keeping the two in line.
const nav = { restoring: false };
function navPush(view) {
  if (nav.restoring || (history.state && history.state.view === view)) return;
  try { history.pushState({ view }, ""); } catch { /* sandboxed: no history */ }
}
/** A close button for a screen that has its own history step. */
function navClose(view, close) {
  if (history.state && history.state.view === view) history.back();
  else close();
}
function applyView(view) {
  nav.restoring = true;
  try {
    if (!$("tour").hidden && view !== "tour" && typeof closeTour === "function") closeTour();
    if (view !== "recipes:edit" && typeof editorOpen === "function" && editorOpen()) {
      if (!leaveEditorOk()) { history.pushState({ view: "recipes:edit" }, ""); return; }
      closeEditor();
    }
    const [tab, sub] = view.split(":");
    if (tab === "meal") setPack(sub === "pack");
    showTab(TABS.includes(tab) || tab === "settings" ? tab : "meal");
  } finally { nav.restoring = false; }
}
window.addEventListener("popstate", (e) => applyView((e.state && e.state.view) || "meal"));

/** Packaged food takes the photo card's place (right under the top bar, fits one screen). */
function setPack(open) {
  state.packOpen = open;
  $("panel-pack").hidden = !open || state.tab !== "meal";
  $("panel-meal").hidden = open || state.tab !== "meal";
  $("pack-btn").setAttribute("aria-expanded", open);
}

/** A short tap of the vibration motor on Android when something is saved (ignored where unsupported). */
function haptic(ms = 12) { try { if (navigator.vibrate) navigator.vibrate(ms); } catch { /* not allowed */ } }

function openSettings(section) {
  showTab("settings");
  const el = section && $(`${section}-card`);
  requestAnimationFrame(() => (el || $("panel-settings")).scrollIntoView({ behavior: "smooth", block: "start" }));
}

/** "Not right, or more than one food?": other matches, Split the plate and Identify anything, folded away by default. */
function setMore(open) {
  $("results").classList.toggle("show-more", open);
  $("more").hidden = !open;
  $("more-btn").setAttribute("aria-expanded", open);
  $("more-btn").textContent = open ? "Hide other matches and tools" : "Not right, or more than one food?";
}

function wire() {
  $("tab-meal").addEventListener("click", () => showTab("meal"));
  $("tab-day").addEventListener("click", () => showTab("day"));
  $("tab-recipes").addEventListener("click", () => showTab("recipes"));
  $("settings-btn").addEventListener("click", () => openSettings());
  $("settings-back").addEventListener("click", () => navClose("settings", () => showTab(state.tab || "meal")));
  document.addEventListener("click", (e) => {
    const b = e.target.closest("[data-open-settings]");
    if (b) openSettings(b.dataset.openSettings);
  });
  // packaged food replaces the photo card; "Back to photo" (or the phone's back) swaps them back
  $("pack-btn").addEventListener("click", () => {
    setPack(true);
    navPush("meal:pack");
    window.scrollTo({ top: 0, behavior: "smooth" });
  });
  $("pack-close").addEventListener("click", () => navClose("meal:pack", () => setPack(false)));
  // the on-screen keyboard: the bottom bar would sit on top of what you type, so it steps aside meanwhile
  document.addEventListener("focusin", (e) => {
    if (e.target.matches("input:not([type=checkbox]):not([type=range]):not([type=file]), textarea, select")) document.body.classList.add("typing");
  });
  document.addEventListener("focusout", () => setTimeout(() => {
    if (!document.activeElement || !document.activeElement.matches("input, textarea, select")) document.body.classList.remove("typing");
  }, 50));
  $("more-btn").addEventListener("click", () => setMore($("more").hidden));
  $("close").addEventListener("click", (e) => {
    if (!e.target.closest("button")) return;
    const key = $("close").dataset.key;
    $("close").hidden = true;
    selectFood(key);
    if (typeof learnRemember === "function") learnRemember(key);
  });
  for (const id of ["camera", "file"]) {
    $(id).addEventListener("change", (e) => { const f = e.target.files[0]; if (f) analyze(f); e.target.value = ""; });
  }
  const drop = $("drop");
  drop.addEventListener("click", (e) => { if (!e.target.closest("#photo-clear")) $("file").click(); });
  $("photo-clear").addEventListener("click", (e) => { e.stopPropagation(); clearPhoto(); });
  $("new-photo").addEventListener("click", clearPhoto);
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("file").click(); } });
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("drag"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("drag"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault(); drop.classList.remove("drag");
    const f = e.dataTransfer.files[0]; if (f && f.type.startsWith("image/")) analyze(f);
  });
  document.querySelectorAll(".seg button[data-preset]").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll(".seg button[data-preset]").forEach((x) => { x.classList.toggle("on", x === b); x.setAttribute("aria-checked", x === b); });
    state.preset = b.dataset.preset;
    if (state.key) selectFood(state.key, true);
  }));
  $("usual-hint").addEventListener("click", () => {
    const g = Number($("usual-hint").dataset.grams);
    if (g > 0 && state.key) selectFood(state.key, false);
  });
  document.querySelectorAll(".seg button[data-style]").forEach((b) => b.addEventListener("click", () => {
    state.style = b.dataset.style;
    render();
  }));
  $("grams-range").addEventListener("input", (e) => setGrams(e.target.value));
  $("grams").addEventListener("input", (e) => setGrams(e.target.value));
  let timer;
  $("search").addEventListener("input", (e) => { clearTimeout(timer); timer = setTimeout(() => search(e.target.value), 120); });
  $("search-results").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-key]");
    if (!b) return;
    selectFood(b.dataset.key);
    if (typeof learnRemember === "function" && state.lastEmb && !$("results").hidden) learnRemember(b.dataset.key);
    $("search-results").hidden = true;
    $("search").value = state.foods.get(b.dataset.key).name;
    $("nutrition").scrollIntoView({ behavior: "smooth", block: "start" });
  });
}

// ---------------------------------------------------------------- installable app (PWA)
function setupPwa() {
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("sw.js").then(() => navigator.storage?.persist?.()).catch((e) => console.warn("SW", e));
  }
  let deferred = null;
  window.addEventListener("beforeinstallprompt", (e) => { e.preventDefault(); deferred = e; $("install-btn").hidden = false; });
  $("install-btn").addEventListener("click", async () => {
    if (!deferred) return;
    deferred.prompt();
    await deferred.userChoice;
    deferred = null;
    $("install-btn").hidden = true;
  });
  window.addEventListener("appinstalled", () => { $("install-btn").hidden = true; });
  // iPhone/iPad Safari has no install prompt: show a one-time hint
  const standalone = matchMedia("(display-mode: standalone)").matches || navigator.standalone;
  const ios = /iphone|ipad|ipod/i.test(navigator.userAgent);
  let dismissed = false;
  try { dismissed = localStorage.getItem("iosHintDismissed") === "1"; } catch (e) { /* ignore */ }
  if (ios && !standalone && !dismissed) $("ios-hint").hidden = false;
  $("ios-hint-close").addEventListener("click", () => {
    $("ios-hint").hidden = true;
    try { localStorage.setItem("iosHintDismissed", "1"); } catch (e) { /* ignore */ }
  });
  const net = () => { $("offline-bar").hidden = navigator.onLine; };
  window.addEventListener("online", net);
  window.addEventListener("offline", net);
  net();
}

setupPwa();
wire();
// the first history step, and the home-screen shortcuts (long-press the installed app: Snap a meal, My day, Scan a barcode)
(function startView() {
  const go = new URLSearchParams(location.search).get("go");
  try { history.replaceState({ view: "meal" }, "", location.pathname); } catch { /* sandboxed */ }
  if (go === "day" || go === "recipes") showTab(go);
  else if (go === "barcode") { setPack(true); navPush("meal:pack"); }
})();
init().catch((err) => { console.error(err); setStatus(`Couldn't load the model: ${err.message}. Try reloading the page.`); });
