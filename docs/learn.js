/* "Learns from you": remembers your corrections on this phone and suggests them for similar photos.
   Each memory is the dish model's 768-number image embedding ("fingerprint", int8) + the food you chose. The photo
   itself is not stored (unless you turn on "keep a small copy" below), and nothing leaves the device. The closest memory wins, so a wrong suggestion fixes itself:
   answering "No" stores that photo with the answer you kept. */
"use strict";

const LEARN_KEY = "nutrisnap.learned.v1";
const LEARN_MODEL = "v10";   // fingerprints of different dish models can't be compared: change this with every new model
const LEARN_MAX = 300;     // most recent corrections kept (~300 KB)
const LEARN_SIM = 0.8;     // cosine similarity: catches 93% of re-shots of the same meal, 0% of different-dish pairs
const LEARN_SAME = 0.97;   // a near-identical memory is updated instead of duplicated

const learn = { mem: null, offer: null };

function learnLoad() {
  if (learn.mem) return learn.mem;
  try { learn.mem = JSON.parse(localStorage.getItem(LEARN_KEY) || "[]"); } catch { learn.mem = []; }
  learn.mem = learn.mem.filter((m) => m.mv === LEARN_MODEL);
  for (const m of learn.mem) m.v = learnUnpack(m.e);
  return learn.mem;
}

function learnSave() {
  try { localStorage.setItem(LEARN_KEY, JSON.stringify(learn.mem.slice(-LEARN_MAX).map(({ v, ...m }) => m))); } catch { /* storage full/blocked */ }
}

// unit vector -> int8 with one scale per vector, base64
function learnPack(e) {
  let mx = 1e-6;
  for (const x of e) mx = Math.max(mx, Math.abs(x));
  const q = new Int8Array(e.length);
  for (let i = 0; i < e.length; i++) q[i] = Math.round((e[i] / mx) * 127);
  let s = "";
  for (const b of new Uint8Array(q.buffer)) s += String.fromCharCode(b);
  return { s: mx / 127, d: btoa(s) };
}

function learnUnpack({ s, d }) {
  const bytes = Uint8Array.from(atob(d), (c) => c.charCodeAt(0));
  const q = new Int8Array(bytes.buffer), v = new Float32Array(q.length);
  let n = 0;
  for (let i = 0; i < q.length; i++) { v[i] = q[i] * s; n += v[i] * v[i]; }
  n = Math.sqrt(n) || 1;
  for (let i = 0; i < v.length; i++) v[i] /= n;
  return v;
}

function learnNearest(e) {
  let best = null, sim = -1;
  for (const m of learnLoad()) {
    if (m.v.length !== e.length) continue;
    let s = 0;
    for (let i = 0; i < e.length; i++) s += e[i] * m.v[i];
    if (s > sim) { sim = s; best = m; }
  }
  return best ? { m: best, sim } : null;
}

/** The user explicitly chose `key` for the current photo: remember it. */
function learnRemember(key) {
  fixKeep(key);
  const e = state.lastEmb;
  if (!e || !state.foods.has(key)) return;
  const near = learnNearest(e);
  if (near && near.sim >= LEARN_SAME) { near.m.k = key; near.m.t = Date.now(); }
  else learnLoad().push({ k: key, t: Date.now(), mv: LEARN_MODEL, e: learnPack(e), v: e });
  learnSave();
  $("learn").hidden = true;
  renderLearned();
}

/** After a photo is recognised: suggest a past correction for a similar photo, if it differs from the guess. */
function learnSuggest(topKey) {
  const el = $("learn");
  el.hidden = true;
  learn.offer = null;
  const e = state.lastEmb;
  if (!e) return;
  const near = learnNearest(e);
  if (!near || near.sim < LEARN_SIM || near.m.k === topKey || !state.foods.has(near.m.k)) return;
  learn.offer = { key: near.m.k, top: topKey };
  const when = new Date(near.m.t).toLocaleDateString(undefined, { day: "numeric", month: "short" });
  el.innerHTML = `<span>🧠 You corrected a similar photo to <b>${escapeHtml(state.foods.get(near.m.k).name)}</b> (${when}).</span>
    <span class="dish-actions"><button type="button" class="btn soft small-btn" data-learn-yes>Use it</button>
    <button type="button" class="linkish" data-learn-no>No, it's ${escapeHtml(state.foods.get(topKey)?.name || "something else")}</button></span>`;
  el.hidden = false;
}

function renderLearned() {
  const n = learnLoad().length;
  $("learned-count").textContent = n ? `${n} photo${n > 1 ? "s" : ""} remembered` : "Nothing yet";
  $("learn-forget").hidden = !n;
}

$("learn").addEventListener("click", (e) => {
  if (!learn.offer) return;
  if (e.target.closest("[data-learn-yes]")) {
    selectFood(learn.offer.key);
    learnRemember(learn.offer.key);
    $("nutrition").scrollIntoView({ behavior: "smooth", block: "start" });
  } else if (e.target.closest("[data-learn-no]")) {
    learnRemember(learn.offer.top); // this photo + the kept answer: the closer memory wins next time
  }
});
$("learn-forget").addEventListener("click", () => {
  if (!confirm("Forget everything NutriSnap learned from your corrections?")) return;
  learn.mem = [];
  try { localStorage.removeItem(LEARN_KEY); } catch { /* ignore */ }
  renderLearned();
});
renderLearned();

/* "Export my corrections" (off by default): when on, every photo you answer explicitly (a corrected dish, or "No, it's X")
   is kept as a small JPEG (400 px short side, ~40 KB) in this browser's IndexedDB, with the dish you chose. The export is a
   zip with one folder per dish, "<name> [<key>]", which training reads from data/my_photos/. Nothing is uploaded. */
const FIX_ON = "nutrisnap.fixphotos.v1";
const FIX_DB = "nutrisnap-fixes";
const FIX_MAX = 500;            // newest photos kept (~20 MB)
const fixIds = new WeakMap();   // photo -> its record: answering the same photo again replaces the dish

function fixOn() { try { return localStorage.getItem(FIX_ON) === "1"; } catch { return false; } }

function fixDb() {
  return new Promise((res, rej) => {
    const r = indexedDB.open(FIX_DB, 1);
    r.onupgradeneeded = () => r.result.createObjectStore("photos", { keyPath: "id" });
    r.onsuccess = () => res(r.result);
    r.onerror = () => rej(r.error);
  });
}

async function fixTx(mode, fn) {
  const db = await fixDb();
  return new Promise((res, rej) => {
    const tx = db.transaction("photos", mode), req = fn(tx.objectStore("photos"));
    tx.oncomplete = () => { db.close(); res(req && "result" in req ? req.result : undefined); };
    tx.onerror = () => { db.close(); rej(tx.error); };
  });
}

async function fixShrink(blob, side = 400) {
  const bmp = await createImageBitmap(blob, { imageOrientation: "from-image" });
  const sc = Math.min(1, side / Math.min(bmp.width, bmp.height));
  const c = document.createElement("canvas");
  c.width = Math.round(bmp.width * sc); c.height = Math.round(bmp.height * sc);
  c.getContext("2d").drawImage(bmp, 0, 0, c.width, c.height);
  bmp.close?.();
  const out = await new Promise((r) => c.toBlob(r, "image/jpeg", 0.88));
  return new Uint8Array(await out.arrayBuffer());
}

async function fixKeep(key) {
  const blob = state.lastBlob, food = state.foods.get(key);
  if (!fixOn() || !blob || !food || key.startsWith("fndds_")) return; // USDA ingredients/drinks aren't dishes to train
  try {
    let id = fixIds.get(blob);
    if (!id) { id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`; fixIds.set(blob, id); }
    const jpg = await fixShrink(blob);
    await fixTx("readwrite", (st) => st.put({ id, k: key, n: food.name, t: Date.now(), jpg }));
    const ids = (await fixTx("readonly", (st) => st.getAllKeys())).sort();
    if (ids.length > FIX_MAX) await fixTx("readwrite", (st) => { for (const old of ids.slice(0, ids.length - FIX_MAX)) st.delete(old); });
  } catch { /* storage full or blocked: learning still works */ }
  renderFixes();
}

// minimal zip writer (stored, no compression: JPEGs don't shrink anyway)
const CRC = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; }
  return t;
})();
function crc32(d) { let c = 0xffffffff; for (let i = 0; i < d.length; i++) c = CRC[(c ^ d[i]) & 255] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; }

function zipStore(files) {
  const enc = new TextEncoder(), parts = [], dir = [];
  let off = 0;
  for (const f of files) {
    const name = enc.encode(f.name), crc = crc32(f.data), h = new DataView(new ArrayBuffer(30));
    h.setUint32(0, 0x04034b50, true); h.setUint16(4, 20, true); h.setUint16(6, 0x0800, true); // UTF-8 names
    h.setUint32(14, crc, true); h.setUint32(18, f.data.length, true); h.setUint32(22, f.data.length, true);
    h.setUint16(26, name.length, true);
    parts.push(h, name, f.data);
    const c = new DataView(new ArrayBuffer(46));
    c.setUint32(0, 0x02014b50, true); c.setUint16(4, 20, true); c.setUint16(6, 20, true); c.setUint16(8, 0x0800, true);
    c.setUint32(16, crc, true); c.setUint32(20, f.data.length, true); c.setUint32(24, f.data.length, true);
    c.setUint16(28, name.length, true); c.setUint32(42, off, true);
    dir.push(c, name);
    off += 30 + name.length + f.data.length;
  }
  const size = dir.reduce((a, p) => a + p.byteLength, 0), end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true); end.setUint16(8, files.length, true); end.setUint16(10, files.length, true);
  end.setUint32(12, size, true); end.setUint32(16, off, true);
  return new Blob([...parts, ...dir, end], { type: "application/zip" });
}

async function fixExport() {
  const all = await fixTx("readonly", (st) => st.getAll());
  if (!all.length) return;
  const folder = (r) => `${r.n.replace(/[\\/:*?"<>|\[\]]+/g, " ").replace(/\s+/g, " ").trim()} [${r.k}]`;
  const per = {}, enc = new TextEncoder();
  const files = all.sort((a, b) => a.t - b.t).map((r) => {
    const f = folder(r);
    per[f] = (per[f] || 0) + 1;
    return { name: `${f}/${r.id}.jpg`, data: r.jpg };
  });
  const lines = Object.entries(per).sort((a, b) => b[1] - a[1]).map(([f, n]) => `${n}\t${f}${n < 15 ? "   (needs 15+ to be used)" : ""}`);
  files.unshift({ name: "README.txt", data: enc.encode(
    "NutriSnap: photos you corrected, one folder per dish.\n" +
    "Unzip into data/my_photos/ of your NutriSnap copy and train (see data/my_photos/README.md).\n" +
    "A dish needs 15+ photos before training uses it.\n\n" + lines.join("\n") + "\n") });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(zipStore(files));
  a.download = `nutrisnap-my-photos-${new Date().toISOString().slice(0, 10)}.zip`;
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
  $("fix-status").textContent = `Saved ${all.length} photo${all.length > 1 ? "s" : ""} of ${Object.keys(per).length} dish${Object.keys(per).length > 1 ? "es" : ""}.`;
}

async function renderFixes() {
  let all = [];
  try { all = await fixTx("readonly", (st) => st.getAll()); } catch { /* IndexedDB blocked */ }
  const on = fixOn();
  $("fix-on").checked = on;
  $("fix-tools").hidden = !on && !all.length;
  const dishes = new Set(all.map((r) => r.k)).size;
  $("fix-count").textContent = all.length
    ? `${all.length} photo${all.length > 1 ? "s" : ""} of ${dishes} dish${dishes > 1 ? "es" : ""} kept. A dish needs 15+ photos for training.`
    : "No photos yet: they're kept from your next correction.";
}

$("fix-on").addEventListener("change", (e) => {
  try { localStorage.setItem(FIX_ON, e.target.checked ? "1" : "0"); } catch { /* blocked */ }
  renderFixes();
});
$("fix-export").addEventListener("click", () => fixExport().catch(() => { $("fix-status").textContent = "Couldn't build the zip."; }));
$("fix-clear").addEventListener("click", async () => {
  if (!confirm("Delete the kept photos? The fingerprints NutriSnap learned stay.")) return;
  try { await fixTx("readwrite", (st) => st.clear()); } catch { /* ignore */ }
  $("fix-status").textContent = "";
  renderFixes();
});
renderFixes();
