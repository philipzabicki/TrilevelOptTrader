/* features2 explorer: offline, no external library. Data files are classic scripts calling FX.put(key, meta, payload)
   so that they load from file:// without a server. Raw values are float64 exactly as in features.npz; the model input
   z is recomputed with the production formula of students.market_only.prep.apply:
   x non-finite -> median; z = float32((x - mean) / scale). */
"use strict";
window.FX = window.FX || {};
const IX = FX.index;
const PERF = (window.__perf = { t_start: performance.now(), switches: [] });
const MIN = 60000;
const COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"];
const C_NAN = "#dc3c3d", C_IMP = "#b07700", C_SYN = "#6a4ce2";
const MINUTE_SPAN = 120 * 1440;          // up to 120 days the charts use the minute data (exact min / max per pixel)
const POINT_MPP = 1;                     // <= 1 minute per pixel: line through the actual minutes
const MARK_MPP = 1 / 4;                  // <= 1/4 minute per pixel: a marker on every minute
const N = IX.n, F = IX.features;
const FEAT_BY_NAME = new Map(F.map(f => [f.name, f]));
const SYN = new Uint8Array(N); IX.syn.forEach(r => SYN[r] = 1);
const SYN_CUM = new Int32Array(N + 1); for (let i = 0; i < N; i++) SYN_CUM[i + 1] = SYN_CUM[i] + SYN[i];
const SF = Object.fromEntries(IX.stat_fields.map((k, i) => [k, i]));
const PERIOD_LABEL = {
  warmup: "Warm-up", train: "Trening", july: "Lipiec (walidacja)", replay: "Replaye sie–paź (opis)",
  "replay_2026-08": "Replay 2026-08", "replay_2026-09": "Replay 2026-09", "replay_2026-10": "Replay 2026-10"
};
const plabel = id => PERIOD_LABEL[id] || (id.startsWith("train_") ? "Trening " + id.slice(6) : id);
const FLAG_LABEL = {
  flag_missing: "braki > 0,1%", flag_any_missing_after_warmup: "braki po warm-upie", flag_near_constant: "prawie stała",
  flag_extreme_z: "skrajne |z|", flag_spike_sd: "skoki zawyżają sd", flag_drift_july: "drift lipca"
};
const GEN_DESC = {
  BASE25: "Wspólna cecha bazowa BASE25 (base-2.2-mc): świeca 1m, kalendarz, funding lub ostatni zamknięty kubełek HTF.",
  MA: "Średnia krocząca ceny (rodzina MA generatora gen3); kolumny opisują położenie ceny względem średnich.",
  MACD: "MACD: różnica dwóch średnich i linia sygnału (gen3), w ułamkach ceny.",
  BB: "Wstęgi Bollingera (gen3): położenie / szerokość w jednostkach odchylenia standardowego.",
  KC: "Kanał Keltnera (gen3): położenie / szerokość w jednostkach ATR.",
  ADX: "ADX / +DI / -DI (gen3); licznik i mianownik mogą mieć różne wygładzanie, więc DI może przekroczyć 0..100.",
  STOCH: "Oscylator stochastyczny %K / %D (gen3), 0..100.",
  CHAIKIN: "Oscylator / przepływ Chaikina (gen3) oparty na wolumenie.",
  VP: "Profil wolumenu (gen3, cztery horyzonty short/medium/long/all): gęstości sąsiednich koszyków cenowych względem bieżącego i udziały wolumenu.",
  RP: "Profil reakcji ceny (gen3, cztery horyzonty): siła wsparć / oporów poniżej i powyżej ceny, nierównowaga i odległość od środka poziomów."
};

/* ------------------------------------------------------------------------------------------------ utilities */
const $ = s => document.querySelector(s);
const el = (tag, attrs = {}, html = "") => { const e = document.createElement(tag); Object.assign(e, attrs); if (html) e.innerHTML = html; return e; };
const rowMs = r => IX.t0_ms + r * MIN;
const utc = ms => new Date(ms).toISOString().slice(0, 16).replace("T", " ");
const rowUtc = r => utc(rowMs(r));
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
function fmt(v, d = 4) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  if (!Number.isFinite(v)) return v > 0 ? "+inf" : "−inf";
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e6)) return v.toExponential(d - 1);
  return Number(v.toPrecision(d)).toString();
}
const pct = (v, d = 2) => v === null || v === undefined ? "—" : (v * 100).toFixed(d) + "%";
const full = v => v === null || v === undefined ? "NaN" : (Number.isNaN(v) ? "NaN" : (!Number.isFinite(v) ? (v > 0 ? "+inf" : "-inf") : String(v)));
function periodOf(r) {
  for (const p of IX.periods) if (r >= p.r0 && r < p.r1) return p;
  return null;
}
function zOf(f, x) {                                  // production prep.apply, element-wise
  const xi = Number.isFinite(x) ? x : f.median;
  return Math.fround((xi - f.mean) / f.scale);
}
const featColor = k => COLORS[k % COLORS.length];

/* ------------------------------------------------------------------------------------------------ data loading */
const pending = new Map();
FX.put = (key, meta, payload) => { const p = pending.get(key); if (p) { pending.delete(key); p({ meta, payload }); } };
function loadScript(key, path) {
  return new Promise((resolve, reject) => {
    pending.set(key, resolve);
    const s = document.createElement("script");
    s.src = path;
    s.onload = () => { s.remove(); if (pending.has(key)) { pending.delete(key); reject(new Error("no data in " + path)); } };
    s.onerror = () => { s.remove(); pending.delete(key); reject(new Error("cannot load " + path)); };
    document.head.appendChild(s);
  });
}
async function inflate(b64) {
  const bin = atob(b64);
  const u = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
  const st = new Blob([u]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
  return new Uint8Array(await new Response(st).arrayBuffer());
}
function decodeF64(bytes, enc, n) {
  if (bytes.length !== n * 8) throw new Error("chunk length " + bytes.length + " != " + n * 8);
  let u8;
  if (enc === 0) u8 = new Uint8Array(bytes);
  else {
    u8 = new Uint8Array(n * 8);
    for (let b = 0; b < 8; b++) { const o = b * n; for (let i = 0; i < n; i++) u8[i * 8 + b] = bytes[o + i]; }
  }
  const u = new Uint32Array(u8.buffer);
  if (enc === 2) for (let i = 1; i < n; i++) { u[2 * i] ^= u[2 * i - 2]; u[2 * i + 1] ^= u[2 * i - 1]; }
  if (enc === 3) for (let i = 1; i < n; i++) {
    const lo = u[2 * i] + u[2 * i - 2];
    u[2 * i] = lo >>> 0;
    u[2 * i + 1] = (u[2 * i + 1] + u[2 * i - 1] + (lo > 0xffffffff ? 1 : 0)) >>> 0;
  }
  return new Float64Array(u8.buffer);
}
const cache = new Map();            // key -> Promise
const ready = new Map();            // key -> decoded value (synchronous access while drawing)
const LRU_MAX = 420;
function touch(key) { const v = ready.get(key); if (v !== undefined) { ready.delete(key); ready.set(key, v); } }
function evict() {
  while (ready.size > LRU_MAX) { const k = ready.keys().next().value; if (k.endsWith("/ov")) { touch(k); if (ready.size <= LRU_MAX) break; continue; } ready.delete(k); cache.delete(k); }
}
const fdir = j => "data/f/" + String(j).padStart(3, "0") + "/";
function getOverview(j) {
  const key = j + "/ov";
  if (!cache.has(key)) cache.set(key, (async () => {
    const { meta, payload } = await loadScript(key, fdir(j) + "ov.js");
    const [a, b, c] = await Promise.all(payload.map(inflate));
    const v = { nb: meta.nb, bucket: meta.bucket, min: decodeF64(a, meta.enc_min, meta.nb), max: decodeF64(b, meta.enc_max, meta.nb), nan: c };
    ready.set(key, v); return v;
  })());
  return cache.get(key);
}
function getMonth(j, mi) {
  const m = IX.months[mi], key = j + "/" + m.key;
  if (!cache.has(key)) cache.set(key, (async () => {
    const { meta, payload } = await loadScript(key, fdir(j) + m.key + ".js");
    if (meta.r0 !== m.r0 || meta.n !== m.r1 - m.r0) throw new Error("chunk rows differ " + key);
    const v = decodeF64(await inflate(payload), meta.enc, meta.n);
    ready.set(key, v); evict(); return v;
  })().catch(e => { cache.delete(key); throw e; }));
  return cache.get(key);
}
function monthIndex(r) {      // month chunk containing row r
  let lo = 0, hi = IX.months.length - 1;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (IX.months[mid].r0 <= r) lo = mid; else hi = mid - 1; }
  return lo;
}
function rawAt(j, r) {        // synchronous; undefined when the month is not loaded yet
  const mi = monthIndex(r), m = IX.months[mi], v = ready.get(j + "/" + m.key);
  return v ? v[r - m.r0] : undefined;
}
function monthsFor(r0, r1) {
  const a = monthIndex(Math.max(0, Math.floor(r0))), b = monthIndex(Math.min(N - 1, Math.ceil(r1)));
  const out = []; for (let i = a; i <= b; i++) out.push(i); return out;
}

/* ------------------------------------------------------------------------------------------------ state */
const S = {
  sel: [],                 // compared feature indices; sel[0] = primary
  r0: 0, r1: N,            // visible rows [r0, r1)
  hover: null,             // row under the cursor (float) or null
  focus: null,             // highlighted row (anomaly)
  showRaw: true, showZ: true, lines: true, robust: false,
  histMode: "pdf", tab: "explorer", tPeriod: "train", tSort: ["j", 1], mMetric: "share_nan", cMetric: "pearson_raw"
};
const charts = [];

/* ------------------------------------------------------------------------------------------------ chart */
class Chart {
  constructor(box, j, kind, k) {
    this.j = j; this.kind = kind; this.k = k; this.f = F[j];
    this.cv = el("canvas"); this.cv.style.height = (kind === "raw" ? 190 : 170) + "px";
    box.appendChild(this.cv);
    this.ctx = this.cv.getContext("2d");
    this.cols = null; this.status = "";
    this.bind();
  }
  get M() { return { l: 74, r: 12, t: 16, b: 34 }; }
  size() {
    const dpr = window.devicePixelRatio || 1, w = this.cv.clientWidth, h = this.cv.clientHeight;
    if (this.cv.width !== Math.round(w * dpr) || this.cv.height !== Math.round(h * dpr)) { this.cv.width = Math.round(w * dpr); this.cv.height = Math.round(h * dpr); }
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.W = w; this.H = h; const M = this.M; this.pw = Math.max(10, w - M.l - M.r); this.ph = Math.max(10, h - M.t - M.b);
  }
  xOf(r) { return this.M.l + (r - S.r0) / (S.r1 - S.r0) * this.pw; }
  rOf(x) { return S.r0 + (x - this.M.l) / this.pw * (S.r1 - S.r0); }
  val(x) { return this.kind === "raw" ? x : zOf(this.f, x); }
  /* aggregate the visible range into pixel columns: min / max of the plotted value, missing / imputed / synthetic counts */
  aggregate() {
    const span = S.r1 - S.r0, pw = Math.round(this.pw), mpp = span / pw;
    const mn = new Float64Array(pw).fill(Infinity), mx = new Float64Array(pw).fill(-Infinity);
    const nan = new Int32Array(pw), cnt = new Int32Array(pw), syn = new Int32Array(pw);
    const f = this.f, isZ = this.kind === "z", zImp = zOf(f, NaN);
    let source = "overview";
    const months = span <= MINUTE_SPAN ? monthsFor(S.r0, S.r1) : null;
    const haveMinutes = months && months.every(mi => ready.has(this.j + "/" + IX.months[mi].key));
    if (haveMinutes) {
      source = mpp <= POINT_MPP ? "points" : "minutes";
      const a = Math.max(0, Math.floor(S.r0)), b = Math.min(N, Math.ceil(S.r1));
      for (const mi of months) {
        const m = IX.months[mi], v = ready.get(this.j + "/" + m.key); touch(this.j + "/" + m.key);
        const lo = Math.max(a, m.r0), hi = Math.min(b, m.r1);
        for (let r = lo; r < hi; r++) {
          const c = Math.floor((r - S.r0) / mpp); if (c < 0 || c >= pw) continue;
          const x = v[r - m.r0]; cnt[c]++;
          if (SYN[r]) syn[c]++;
          let y;
          if (!Number.isFinite(x)) { nan[c]++; if (!isZ) continue; y = zImp; }
          else y = isZ ? zOf(f, x) : x;
          if (y < mn[c]) mn[c] = y; if (y > mx[c]) mx[c] = y;
        }
      }
    } else {
      const ov = ready.get(this.j + "/ov");
      if (!ov) return null;
      const B = ov.bucket, b0 = Math.max(0, Math.floor(S.r0 / B)), b1 = Math.min(ov.nb - 1, Math.floor((S.r1 - 1) / B));
      for (let b = b0; b <= b1; b++) {
        const ra = b * B, rb = Math.min(N, ra + B);
        let c0 = Math.floor((ra - S.r0) / mpp), c1 = Math.floor((rb - 1 - S.r0) / mpp);
        c0 = Math.max(0, c0); c1 = Math.min(pw - 1, c1);
        const n = rb - ra, nn = ov.nan[b], s = SYN_CUM[rb] - SYN_CUM[ra];
        let lo = ov.min[b], hi = ov.max[b];
        if (isZ) { if (Number.isFinite(lo)) { lo = zOf(f, lo); hi = zOf(f, hi); } if (nn > 0) { lo = Number.isFinite(lo) ? Math.min(lo, zImp) : zImp; hi = Number.isFinite(hi) ? Math.max(hi, zImp) : zImp; } }
        for (let c = c0; c <= c1; c++) {
          cnt[c] += n; nan[c] += nn; syn[c] += s;
          if (Number.isFinite(lo)) { if (lo < mn[c]) mn[c] = lo; if (hi > mx[c]) mx[c] = hi; }
        }
      }
    }
    return { pw, mpp, mn, mx, nan, cnt, syn, source };
  }
  yRange(A) {
    let lo = Infinity, hi = -Infinity;
    if (S.robust) {
      const vals = [];
      for (let c = 0; c < A.pw; c++) if (A.mx[c] >= A.mn[c]) { vals.push(A.mn[c], A.mx[c]); }
      if (vals.length) { vals.sort((a, b) => a - b); lo = vals[Math.floor(vals.length * 0.005)]; hi = vals[Math.min(vals.length - 1, Math.floor(vals.length * 0.995))]; }
    } else for (let c = 0; c < A.pw; c++) if (A.mx[c] >= A.mn[c]) { if (A.mn[c] < lo) lo = A.mn[c]; if (A.mx[c] > hi) hi = A.mx[c]; }
    if (this.kind === "z" && S.lines && Number.isFinite(lo)) { lo = Math.min(lo, -10.5); hi = Math.max(hi, 10.5); }
    if (!Number.isFinite(lo)) { lo = -1; hi = 1; }
    if (hi - lo < 1e-12 * Math.max(1, Math.abs(hi))) { const d = Math.abs(hi) * 0.01 || 0.5; lo -= d; hi += d; }
    const pad = (hi - lo) * 0.06; return [lo - pad, hi + pad];
  }
  draw() {
    this.size();
    const g = this.ctx, M = this.M, W = this.W, H = this.H;
    g.clearRect(0, 0, W, H);
    this.drawPeriods();
    const A = this.aggregate(); this.A = A;
    if (!A) { g.fillStyle = "#666"; g.font = "12px Segoe UI"; g.fillText("ładowanie danych…", M.l + 10, M.t + 20); return; }
    const [y0, y1] = this.yRange(A); this.y0 = y0; this.y1 = y1;
    const Y = v => M.t + (1 - (v - y0) / (y1 - y0)) * this.ph; this.Y = Y;
    this.drawYAxis(y0, y1, Y); this.drawXAxis();
    g.save(); g.beginPath(); g.rect(M.l, M.t, this.pw, this.ph); g.clip();
    if (this.kind === "z" && S.lines) {
      g.setLineDash([4, 3]); g.lineWidth = 1;
      for (const v of [-10, -5, 5, 10]) { g.strokeStyle = Math.abs(v) === 10 ? "#a31f20" : "#c77d00"; g.beginPath(); g.moveTo(M.l, Y(v)); g.lineTo(M.l + this.pw, Y(v)); g.stroke(); }
      g.setLineDash([]);
    }
    if (y0 < 0 && y1 > 0) { g.strokeStyle = "#cfcfca"; g.lineWidth = 1; g.beginPath(); g.moveTo(M.l, Y(0)); g.lineTo(M.l + this.pw, Y(0)); g.stroke(); }
    const color = featColor(this.k);
    if (A.source === "points") this.drawPoints(Y, color); else this.drawEnvelope(A, Y, color);
    if (S.robust) this.drawClipMarks(A, Y);
    g.restore();
    this.drawStrips(A);
    this.drawCrosshair();
    // corner status
    const src = { overview: `przegląd: min–maks w kubełkach ${IX.bucket} min`, minutes: "minuty: dokładne min–maks na piksel", points: "rzeczywiste punkty minutowe" }[A.source];
    g.fillStyle = "#666"; g.font = "11px Segoe UI"; g.textAlign = "right";
    g.fillText((this.kind === "raw" ? "surowe" : "wejście modelu z (float32)") + " · " + src, W - M.r, M.t + 11); g.textAlign = "left";
  }
  drawPeriods() {
    const g = this.ctx, M = this.M;
    for (const p of IX.periods) {
      const xa = Math.max(M.l, this.xOf(p.r0)), xb = Math.min(M.l + this.pw, this.xOf(p.r1));
      if (xb <= xa) continue;
      let fill = null;
      if (p.kind === "warmup") fill = "#ececec";
      else if (p.kind === "july") fill = "rgba(0,138,23,0.08)";
      else if (p.kind === "replay") fill = "rgba(244,114,48,0.11)";
      else if (p.kind === "none") fill = "#f1f1f1";
      if (fill) { g.fillStyle = fill; g.fillRect(xa, M.t, xb - xa, this.ph); }
      if (p.kind === "replay") {           // hatch
        g.save(); g.beginPath(); g.rect(xa, M.t, xb - xa, this.ph); g.clip(); g.strokeStyle = "rgba(200,80,20,0.13)"; g.lineWidth = 1;
        for (let x = xa - this.ph; x < xb; x += 9) { g.beginPath(); g.moveTo(x, M.t + this.ph); g.lineTo(x + this.ph, M.t); g.stroke(); }
        g.restore();
      }
      const lab = { warmup: "warm-up", train: "trening", july: "lipiec", replay: (xb - xa > 100 ? "REPLAY " : "R ") + p.id.slice(7), none: "" }[p.kind];
      if (lab && xb - xa > (p.kind === "replay" && xb - xa <= 100 ? 40 : 46)) { g.fillStyle = p.kind === "replay" ? "#9b3d0b" : "#666"; g.font = (p.kind === "replay" ? "600 " : "") + "10.5px Segoe UI"; g.fillText(lab, xa + 3, M.t - 4); }
      if (p.r0 > S.r0 && p.r0 < S.r1 && p.kind !== "none") { g.strokeStyle = "#bdbdb8"; g.lineWidth = 1; g.beginPath(); g.moveTo(Math.round(xa) + 0.5, M.t); g.lineTo(Math.round(xa) + 0.5, M.t + this.ph); g.stroke(); }
    }
  }
  drawEnvelope(A, Y, color) {
    const g = this.ctx, x0 = this.M.l;
    g.strokeStyle = color; g.lineWidth = 1; g.beginPath();
    let prev = null;
    for (let c = 0; c < A.pw; c++) {
      if (!(A.mx[c] >= A.mn[c])) { prev = null; continue; }
      const x = x0 + c + 0.5, ya = Y(A.mx[c]), yb = Y(A.mn[c]);
      // vertical min-max segment; when the previous column does not overlap, it is extended to touch it so that a
      // slowly moving series stays a continuous line (never across a fully missing column)
      let top = ya, bot = yb;
      if (prev !== null) { top = Math.min(ya, prev[1]); bot = Math.max(yb, prev[0]); }
      g.moveTo(x, top); g.lineTo(x, Math.max(bot, top + 1));
      prev = [ya, yb];
    }
    g.stroke();
    if (this.kind === "z") {           // imputed values inside a column: amber tick at the imputed level
      const zi = Y(zOf(this.f, NaN)); g.fillStyle = C_IMP;
      for (let c = 0; c < A.pw; c++) if (A.nan[c] > 0) g.fillRect(x0 + c, zi - 2, 1.5, 4);
    }
  }
  drawPoints(Y, color) {
    const g = this.ctx, a = Math.max(0, Math.floor(S.r0) - 1), b = Math.min(N, Math.ceil(S.r1) + 1);
    const isZ = this.kind === "z", f = this.f, mpp = (S.r1 - S.r0) / this.pw, marks = mpp <= MARK_MPP;
    g.strokeStyle = color; g.lineWidth = 2; g.lineJoin = "round"; g.beginPath();
    let pen = false; const pts = [];
    for (let r = a; r < b; r++) {
      const x = rawAt(this.j, r); if (x === undefined) { pen = false; continue; }
      const fin = Number.isFinite(x);
      if (!fin && !isZ) { pen = false; pts.push([r, null, "nan"]); continue; }
      const y = Y(isZ ? zOf(f, x) : x), X = this.xOf(r);
      if (pen) g.lineTo(X, y); else g.moveTo(X, y); pen = true;
      pts.push([r, y, fin ? (x === 0 ? "zero" : "v") : "imp"]);
    }
    g.stroke();
    for (const [r, y, kind] of pts) {
      const X = this.xOf(r);
      if (kind === "nan") {                 // missing: red band over the whole height, no point
        g.fillStyle = "rgba(220,60,61,0.16)"; g.fillRect(X - Math.max(1, 0.5 / mpp), this.M.t, Math.max(2, 1 / mpp), this.ph);
        if (marks) { g.strokeStyle = C_NAN; g.lineWidth = 1.5; const yy = this.M.t + this.ph - 8; g.beginPath(); g.moveTo(X - 4, yy - 4); g.lineTo(X + 4, yy + 4); g.moveTo(X + 4, yy - 4); g.lineTo(X - 4, yy + 4); g.stroke(); }
        continue;
      }
      if (kind === "imp") {                 // imputed model input: hollow amber square
        g.strokeStyle = C_IMP; g.lineWidth = 2; g.strokeRect(X - 4, y - 4, 8, 8); continue;
      }
      if (!marks) continue;
      if (kind === "zero") { g.fillStyle = "#fff"; g.strokeStyle = color; g.lineWidth = 2; g.beginPath(); g.arc(X, y, 4, 0, 7); g.fill(); g.stroke(); }
      else { g.fillStyle = color; g.strokeStyle = "#fff"; g.lineWidth = 2; g.beginPath(); g.arc(X, y, 4.5, 0, 7); g.stroke(); g.beginPath(); g.arc(X, y, 3.5, 0, 7); g.fill(); }
    }
    if (S.focus !== null && S.focus >= a && S.focus < b) { const X = this.xOf(S.focus); g.strokeStyle = "#191919"; g.setLineDash([2, 2]); g.lineWidth = 1; g.beginPath(); g.moveTo(X, this.M.t); g.lineTo(X, this.M.t + this.ph); g.stroke(); g.setLineDash([]); }
  }
  drawClipMarks(A, Y) {
    const g = this.ctx; g.fillStyle = "#191919";
    for (let c = 0; c < A.pw; c++) {
      if (!(A.mx[c] >= A.mn[c])) continue;
      const x = this.M.l + c;
      if (A.mx[c] > this.y1) g.fillRect(x, this.M.t, 1, 3);
      if (A.mn[c] < this.y0) g.fillRect(x, this.M.t + this.ph - 3, 1, 3);
    }
  }
  drawStrips(A) {
    const g = this.ctx, M = this.M, y = M.t + this.ph + 2;
    g.fillStyle = "#f4f4f2"; g.fillRect(M.l, y, this.pw, 8);
    for (let c = 0; c < A.pw; c++) {
      if (A.nan[c] > 0) { g.fillStyle = this.kind === "z" ? C_IMP : C_NAN; g.fillRect(M.l + c, y, 1, 4); }
      if (A.syn[c] > 0) { g.fillStyle = C_SYN; g.fillRect(M.l + c, y + 4, 1, 4); }
    }
    if (S.focus !== null && S.focus >= S.r0 && S.focus < S.r1 && A.source !== "points") {
      const X = this.xOf(S.focus); g.fillStyle = "#191919"; g.beginPath(); g.moveTo(X, M.t); g.lineTo(X - 5, M.t - 7); g.lineTo(X + 5, M.t - 7); g.fill();
    }
  }
  drawYAxis(y0, y1, Y) {
    const g = this.ctx, M = this.M;
    const ticks = niceTicks(y0, y1, Math.max(3, Math.floor(this.ph / 34)));
    g.font = "11px Segoe UI"; g.textAlign = "right"; g.fillStyle = "#666"; g.strokeStyle = "#ececea"; g.lineWidth = 1;
    for (const t of ticks) { const y = Math.round(Y(t)) + 0.5; g.beginPath(); g.moveTo(M.l, y); g.lineTo(M.l + this.pw, y); g.stroke(); g.fillText(fmt(t, 4), M.l - 6, y + 4); }
    g.textAlign = "left";
  }
  drawXAxis() {
    const g = this.ctx, M = this.M, y = M.t + this.ph + 12;
    const ticks = timeTicks(rowMs(S.r0), rowMs(S.r1), this.pw);
    g.font = "11px Segoe UI"; g.fillStyle = "#666"; g.strokeStyle = "#ececea";
    let last = -1e9;
    for (const [ms, lab] of ticks) {
      const x = this.xOf((ms - IX.t0_ms) / MIN); if (x < M.l || x > M.l + this.pw) continue;
      g.beginPath(); g.moveTo(Math.round(x) + 0.5, M.t); g.lineTo(Math.round(x) + 0.5, M.t + this.ph); g.stroke();
      const w = g.measureText(lab).width; if (x - w / 2 < last + 8) continue;
      g.fillText(lab, Math.max(M.l, x - w / 2), y + 10); last = x + w / 2;
    }
  }
  drawCrosshair() {
    if (S.hover === null || S.hover < S.r0 || S.hover >= S.r1) return;
    const g = this.ctx, X = this.xOf(S.hover);
    g.strokeStyle = "rgba(25,25,25,0.55)"; g.lineWidth = 1; g.beginPath(); g.moveTo(Math.round(X) + 0.5, this.M.t); g.lineTo(Math.round(X) + 0.5, this.M.t + this.ph); g.stroke();
  }
  bind() {
    const cv = this.cv; let drag = null;
    cv.addEventListener("wheel", e => {
      e.preventDefault();
      const r = this.rOf(e.offsetX), k = e.deltaY > 0 ? 1.35 : 1 / 1.35;
      zoomAround(r, k);
    }, { passive: false });
    cv.addEventListener("mousedown", e => { drag = { x: e.offsetX, r0: S.r0, r1: S.r1, box: e.shiftKey, moved: false }; });
    window.addEventListener("mouseup", e => {
      if (!drag) return;
      if (drag.box && drag.moved) { const a = this.rOf(Math.min(drag.x, drag.bx)), b = this.rOf(Math.max(drag.x, drag.bx)); setRange(a, b); }
      drag = null; redrawAll();
    });
    cv.addEventListener("mousemove", e => {
      if (drag) {
        drag.moved = drag.moved || Math.abs(e.offsetX - drag.x) > 2;
        if (drag.box) { drag.bx = e.offsetX; redrawAll(); const g = this.ctx; g.fillStyle = "rgba(37,125,224,0.15)"; g.fillRect(Math.min(drag.x, drag.bx), this.M.t, Math.abs(drag.bx - drag.x), this.ph); return; }
        const dr = (e.offsetX - drag.x) / this.pw * (drag.r1 - drag.r0);
        setRange(drag.r0 - dr, drag.r1 - dr, true); return;
      }
      S.hover = this.rOf(e.offsetX);
      if (S.hover < S.r0 || S.hover > S.r1) S.hover = null;
      redrawAll(true); showTip(this, e);
    });
    cv.addEventListener("mouseleave", () => { S.hover = null; hideTip(); redrawAll(true); });
    cv.addEventListener("dblclick", () => setRange(0, N));
  }
}
function niceTicks(lo, hi, n) {
  const span = hi - lo, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map(s => s * mag).find(s => s >= step0) || 10 * mag;
  const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-12 * Math.abs(hi); v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
}
function timeTicks(a, b, px) {
  const span = b - a, target = span / Math.max(2, px / 120);
  const steps = [1, 2, 5, 10, 15, 30, 60, 120, 180, 360, 720, 1440, 2880, 7 * 1440, 14 * 1440].map(m => m * MIN);
  const st = steps.find(s => s >= target);
  const out = [];
  if (st) {
    for (let t = Math.ceil(a / st) * st; t <= b; t += st) {
      const s = new Date(t).toISOString();
      out.push([t, st >= 1440 * MIN ? s.slice(0, 10) : (s.slice(11, 16) === "00:00" ? s.slice(0, 10) : s.slice(5, 10) + " " + s.slice(11, 16))]);
    }
  } else {
    const mstep = target <= 31 * 1440 * MIN ? 1 : target <= 62 * 1440 * MIN ? 2 : 3;
    const d = new Date(a); let y = d.getUTCFullYear(), m = d.getUTCMonth() + 1;
    for (; ; m += mstep) { while (m > 11) { m -= 12; y++; } const t = Date.UTC(y, m, 1); if (t > b) break; if (t >= a) out.push([t, new Date(t).toISOString().slice(0, 7)]); }
  }
  return out;
}

/* ------------------------------------------------------------------------------------------------ range and redraw */
function setRange(a, b, noLoad) {
  if (!noLoad) hideTip();
  let span = Math.max(20, b - a);
  if (span > N) span = N;
  if (a < 0) { a = 0; } if (a + span > N) a = N - span;
  S.r0 = a; S.r1 = a + span;
  redrawAll(); if (!noLoad) ensureData(); else scheduleLoad();
  updateRangeInfo(); saveHash();
}
let loadTimer = null;
function scheduleLoad() { clearTimeout(loadTimer); loadTimer = setTimeout(ensureData, 120); }
function zoomAround(r, k) { const a = r - (r - S.r0) * k, b = r + (S.r1 - r) * k; setRange(a, b); }
function ensureData() {
  const span = S.r1 - S.r0, jobs = [];
  for (const j of S.sel) {
    jobs.push(getOverview(j));
    if (span <= MINUTE_SPAN) for (const mi of monthsFor(S.r0, S.r1)) jobs.push(getMonth(j, mi));
  }
  const t = performance.now();
  return Promise.all(jobs).then(() => { redrawAll(); PERF.lastLoad_ms = performance.now() - t; }).catch(e => showError(e));
}
let rafPending = false, rafLight = true;
function redrawAll(light) {
  rafLight = rafLight && !!light;
  if (rafPending) return; rafPending = true;
  requestAnimationFrame(() => { rafPending = false; for (const c of charts) c.draw(); rafLight = true; });
}
function updateRangeInfo() {
  const days = (S.r1 - S.r0) / 1440;
  const p0 = periodOf(Math.floor(S.r0)), p1 = periodOf(Math.min(N - 1, Math.floor(S.r1 - 1)));
  const rep = IX.periods.some(p => p.kind === "replay" && p.r0 < S.r1 && p.r1 > S.r0);
  $("#rangeInfo").innerHTML = `Widoczny zakres (timestamp cechy t = początek minuty, UTC): <b>${rowUtc(Math.floor(S.r0))}</b> → <b>${rowUtc(Math.min(N - 1, Math.ceil(S.r1) - 1))}</b>
    · ${days >= 2 ? days.toFixed(1) + " dni" : Math.round(S.r1 - S.r0) + " min"} · wiersze ${Math.floor(S.r0)}–${Math.ceil(S.r1) - 1}
    ${rep ? ' · <span class="badge rep">zakres obejmuje okres replayów sierpień–październik (poza audytem statystycznym)</span>' : ""}
    · kółko = zoom, przeciągnij = przesuń, Shift+przeciągnij = zaznacz zakres, dwuklik = cały zbiór`;
}
function showError(e) { console.error(e); $("#rangeInfo").innerHTML = `<span class="bad">Błąd ładowania danych: ${esc(e.message)}</span>`; window.__lastError = String(e.message); }

/* ------------------------------------------------------------------------------------------------ tooltip */
const tip = $("#tip");
function showTip(ch, e) {
  const A = ch.A; if (!A || S.hover === null) return hideTip();
  let html;
  if (A.source === "points") {
    const r = Math.round(S.hover); if (r < 0 || r >= N) return hideTip();
    const p = periodOf(r);
    html = `<div class="h">${rowUtc(r)} UTC <span class="muted">· wiersz ${r}</span></div>
      <div class="muted small">minuta świecy t: ${rowUtc(r)}–${utc(rowMs(r + 1)).slice(11)}; cecha dostępna od ${utc(rowMs(r + 1))} (avail = koniec minuty)</div>
      <div class="small">${p ? esc(p.label) : ""}${SYN[r] ? ' · <b style="color:' + C_SYN + '">minuta syntetyczna (naprawa luk MC v2)</b>' : ""}</div><table>`;
    S.sel.forEach((j, k) => {
      const f = F[j], x = rawAt(j, r);
      let rs, zs, fl = "";
      if (x === undefined) { rs = zs = "ładowanie…"; }
      else {
        rs = full(x); const z = zOf(f, x); zs = String(z);
        if (!Number.isFinite(x)) fl = `<span style="color:${C_NAN}">${Number.isNaN(x) ? "NaN" : "±inf"} w danych</span> → <span style="color:${C_IMP}">imputacja medianą treningu ${full(f.median)}</span>`;
        else if (x === 0) fl = "zero: prawidłowa wartość (nie brak)";
      }
      html += `<tr><td><span class="sw" style="display:inline-block;width:9px;height:9px;background:${featColor(k)}"></span></td><td class="v" colspan="2"><b>${esc(f.name)}</b></td></tr>
        <tr><td></td><td>surowa</td><td class="v">${rs}</td></tr><tr><td></td><td>wejście modelu z</td><td class="v">${zs}</td></tr>${fl ? `<tr><td></td><td colspan="2" class="small">${fl}</td></tr>` : ""}`;
    });
    html += "</table>";
  } else {
    const c = Math.floor(e.offsetX - ch.M.l); if (c < 0 || c >= A.pw) return hideTip();
    const ra = S.r0 + c * A.mpp, rb = ra + A.mpp;
    const isZ = ch.kind === "z";
    html = `<div class="h">${rowUtc(Math.floor(ra))} → ${rowUtc(Math.min(N - 1, Math.ceil(rb) - 1))} UTC</div>
      <div class="muted small">${A.source === "overview" ? "kubełki " + IX.bucket + " min nachodzące na piksel" : "wszystkie minuty piksela"} · ${esc(ch.f.name)}</div><table>
      <tr><td>${isZ ? "z" : "surowe"} min</td><td class="v">${A.mx[c] >= A.mn[c] ? full(A.mn[c]) : "—"}</td></tr>
      <tr><td>${isZ ? "z" : "surowe"} maks</td><td class="v">${A.mx[c] >= A.mn[c] ? full(A.mx[c]) : "—"}</td></tr>
      <tr><td>minut</td><td class="v">${A.cnt[c]}</td></tr>
      <tr><td style="color:${C_NAN}">NaN / inf ${isZ ? "(imputowane)" : ""}</td><td class="v">${A.nan[c]}</td></tr>
      <tr><td style="color:${C_SYN}">syntetyczne</td><td class="v">${A.syn[c]}</td></tr></table>
      <div class="muted small">Przybliż do ≤ ${Math.round(ch.pw)} min, aby zobaczyć pojedyncze minuty.</div>`;
  }
  tip.innerHTML = html; tip.style.display = "block";
  const w = tip.offsetWidth, h = tip.offsetHeight;
  let x = e.clientX + 16, y = e.clientY + 14;
  if (x + w > innerWidth - 8) x = e.clientX - w - 16; if (y + h > innerHeight - 8) y = innerHeight - h - 8;
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
function hideTip() { tip.style.display = "none"; }
function genericTip(e, html) { tip.innerHTML = html; tip.style.display = "block"; const w = tip.offsetWidth, h = tip.offsetHeight; let x = e.clientX + 14, y = e.clientY + 14; if (x + w > innerWidth - 8) x = e.clientX - w - 14; if (y + h > innerHeight - 8) y = innerHeight - h - 8; tip.style.left = x + "px"; tip.style.top = y + "px"; }

/* ------------------------------------------------------------------------------------------------ sidebar */
function filtered() {
  const q = $("#q").value.trim().toLowerCase(), fam = $("#fFam").value, gen = $("#fGen").value, fl = $("#fFlag").value;
  return F.filter(f => (!q || f.name.toLowerCase().includes(q) || String(f.j) === q) && (!fam || f.family === fam)
    && (!gen || f.generator === gen) && (!fl || f.flags.includes(fl)));
}
function renderList() {
  const L = filtered(), ul = $("#list"); ul.innerHTML = "";
  $("#count").textContent = `${L.length} z ${F.length} cech`;
  const frag = document.createDocumentFragment();
  for (const f of L) {
    const li = el("li", {}, `<span class="j">${f.j}</span><span>${esc(f.name)}</span>${f.flags.length ? `<span class="fl" title="${f.flags.map(x => FLAG_LABEL[x]).join(", ")}">${f.flags.length} fl.</span>` : ""}`);
    li.dataset.j = f.j; if (S.sel[0] === f.j) li.className = "sel";
    li.onclick = ev => { if (ev.ctrlKey || ev.metaKey) addCompare(f.j); else selectFeature(f.j); };
    li.title = "Kliknij: pokaż · Ctrl+klik: dodaj do zestawienia";
    frag.appendChild(li);
  }
  ul.appendChild(frag);
  if (S.tab === "table") renderTable();
}
function initFilters() {
  const fams = [...new Set(F.map(f => f.family))], gens = [...new Set(F.map(f => f.generator))];
  $("#fFam").innerHTML = `<option value="">wszystkie</option>` + fams.map(x => `<option>${x}</option>`).join("");
  $("#fGen").innerHTML = `<option value="">wszystkie</option>` + gens.map(x => `<option>${x}</option>`).join("");
  $("#fFlag").innerHTML = `<option value="">bez filtra</option>` + Object.entries(FLAG_LABEL).map(([k, v]) => `<option value="${k}">${v} (${F.filter(f => f.flags.includes(k)).length})</option>`).join("");
  for (const id of ["#q", "#fFam", "#fGen", "#fFlag"]) $(id).addEventListener("input", renderList);
}

/* ------------------------------------------------------------------------------------------------ explorer */
function selectFeature(j, keepRange) {
  const t = performance.now();
  S.sel = [j]; S.focus = keepRange ? S.focus : null; hideTip();
  document.querySelectorAll("#list li").forEach(li => li.classList.toggle("sel", +li.dataset.j === j));
  if (S.tab !== "explorer") showTab("explorer");
  buildCharts(); renderDetails(); renderLower();
  if (!keepRange) { S.r0 = 0; S.r1 = N; updateRangeInfo(); }
  saveHash();
  return getOverview(j).then(() => { redrawAll(); return ensureData(); }).then(() => {
    requestAnimationFrame(() => { PERF.switches.push({ j, ms: performance.now() - t }); PERF.lastSwitch_ms = performance.now() - t; });
  });
}
function addCompare(j) {
  if (!S.sel.length) return selectFeature(j);
  if (S.sel.includes(j) || S.sel.length >= 8) return;
  S.sel.push(j); buildCharts(); ensureData(); saveHash(); renderLegend();
}
function removeCompare(j) { S.sel = S.sel.filter(x => x !== j); if (!S.sel.length) return; buildCharts(); renderDetails(); renderLower(); ensureData(); saveHash(); }
function buildCharts() {
  const box = $("#charts"); box.innerHTML = ""; charts.length = 0;
  S.sel.forEach((j, k) => {
    const f = F[j];
    for (const kind of ["raw", "z"]) {
      if (kind === "raw" && !S.showRaw) continue; if (kind === "z" && !S.showZ) continue;
      const cb = el("div", { className: "chartbox" });
      const head = el("div", { className: "chead" }, `<span class="sw" style="background:${featColor(k)}"></span><span class="nm">${esc(f.name)}</span>
        <span class="muted">${kind === "raw" ? "wartość surowa [" + esc(f.unit) + "]" : "wejście modelu: z po imputacji i standaryzacji"}</span>`);
      if (S.sel.length > 1 && kind === (S.showRaw ? "raw" : "z")) {
        const b = el("button", { title: "Usuń z zestawienia" }, "×"); b.onclick = () => removeCompare(j); head.appendChild(b);
      }
      cb.appendChild(head); box.appendChild(cb);
      charts.push(new Chart(cb, j, kind, k));
    }
  });
  renderLegend(); redrawAll();
}
function renderLegend() {
  $("#legend").innerHTML = (S.sel.length > 1 ? S.sel.map((j, k) => `<span><i style="background:${featColor(k)}"></i>${esc(F[j].name)}</span>`).join("") : "") +
    `<span><i style="background:${C_NAN}"></i>pasek: NaN / inf w danych (surowe: przerwa linii)</span>
     <span><i style="background:${C_IMP}"></i>imputacja medianą (wejście modelu; kwadrat ▢ w widoku minut)</span>
     <span><i style="background:${C_SYN}"></i>minuta syntetyczna (naprawa luk MC v2)</span>
     <span>○ pusty znacznik = prawidłowe zero</span>
     <span><i style="background:#ececec"></i>warm-up</span><span><i style="background:rgba(0,138,23,0.18)"></i>lipiec (walidacja)</span>
     <span><i style="background:rgba(244,114,48,0.3)"></i>replaye sie–paź (tylko opis)</span><span><i style="background:#f1f1f1;border:1px solid #ddd"></i>poza podziałem</span>`;
}
function renderDetails() {
  const f = F[S.sel[0]];
  const trials = f.trials.length ? f.trials.map(t => `${t.trial} (pozycja ${t.position}, ${t.generator})`).join("; ") : "—";
  const params = Object.keys(f.params).length ? `<details><summary>${Object.keys(f.params).length} parametrów konfiguracji ${esc(f.key)}</summary><code>${esc(JSON.stringify(f.params))}</code></details>` : "—";
  const meaning = f.generator === "BASE25" ? esc(f.definition) : `${esc(GEN_DESC[f.generator] || "")} Kolumna: <code>${esc(f.definition)}</code>. <span class="muted">Dokładny opis pojedynczej kolumny nie jest zapisany w metadanych: opis rodziny z kodu generatora, nazwa kolumny z gen3.</span>`;
  const tr = IX.stats[f.j].train;
  $("#details").innerHTML = `<h2>${esc(f.name)}</h2>
   <div>${f.flags.map(x => `<span class="badge warn">${FLAG_LABEL[x]}</span>`).join("") || '<span class="badge">bez flag audytu</span>'}
   <span class="badge">kolumna ${f.j} z 354</span></div>
   <div class="kv">
    <div>Rodzina / generator</div><div>${esc(f.family)} / ${esc(f.generator)} ${f.key ? "· konfiguracja " + esc(f.key) : ""}</div>
    <div>Wybrana w próbach</div><div>${esc(trials)}</div>
    <div>Źródło</div><div>${esc(f.source)}</div>
    <div>Znaczenie</div><div>${meaning}</div>
    <div>Jednostka</div><div>${esc(f.unit || "brak metadanych")}</div>
    <div>Interwał / lookback</div><div>${esc(f.lookback || "brak metadanych")}</div>
    <div>Parametry</div><div>${params}</div>
    <div>Skaler (trening sprzed lipca)</div><div class="v">mediana ${full(f.median)} · średnia ${full(f.mean)} · skala ${full(f.scale)} · z imputacji = ${zOf(f, NaN)}</div>
    <div>Braki</div><div>warm-up: ${f.lead_missing} pierwszych wierszy NaN (pierwsza wartość ${esc(f.first_finite_utc || "—")}); po nim ${f.missing_after_lead} wierszy NaN w całej tabeli${f.missing_after_lead ? " (braki strukturalne, nie warm-up)" : ""}</div>
    <div>Lipiec vs trening</div><div>KS ${fmt(f.ks_july, 3)} · przesunięcie mediany ${fmt(f.july_median_shift_iqr, 3)} IQR · stosunek IQR ${fmt(f.july_iqr_ratio, 3)} <span class="muted">(audyt, wiersze treningu i lipca)</span></div>
   </div>
   ${f.notes.map(n => `<div class="note">${esc(n)}</div>`).join("")}
   <div class="small muted">Trening: NaN ${pct(tr[SF.share_nan], 3)}, zera ${pct(tr[SF.share_zero])}, |z|&gt;5 ${tr[SF.z_n_abs_gt5]}, |z|&gt;10 ${tr[SF.z_n_abs_gt10]} wierszy. Ctrl+klik na liście lub przycisk poniżej dodaje cechę do zestawienia.</div>
   <div style="margin-top:4px"><input id="cmpq" list="cmpl" placeholder="Dodaj cechę do zestawienia…" style="width:420px;font:inherit;padding:3px"><datalist id="cmpl">${F.map(x => `<option value="${esc(x.name)}">`).join("")}</datalist></div>`;
  $("#cmpq").addEventListener("change", e => { const g = FEAT_BY_NAME.get(e.target.value.trim()); if (g) { addCompare(g.j); e.target.value = ""; } });
}
function renderLower() { renderHist(); renderAnoms(); renderPStats(); }
function renderHist() {
  const f = F[S.sel[0]], H = IX.hist[f.j], cv = $("#hist"), g = cv.getContext("2d");
  const dpr = devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight; cv.width = w * dpr; cv.height = h * dpr; g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  const M = { l: 52, r: 10, t: 10, b: 32 }, pw = w - M.l - M.r, ph = h - M.t - M.b;
  const ps = [["train", "trening", COLORS[0]], ["july", "lipiec", COLORS[1]], ["replay", "replaye sie–paź", COLORS[2]]];
  const series = ps.map(([id, lab, col]) => {
    const d = H[id], fin = d.n - d.nan, c = d.c.slice(); c[0] += 0; // below/above are separate
    let ys;
    if (S.histMode === "pdf") ys = c.map(v => fin ? v / fin : 0);
    else { let acc = d.below; ys = c.map(v => (acc += v) / (fin || 1)); }
    return { id, lab, col, ys, d, fin };
  });
  const ymax = Math.max(1e-9, ...series.flatMap(s => s.ys)) * (S.histMode === "pdf" ? 1.08 : 1.0);
  const X = i => M.l + i / H.bins * pw, Y = v => M.t + (1 - v / ymax) * ph;
  g.strokeStyle = "#ececea"; g.fillStyle = "#666"; g.font = "11px Segoe UI";
  for (const t of niceTicks(0, ymax, 4)) { const y = Y(t); g.beginPath(); g.moveTo(M.l, y); g.lineTo(M.l + pw, y); g.stroke(); g.textAlign = "right"; g.fillText(S.histMode === "pdf" ? (t * 100).toFixed(t < 0.01 ? 2 : 1) + "%" : t.toFixed(2), M.l - 5, y + 4); }
  g.textAlign = "left";
  for (const t of niceTicks(H.lo, H.hi, 5)) { const x = M.l + (t - H.lo) / (H.hi - H.lo) * pw; if (x < M.l - 1 || x > M.l + pw + 1) continue; g.fillText(fmt(t, 3), x - 12, M.t + ph + 14); }
  g.fillText("surowa wartość; zakres = p0,1–p99,9 treningu (poza nim zliczone osobno)", M.l, M.t + ph + 28);
  for (const s of series) {
    g.strokeStyle = s.col; g.lineWidth = 2; g.beginPath();
    s.ys.forEach((v, i) => { if (S.histMode === "pdf") { if (i === 0) g.moveTo(X(0), Y(v)); else g.lineTo(X(i), Y(v)); g.lineTo(X(i + 1), Y(v)); } else { if (i === 0) g.moveTo(X(0), Y(s.d.below / (s.fin || 1))); g.lineTo(X(i + 1), Y(v)); } });
    g.stroke();
  }
  // legend with direct labels
  let lx = M.l + 6;
  for (const s of series) { g.fillStyle = s.col; g.fillRect(lx, M.t + 2, 12, 3); g.fillStyle = "#191919"; g.fillText(s.lab, lx + 16, M.t + 7); lx += g.measureText(s.lab).width + 34; }
  $("#histNote").innerHTML = series.map(s => `${s.lab}: n=${s.d.n}, NaN ${s.d.nan}, poniżej p0,1 treningu ${s.d.below}, powyżej p99,9 ${s.d.above}`).join(" · ") +
    `<br>Oś z: z = (x − ${fmt(f.mean, 4)}) / ${fmt(f.scale, 4)}; lewa krawędź ≈ z ${fmt(zOf(f, H.lo), 3)}, prawa ≈ z ${fmt(zOf(f, H.hi), 3)}. Replaye tylko opisowo.`;
  cv.onmousemove = e => {
    const i = Math.floor((e.offsetX - M.l) / pw * H.bins); if (i < 0 || i >= H.bins) return hideTip();
    const a = H.lo + i * (H.hi - H.lo) / H.bins, b = a + (H.hi - H.lo) / H.bins;
    genericTip(e, `<div class="h">[${fmt(a, 5)}, ${fmt(b, 5)})</div><div class="small muted">z ${fmt(zOf(f, a), 4)} … ${fmt(zOf(f, b), 4)}</div>` +
      series.map(s => `<div><span style="color:${s.col}">■</span> ${s.lab}: ${s.d.c[i]} wierszy (${S.histMode === "pdf" ? pct(s.ys[i], 3) : "dystr. " + s.ys[i].toFixed(4)})</div>`).join(""));
  };
  cv.onmouseleave = hideTip;
}
function renderAnoms() {
  const f = F[S.sel[0]], A = IX.anom[f.j], R = IX.nanruns[f.j];
  let h = `<table><thead><tr><th class="l">#</th><th class="l">UTC (t)</th><th class="l">okres</th><th>surowa</th><th>z</th><th class="l">uwagi</th></tr></thead><tbody>`;
  A.forEach((a, i) => {
    const p = periodOf(a.r);
    h += `<tr class="${p && p.kind === "replay" ? "rep" : ""}"><td class="l">${i + 1}</td><td class="l"><span class="lk" data-r="${a.r}">${rowUtc(a.r)}</span></td><td class="l">${p ? esc(p.label.split(" (")[0]) : ""}</td>
      <td class="v">${a.raw === null ? "NaN" : fmt(a.raw, 6)}</td><td>${fmt(a.z, 5)}</td><td class="l">${a.imp ? "imputacja" : ""}${a.syn ? " syntetyczna" : ""}</td></tr>`;
  });
  h += `</tbody></table><div class="small muted" style="margin:4px 0">${A.length} największych |z| w całej tabeli po warm-upie (wiersz ≥ ${IX.warm}; warm-up nie trafia do sieci), odstęp ≥ 60 min; wiersze z replayów podświetlone.</div>`;
  if (R.length) {
    h += `<b class="small">Najdłuższe serie NaN po warm-upie</b><table><tbody>` + R.map(x => `<tr><td class="l"><span class="lk" data-r="${x.r0}" data-len="${x.len}">${rowUtc(x.r0)}</span></td><td>${x.len} min</td><td class="l">${esc((periodOf(x.r0) || {}).label || "")}</td><td>${x.syn ? x.syn + " syntet." : "0 syntet."}</td></tr>`).join("") + `</tbody></table>`;
  } else h += `<div class="small muted">Brak NaN po warm-upie (${F[S.sel[0]].lead_missing} wierszy warm-upu na początku).</div>`;
  $("#anoms").innerHTML = h;
  $("#anoms").querySelectorAll(".lk").forEach(a => a.onclick = () => focusRow(+a.dataset.r, a.dataset.len ? +a.dataset.len : 0));
}
function focusRow(r, len = 0) {
  S.focus = r; const half = Math.max(90, len * 0.8);
  if (S.tab !== "explorer") showTab("explorer");
  setRange(r - half, r + len + half);
}
function renderPStats() {
  const f = F[S.sel[0]], st = IX.stats[f.j];
  const cols = [["n", "wiersze", v => v], ["share_nan", "NaN", v => pct(v, 3)], ["share_zero", "zera", v => pct(v)], ["n_unique", "unikalne", v => v],
    ["min", "min", v => fmt(v)], ["p1", "p1", v => fmt(v)], ["p50", "mediana", v => fmt(v)], ["p99", "p99", v => fmt(v)], ["max", "maks", v => fmt(v)],
    ["mean", "średnia", v => fmt(v)], ["std", "sd", v => fmt(v)], ["iqr", "IQR", v => fmt(v)], ["z_share_imputed", "imputacja", v => pct(v, 3)],
    ["z_n_abs_gt5", "|z|>5", v => v ?? "—"], ["z_n_abs_gt10", "|z|>10", v => v ?? "—"]];
  let h = `<table><thead><tr><th class="l">okres (wiersze t)</th>${cols.map(c => `<th>${c[1]}</th>`).join("")}<th>maks |z| (kliknij)</th><th class="l">źródło</th></tr></thead><tbody>`;
  const order = ["warmup", "train", "july", "replay_2026-08", "replay_2026-09", "replay_2026-10", "replay", ...IX.stat_periods.filter(p => p.startsWith("train_"))];
  for (const pid of order) {
    const v = st[pid]; if (!v) continue; const pm = IX.period_meta[pid];
    const zmax = Math.max(Math.abs(v[SF.z_min] ?? 0), Math.abs(v[SF.z_max] ?? 0));
    h += `<tr class="${pid.startsWith("replay") ? "rep" : ""}"><td class="l" title="wiersze ${pm.rows[0]}–${pm.rows[1] - 1}">${plabel(pid)}<br><span class="muted small">${rowUtc(pm.rows[0])} → ${rowUtc(pm.rows[1] - 1)}</span></td>
      ${cols.map(c => `<td>${c[2](v[SF[c[0]]])}</td>`).join("")}
      <td>${v[SF.z_argmax_abs] !== null ? `<span class="lk" data-r="${v[SF.z_argmax_abs]}">${fmt(zmax, 4)}</span>` : "—"}</td><td class="l small muted">${esc(pm.source)}</td></tr>`;
  }
  $("#pstats").innerHTML = h + `</tbody></table><div class="small muted">Okresy wg celu t+1 jak w launcherze; podokresy treningu = miesiąc celu. Warm-up nie ma statystyk z (nie trafia do sieci). Replaye: wiersze decyzji replayów z data_counts.json, opis bez dopasowania czegokolwiek.</div>`;
  $("#pstats").querySelectorAll(".lk").forEach(a => a.onclick = () => focusRow(+a.dataset.r));
}

/* ------------------------------------------------------------------------------------------------ toolbar */
function initToolbar() {
  const P = id => IX.periods.find(p => p.id === id);
  const rep0 = IX.replay_months["2026-08"][0], rep1 = IX.replay_months["2026-10"][1];
  const btns = [["Cały zbiór", 0, N], ["Warm-up", 0, IX.warm], ["Trening", P("train").r0, P("train").r1], ["Lipiec", P("july").r0, P("july").r1],
    ["Replaye sie–paź", rep0, rep1, 1], ...Object.entries(IX.replay_months).map(([k, v]) => [k, v[0], v[1], 1])];
  const box = $("#rangeBtns");
  for (const [lab, a, b, rep] of btns) { const bt = el("button", { className: rep ? "rep" : "" }, lab); bt.onclick = () => { S.focus = null; setRange(a, b); }; box.appendChild(bt); }
  const ms = $("#monthSel");
  for (const m of IX.months) ms.appendChild(el("option", { value: m.key }, m.key + (m.r0 >= IX.ndev ? " (replay)" : "")));
  ms.onchange = () => { const m = IX.months.find(x => x.key === ms.value); if (m) { S.focus = null; setRange(m.r0, m.r1); } ms.value = ""; };
  $("#zIn").onclick = () => zoomAround((S.r0 + S.r1) / 2, 1 / 2);
  $("#zOut").onclick = () => zoomAround((S.r0 + S.r1) / 2, 2);
  $("#pL").onclick = () => { const d = (S.r1 - S.r0) * 0.5; setRange(S.r0 - d, S.r1 - d); };
  $("#pR").onclick = () => { const d = (S.r1 - S.r0) * 0.5; setRange(S.r0 + d, S.r1 + d); };
  $("#zReset").onclick = () => { S.focus = null; setRange(0, N); };
  $("#cRaw").onchange = e => { S.showRaw = e.target.checked; buildCharts(); };
  $("#cZ").onchange = e => { S.showZ = e.target.checked; buildCharts(); };
  $("#cLines").onchange = e => { S.lines = e.target.checked; redrawAll(); };
  $("#cRobust").onchange = e => { S.robust = e.target.checked; redrawAll(); };
  document.querySelectorAll("input[name=hm]").forEach(r => r.onchange = e => { S.histMode = e.target.value; renderHist(); });
  window.addEventListener("resize", () => { redrawAll(); if (S.tab === "explorer") renderHist(); });
}

/* ------------------------------------------------------------------------------------------------ table */
const TCOLS = [
  ["j", "#", f => f.j], ["name", "cecha", f => f.name, "l"], ["family", "rodzina", f => f.family, "l"], ["generator", "generator", f => f.generator, "l"],
  ["share_nan", "braki", (f, v) => v[SF.share_nan], "p3"], ["share_zero", "zera", (f, v) => v[SF.share_zero], "p"],
  ["z_share_imputed", "imputacja", (f, v) => v[SF.z_share_imputed], "p3"], ["z_share_abs_gt5", "|z|>5", (f, v) => v[SF.z_share_abs_gt5], "p3"],
  ["z_share_abs_gt10", "|z|>10", (f, v) => v[SF.z_share_abs_gt10], "p3"],
  ["zmax", "maks |z|", (f, v) => (v[SF.z_min] === null ? null : Math.max(Math.abs(v[SF.z_min]), Math.abs(v[SF.z_max]))), "zmax"],
  ["p50", "mediana", (f, v) => v[SF.p50], "n"], ["iqr", "IQR", (f, v) => v[SF.iqr], "n"], ["n_unique", "unikalne", (f, v) => v[SF.n_unique], "i"],
  ["flags", "flagi audytu (trening / lipiec)", f => f.flags.length, "flags"]
];
function initTable() {
  const sel = $("#tPeriod");
  const ids = ["train", "july", "warmup", "replay_2026-08", "replay_2026-09", "replay_2026-10", "replay", ...IX.stat_periods.filter(p => p.startsWith("train_"))];
  sel.innerHTML = ids.map(p => `<option value="${p}">${plabel(p)} (${rowUtc(IX.period_meta[p].rows[0]).slice(0, 10)} → ${rowUtc(IX.period_meta[p].rows[1] - 1).slice(0, 10)})</option>`).join("");
  sel.onchange = () => { S.tPeriod = sel.value; renderTable(); };
  $("#ftab thead").innerHTML = "<tr>" + TCOLS.map(c => `<th class="${c[3] === "l" ? "l" : ""}" data-k="${c[0]}">${c[1]}</th>`).join("") + "</tr>";
  $("#ftab thead").onclick = e => { const k = e.target.dataset.k; if (!k) return; S.tSort = [k, S.tSort[0] === k ? -S.tSort[1] : (["j", "name", "family", "generator"].includes(k) ? 1 : -1)]; renderTable(); };
}
function renderTable() {
  const pid = S.tPeriod, L = filtered();
  const [k, dir] = S.tSort, col = TCOLS.find(c => c[0] === k);
  const val = f => col[2](f, IX.stats[f.j][pid]);
  L.sort((a, b) => { const x = val(a), y = val(b); if (x === y) return a.j - b.j; if (x === null || x === undefined) return 1; if (y === null || y === undefined) return -1; return (x < y ? -1 : 1) * dir; });
  const rep = pid.startsWith("replay");
  $("#tCount").textContent = `${L.length} cech · okres: ${plabel(pid)}${rep ? " (opis replayu; skaler i progi z treningu)" : ""}`;
  const rows = L.map(f => {
    const v = IX.stats[f.j][pid];
    return `<tr${rep ? ' class="rep"' : ""}>` + TCOLS.map(c => {
      const x = c[2](f, v), t = c[3];
      if (c[0] === "name") return `<td class="nm"><span class="lk" data-j="${f.j}">${esc(x)}</span></td>`;
      if (t === "l") return `<td class="l">${esc(x)}</td>`;
      if (t === "p") return `<td>${pct(x)}</td>`; if (t === "p3") return `<td>${pct(x, 3)}</td>`;
      if (t === "zmax") return `<td>${x === null ? "—" : `<span class="lk" data-j="${f.j}" data-r="${v[SF.z_argmax_abs]}">${fmt(x, 4)}</span>`}</td>`;
      if (t === "n") return `<td>${fmt(x)}</td>`; if (t === "i") return `<td>${x ?? "—"}</td>`;
      if (t === "flags") return `<td class="l small">${f.flags.map(q => FLAG_LABEL[q]).join(", ")}</td>`;
      return `<td>${x}</td>`;
    }).join("") + "</tr>";
  });
  $("#ftab tbody").innerHTML = rows.join("");
  $("#ftab tbody").onclick = e => {
    const a = e.target.closest(".lk"); if (!a) return;
    const j = +a.dataset.j;
    if (a.dataset.r !== undefined) { selectFeature(j).then(() => {}); focusRow(+a.dataset.r); }
    else selectFeature(j);
  };
}

/* ------------------------------------------------------------------------------------------------ months heatmap */
const MMETRICS = {
  share_nan: ["Udział NaN w miesiącu", "seq", v => v, "wszystkie wiersze miesiąca kalendarzowego (wg timestampu t), łącznie z warm-upem i replayami"],
  shift: ["Przesunięcie mediany vs trening, w IQR treningu", "div", null, "(mediana miesiąca − mediana treningu) / IQR treningu; surowe wartości skończone; obcięte do ±3"],
  share_gt5: ["Udział |z| > 5", "seq", v => v, "wejście modelu (po imputacji) ze skalera treningu sprzed lipca"],
  share_gt10: ["Udział |z| > 10", "seq", v => v, "wejście modelu (po imputacji) ze skalera treningu sprzed lipca"],
  median_z: ["Mediana z", "div", v => v, "wejście modelu; obcięte do ±3"]
};
function monthVal(metric, j, mi) {
  const M = IX.mon;
  if (metric === "shift") { const med = M.median[j][mi], ref = IX.mon_train_ref.median[j], iqr = IX.mon_train_ref.iqr[j]; if (med === null || ref === null || !iqr) return null; return (med - ref) / iqr; }
  return M[metric][j][mi];
}
function seqColor(t) { // blue ramp 100 -> 700
  const st = [[204, 227, 253], [157, 200, 247], [106, 171, 241], [51, 140, 237], [35, 112, 205], [23, 87, 172], [14, 61, 126]];
  t = Math.max(0, Math.min(1, t)) * (st.length - 1); const i = Math.min(st.length - 2, Math.floor(t)), u = t - i;
  const c = st[i].map((v, k) => Math.round(v + (st[i + 1][k] - v) * u)); return `rgb(${c})`;
}
function divColor(t) { // -1 blue .. 0 gray .. 1 red
  const neg = [[239, 239, 239], [157, 200, 247], [51, 140, 237], [15, 74, 150]], pos = [[239, 239, 239], [248, 186, 170], [236, 70, 71], [150, 20, 22]];
  const arr = t < 0 ? neg : pos; let a = Math.min(1, Math.abs(t)) * (arr.length - 1); const i = Math.min(arr.length - 2, Math.floor(a)), u = a - i;
  return `rgb(${arr[i].map((v, k) => Math.round(v + (arr[i + 1][k] - v) * u))})`;
}
function initMonths() {
  const s = $("#mMetric"); s.innerHTML = Object.entries(MMETRICS).map(([k, v]) => `<option value="${k}">${v[0]}</option>`).join("");
  s.onchange = () => { S.mMetric = s.value; renderMonths(); };
}
function blocks() {        // consecutive features of the same configuration (BASE25 one block)
  const out = []; let cur = null;
  F.forEach(f => { const key = f.generator === "BASE25" ? "BASE25" : f.key; if (!cur || cur.key !== key) { cur = { key, a: f.j, b: f.j, label: f.generator === "BASE25" ? "BASE25" : `${f.family} ${f.generator} ${f.key.slice(0, 6)}` }; out.push(cur); } cur.b = f.j; });
  return out;
}
function renderMonths() {
  const metric = S.mMetric, [title, kind, , note] = MMETRICS[metric];
  const cv = $("#mcan"), g = cv.getContext("2d"), ML = 170, MT = 48, cw = 40, rh = 3, nm = IX.months.length;
  const w = ML + nm * cw + 20, h = MT + F.length * rh + 20, dpr = devicePixelRatio || 1;
  cv.width = w * dpr; cv.height = h * dpr; cv.style.width = w + "px"; cv.style.height = h + "px"; g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.fillStyle = "#fff"; g.fillRect(0, 0, w, h);
  let vmax = 0; if (kind === "seq") for (let j = 0; j < F.length; j++) for (let m = 0; m < nm; m++) { const v = monthVal(metric, j, m); if (v > vmax) vmax = v; }
  const scaleSeq = v => Math.sqrt(v / (vmax || 1));
  for (let j = 0; j < F.length; j++) for (let m = 0; m < nm; m++) {
    const v = monthVal(metric, j, m);
    g.fillStyle = v === null ? "#ffffff" : kind === "seq" ? (v === 0 ? "#f3f3f1" : seqColor(0.08 + 0.92 * scaleSeq(v))) : divColor(Math.max(-3, Math.min(3, v)) / 3);
    g.fillRect(ML + m * cw, MT + j * rh, cw - 1, rh);
  }
  g.font = "10.5px Segoe UI"; g.fillStyle = "#444";
  IX.months.forEach((m, i) => {
    const rep = m.r0 >= IX.ndev; g.save(); g.translate(ML + i * cw + cw / 2, MT - 6); g.rotate(-Math.PI / 4); g.fillStyle = rep ? "#9b3d0b" : "#444"; g.fillText(m.key + (rep ? " R" : ""), 0, 0); g.restore();
    if (rep) { g.strokeStyle = "#f47230"; g.lineWidth = 1.5; g.strokeRect(ML + i * cw - 0.5, MT - 1, cw, F.length * rh + 2); }
  });
  g.strokeStyle = "#191919"; g.lineWidth = 0.6;
  for (const b of blocks()) {
    const y = MT + b.a * rh; g.beginPath(); g.moveTo(ML - 4, y); g.lineTo(ML + nm * cw, y); g.stroke();
    if ((b.b - b.a + 1) * rh >= 11) { g.fillStyle = "#444"; g.fillText(b.label, 4, y + 10); }
  }
  $("#mNote").textContent = `${note}. Kolumny „R” = okres replayów (tylko opis). Kliknij komórkę: cecha w danym miesiącu.`;
  $("#mLegend").innerHTML = kind === "seq" ? `<span><i style="background:#f3f3f1;border:1px solid #ddd"></i>0</span>${[0.1, 0.3, 0.6, 1].map(t => `<span><i style="background:${seqColor(0.08 + 0.92 * Math.sqrt(t))}"></i>${pct(t * vmax, 2)}</span>`).join("")}<span>(skala pierwiastkowa)</span>`
    : [-3, -1.5, 0, 1.5, 3].map(t => `<span><i style="background:${divColor(t / 3)}"></i>${t}</span>`).join("");
  const at = e => { const m = Math.floor((e.offsetX - ML) / cw), j = Math.floor((e.offsetY - MT) / rh); return (m >= 0 && m < nm && j >= 0 && j < F.length) ? [j, m] : null; };
  cv.onmousemove = e => { const p = at(e); if (!p) return hideTip(); const [j, m] = p, v = monthVal(metric, j, m), mm = IX.months[m];
    genericTip(e, `<div class="h">${esc(F[j].name)}</div><div>${mm.key}${mm.r0 >= IX.ndev ? " (replay, opis)" : ""} · ${title}: <b>${v === null ? "—" : kind === "seq" ? pct(v, 3) : fmt(v, 3)}</b></div><div class="small muted">wiersze ${mm.r0}–${mm.r1 - 1}; ${esc(note)}</div>`); };
  cv.onmouseleave = hideTip;
  cv.onclick = e => { const p = at(e); if (!p) return; const m = IX.months[p[1]]; selectFeature(p[0]).then(() => {}); S.focus = null; setRange(m.r0, m.r1); };
}

/* ------------------------------------------------------------------------------------------------ correlation */
let corrLoaded = null;
function loadCorr() { if (!corrLoaded) corrLoaded = new Promise((res, rej) => { const s = el("script"); s.src = "data/corr.js"; s.onload = () => res(FX.corr); s.onerror = () => rej(new Error("corr.js")); document.head.appendChild(s); }); return corrLoaded; }
async function renderCorr() {
  const C = await loadCorr(), metric = S.cMetric, M = C[metric], n = F.length, cs = 2, ML = 150, MT = 150;
  const cv = $("#ccan"), g = cv.getContext("2d"), w = ML + n * cs + 10, h = MT + n * cs + 10, dpr = devicePixelRatio || 1;
  cv.width = w * dpr; cv.height = h * dpr; cv.style.width = w + "px"; cv.style.height = h + "px"; g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.fillStyle = "#fff"; g.fillRect(0, 0, w, h);
  const img = g.createImageData(n * cs * dpr | 0, n * cs * dpr | 0);
  const W = img.width, cache = {};
  for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) {
    const v = M[a * n + b], col = v <= -8 ? "rgb(255,255,255)" : divColor(v);
    let rgb = cache[col]; if (!rgb) rgb = cache[col] = col.match(/\d+/g).map(Number);
    const x0 = Math.floor(b * cs * dpr), x1 = Math.floor((b + 1) * cs * dpr), y0 = Math.floor(a * cs * dpr), y1 = Math.floor((a + 1) * cs * dpr);
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) { const o = (y * W + x) * 4; img.data[o] = rgb[0]; img.data[o + 1] = rgb[1]; img.data[o + 2] = rgb[2]; img.data[o + 3] = 255; }
  }
  g.putImageData(img, ML * dpr, MT * dpr);
  g.strokeStyle = "#191919"; g.lineWidth = 0.6; g.font = "10px Segoe UI"; g.fillStyle = "#444";
  for (const bl of blocks()) {
    const p = bl.a * cs; g.beginPath(); g.moveTo(ML + p, MT - 4); g.lineTo(ML + p, MT + n * cs); g.moveTo(ML - 4, MT + p); g.lineTo(ML + n * cs, MT + p); g.stroke();
    if ((bl.b - bl.a + 1) * cs >= 14) { g.fillText(bl.label, 2, MT + p + 10); g.save(); g.translate(ML + p + 9, MT - 6); g.rotate(-Math.PI / 2); g.fillText(bl.label, 0, 0); g.restore(); }
  }
  $("#cNote").textContent = `${IX.corr_meta.period}; pary kompletne, min. ${IX.corr_meta.min_common} wspólnych wierszy (białe = poniżej). Kliknij komórkę: zestawienie dwóch cech. Bloki = konfiguracje generatorów w kolejności kolumn.`;
  const at = e => { const b = Math.floor((e.offsetX - ML) / cs), a = Math.floor((e.offsetY - MT) / cs); return a >= 0 && a < n && b >= 0 && b < n ? [a, b] : null; };
  cv.onmousemove = e => { const p = at(e); if (!p) return hideTip(); const [a, b] = p, i = a * n + b;
    genericTip(e, `<div class="h">${esc(F[a].name)}<br>× ${esc(F[b].name)}</div>Pearson surowe ${fmt(C.pearson_raw[i], 4)} · Spearman ${fmt(C.spearman_raw[i], 4)} · Pearson po skalowaniu ${fmt(C.pearson_after_scaler[i], 4)} · wspólne n ${C.n_common[i]}<div class="small muted">${esc(IX.corr_meta.period)}</div>`); };
  cv.onmouseleave = hideTip;
  cv.onclick = e => { const p = at(e); if (!p) return; openPair(p[0], p[1]); };
  // strongest pairs
  const pairs = [];
  for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b++) { const v = M[a * n + b]; if (v > -8 && Math.abs(v) >= 0.95) pairs.push([Math.abs(v), v, a, b]); }
  pairs.sort((x, y) => y[0] - x[0]);
  $("#cPairs").innerHTML = `<b>Pary z |r| ≥ 0,95 (${pairs.length})</b><div class="small muted">${esc(IX.corr_meta.period)}; kliknij, aby zestawić</div><table><tbody>` +
    pairs.map(([, v, a, b]) => `<tr><td>${v.toFixed(4)}</td><td class="nm"><span class="lk" data-a="${a}" data-b="${b}">${esc(F[a].name)}<br>${esc(F[b].name)}</span><br><span class="muted small">${F[a].family}/${F[a].generator} × ${F[b].family}/${F[b].generator}</span></td></tr>`).join("") + "</tbody></table>";
  $("#cPairs").querySelectorAll(".lk").forEach(x => x.onclick = () => openPair(+x.dataset.a, +x.dataset.b));
}
function openPair(a, b) { selectFeature(a).then(() => {}); addCompare(b); }

/* ------------------------------------------------------------------------------------------------ methodology */
function renderMethod() {
  const c = IX.checks, ok = v => v === true ? '<span class="ok">tak</span>' : v === false ? '<span class="bad">NIE</span>' : esc(JSON.stringify(v));
  const per = IX.periods.map(p => `<tr><td>${esc(p.label)}</td><td>${p.r0}–${p.r1 - 1}</td><td>${rowUtc(p.r0)}</td><td>${rowUtc(p.r1 - 1)}</td><td>${p.r1 - p.r0}</td></tr>`).join("");
  const th = Object.entries(IX.thresholds).map(([k, v]) => `<tr><td><code>${k}</code></td><td>${esc(JSON.stringify(v))}</td></tr>`).join("");
  $("#method").innerHTML = `
  <h3>Źródło i hashe</h3><table>
   <tr><td>Tabela cech</td><td><code>${esc(IX.source.features_npz)}</code><br>SHA-256 pliku <code>${c.features_npz_sha256}</code> (= meta: ${ok(c.features_npz_sha256_equal_meta)}); SHA-256 macierzy X <code>${c.x_sha256}</code> (= meta: ${ok(c.x_sha256_equal_meta)}); meta.json SHA-256 <code>${c.meta_json_sha256}</code></td></tr>
   <tr><td>Wiersze × kolumny</td><td>${c.rows} × 354 (kolejność kolumn = meta.json = skaler: ${ok(c.scaler_columns_equal_meta_order)}); ${c.first_minute_utc} → ${c.last_minute_utc} UTC; krok 60 s bez luk i duplikatów: ${ok(c.grid_step_60s_all_rows)}; avail = początek minuty + 60 s: ${ok(c.avail_equals_minute_plus_60s)}</td></tr>
   <tr><td>Użycie w studiach</td><td>plan.json features_sha256 równy: ${ok(c.plan_features_sha256_equal)}; data_counts feature sha: ${ok(c.data_counts_feature_sha256_equal)}</td></tr>
   <tr><td>Skaler</td><td><code>${esc(IX.source.scaler.tcn_oracle_v2)}</code> i <code>${esc(IX.source.scaler.mlp_oracle_v6)}</code>; SHA-256 plików ${ok(c.scaler_file_sha256)}, identyczne: ${ok(c.scaler_files_identical)}; prep sha zapisany ${c.scaler_sha_stored}, przeliczony ${c.scaler_sha_recomputed}; ${c.scaler_n_rows} wierszy treningu; ponowne dopasowanie w audycie bitowo równe: ${ok(c.scaler_refit_equal_audit.median_equal && c.scaler_refit_equal_audit.mean_equal && c.scaler_refit_equal_audit.scale_equal)}</td></tr>
   <tr><td>Wejście modelu w przeglądarce</td><td>Wzór <code>prep.apply</code>: NaN/±inf → mediana treningu; z = float32((x − średnia) / skala), arytmetyka float64 jak NumPy, zaokrąglenie Math.fround. Wzór kolumnowy = prep.apply na bloku 2000 wierszy: ${ok(c.z_col_equals_prep_apply_block)}. Zgodność w przeglądarce sprawdza <code>check/</code> (wynik niżej).</td></tr>
   <tr><td>Minuty syntetyczne</td><td>${c.synthetic_rows_total} w całej tabeli (development ${c.synthetic_rows_dev}, po 2026-08-01 ${c.synthetic_rows_replay_period}); maska <code>synthetic</code> z features.npz (naprawa luk MC v2).</td></tr>
  </table>
  <h3>Granice (timestamp cechy t = początek minuty świecy, UTC)</h3>
  <p>Launcher (mlp_oracle6.Context) przypisuje wiersz decyzji t do okresu jego celu t+1: trening = t ≥ ${IX.warm} i t+1 &lt; 2026-07-01; lipiec = cel t+1 w lipcu. Zgodność z data_counts.json obu studiów: ${ok(c.split_equal_launcher)} (trening ${c.split_train_rows[0]}–${c.split_train_rows[1]}, ${c.split_train_rows[2]} wierszy; lipiec ${c.split_july_rows[0]}–${c.split_july_rows[1]}, ${c.split_july_rows[2]} wierszy). Replaye: wiersze decyzji z <code>data_counts.json → months.*.feature_rows</code> (ostatnia minuta miesiąca nie jest decyzją).</p>
  <table><thead><tr><th>okres</th><th>wiersze</th><th>od</th><th>do</th><th>n</th></tr></thead><tbody>${per}</tbody></table>
  <h3>Braki: warm-up a braki strukturalne</h3>
  <p>Warm-up = nieprzerwana seria NaN od wiersza 0 (generator nie ma jeszcze historii); kończy się przed wierszem ${IX.warm} we wszystkich cechach. Brak strukturalny = NaN pojawiający się po pierwszej skończonej wartości. W tej tabeli występuje tylko w 24 kolumnach RP <code>*_center_dist</code> (brak poziomów w oknie). W przeglądarce: NaN na wykresie surowym = przerwa linii i czerwony pasek; wejście modelu w tym miejscu = mediana treningu (bursztynowy pasek / kwadrat); zero to zwykły punkt (pusty znacznik w widoku minut).</p>
  <h3>Progi audytu (ustalone przed obejrzeniem statystyk)</h3><table>${th}</table>
  <p>Statystyki treningu, lipca i miesięcy treningu pochodzą z tabel audytu (<code>reports/rl_feature_audit_v1/feature_period_stats.parquet</code>). Dla replayów sierpień–październik te same funkcje audytu (<code>col_stats</code>, <code>z_stats</code>) liczą tylko opis. Skaler, progi i flagi pochodzą z treningu sprzed lipca; dane replayów nie wpływają na żaden próg, flagę ani skaler. Flagi cech to flagi audytu (trening i lipiec).</p>
  <h3>Jak rysowane są wykresy</h3>
  <p>Cały zakres: dla każdego kubełka ${IX.bucket} wierszy zapisane są dokładne min i maks wartości skończonych oraz liczba NaN. Na piksel rysowany jest pionowy odcinek min–maks, więc pojedynczy skok i każda luka pozostają widoczne (bez uśredniania). Do ${MINUTE_SPAN / 1440} dni widoku wczytywane są pełne dane minutowe (pliki miesięczne), a min–maks liczony jest na piksel z wszystkich minut. Przy ≤ 1 minucie na piksel linia przechodzi przez rzeczywiste minuty; przy ≥ 4 px na minutę każda minuta ma znacznik i tooltip pokazuje dokładne wartości. Dane surowe są zapisane bezstratnie (bity float64: deflate z przestawieniem bajtów / xor-delta, base64 w plikach .js ładowanych na żądanie).</p>
  <h3>Odtworzenie (worktree TrilevelOptTrader-rl, PowerShell)</h3><pre>$env:PYTHONPATH = "src"
.venv-rl\\Scripts\\python.exe -m trilevel_v1.rl.feature_audit_html            # budowa
.venv-rl\\Scripts\\python.exe -m trilevel_v1.rl.feature_audit_html --verify   # + kontrole w przeglądarce (Playwright, lokalny Chrome)</pre>
  <p class="muted">Zbudowano ${esc(IX.built_utc)} z audytu <code>${esc(IX.source.audit)}</code>.</p>
  <h3>Kontrole działania</h3><div id="verif" class="muted">Brak pliku check/verification.js (uruchom z --verify).</div>`;
  const s = el("script"); s.src = "check/verification.js"; s.onload = () => {
    const v = FX.verification; if (!v) return;
    $("#verif").innerHTML = `<p>Wykonano ${esc(v.when)}: ${v.ok ? '<span class="ok">wszystkie kontrole zaliczone</span>' : '<span class="bad">są niezaliczone kontrole</span>'}</p><table>` +
      v.items.map(i => `<tr><td>${i.ok ? '<span class="ok">✔</span>' : '<span class="bad">✘</span>'}</td><td>${esc(i.name)}</td><td class="small">${esc(i.detail)}</td></tr>`).join("") + "</table>";
  }; s.onerror = () => {}; document.head.appendChild(s);
}

/* ------------------------------------------------------------------------------------------------ tabs, hash, start */
function showTab(t) {
  S.tab = t;
  document.querySelectorAll("#tabs button").forEach(b => b.classList.toggle("on", b.dataset.tab === t));
  document.querySelectorAll(".tab").forEach(s => s.classList.toggle("on", s.id === "tab-" + t));
  if (t === "table") renderTable(); if (t === "months") renderMonths(); if (t === "corr") renderCorr().catch(showError);
  if (t === "explorer") { redrawAll(); renderHist(); }
  saveHash();
}
let hashTimer = null;
function saveHash() { clearTimeout(hashTimer); hashTimer = setTimeout(() => { const h = `#tab=${S.tab}&f=${S.sel.join(",")}&r0=${Math.round(S.r0)}&r1=${Math.round(S.r1)}`; if (location.hash !== h) history.replaceState(null, "", h); }, 250); }
function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  const fs = (p.get("f") || "").split(",").filter(x => x !== "").map(Number).filter(x => x >= 0 && x < F.length);
  return { tab: p.get("tab"), f: fs, r0: p.has("r0") ? +p.get("r0") : null, r1: p.has("r1") ? +p.get("r1") : null };
}
function start() {
  const c = IX.checks;
  $("#subtitle").innerHTML = `${c.rows} minut × 354 cechy · ${c.first_minute_utc} → ${c.last_minute_utc} UTC (z warm-upem i replayami sie–paź) · features.npz ${c.features_npz_sha256.slice(0, 12)}… · skaler train_before_july ${c.scaler_file_sha256.tcn_oracle_v2.slice(0, 12)}… (prep ${c.scaler_sha_stored})`;
  initFilters(); initToolbar(); initTable(); initMonths();
  $("#cMetric").onchange = e => { S.cMetric = e.target.value; renderCorr(); };
  document.querySelectorAll("#tabs button").forEach(b => b.onclick = () => showTab(b.dataset.tab));
  renderList(); renderMethod();
  const h = readHash();
  const first = h.f.length ? h.f[0] : 0;
  selectFeature(first).then(() => {
    h.f.slice(1).forEach(addCompare);
    if (h.r0 !== null && h.r1 !== null) setRange(h.r0, h.r1);
    if (h.tab && h.tab !== "explorer") showTab(h.tab);
    PERF.open_ms = performance.now() - PERF.t_start; PERF.ready = true;
  });
}
start();
