// Replay PPO view: one cursor (decision index) drives every panel.
'use strict';
const $ = id => document.getElementById(id);
const api = async (u, o) => { const r = await fetch(u, o); const j = await r.json(); if (!r.ok || j.error) throw new Error(j.error || r.status); return j; };
const fmt = (x, d = 2) => x == null || Number.isNaN(x) ? '—' : Number(x).toFixed(d);
const usd = x => x == null ? '—' : (x >= 0 ? '+' : '') + Number(x).toFixed(4) + ' USD';
const iso = ms => new Date(ms).toISOString().replace('T', ' ').replace('.000Z', '').replace('Z', '');
const isoMs = ms => new Date(ms).toISOString().slice(11, 23);
// Plotly shows numeric dates in the browser's local time: every x value is passed as a UTC string instead
const ts = ms => new Date(ms).toISOString().slice(0, 23).replace('T', ' ');
const pms = v => typeof v === 'number' ? v : Date.parse(String(v).replace(' ', 'T') + (String(v).endsWith('Z') ? '' : 'Z'));
const DARK = {paper_bgcolor: '#121821', plot_bgcolor: '#121821', font: {color: '#d7dee8', size: 10.5},
  margin: {l: 52, r: 10, t: 6, b: 22}};
const ORDER_C = ['NOOP', 'CLOSE', 'BUY', 'SELL'], TPSL_C = ['KEEP', 'CANCEL', 'SET'];
const EVK = {0: 'place', 1: 'reject', 2: 'cancel', 3: 'fill', 4: 'funding', 5: 'liquidation', 6: 'IOC expire', 7: 'leverage',
  8: 'trigger', 9: 'SL/TP set', 10: 'SL/TP cancel'};

const S = {rid: null, live: null, meta: null, ov: null, ev: null, cur: 0, playing: false, layer: null, heat: null, unit: null,
  stepCache: new Map(), fills: [], decisions: [], chartReady: false, lastStepReq: 0, models: [], range: null,
  details: [], acts: {}, fetching: false};
const DAY = 86400000;

// --------------------------------------------------------------------------------------------- toolbar
window.addEventListener('unhandledrejection', e => { console.error('unhandled: ' + (e.reason && e.reason.stack || e.reason)); const st = document.getElementById('status'); if (st) st.textContent = 'błąd: ' + (e.reason && e.reason.message || e.reason); });
async function init() {
  const c = await api('/api/models');
  S.models = c.models; S.range = c.range;
  const groups = [...new Set(c.models.map(m => m.study))];
  $('model').innerHTML = groups.map(g => `<optgroup label="${g}">` + c.models.filter(m => m.study === g)
    .map(m => `<option value="${m.id}">${m.label}</option>`).join('') + '</optgroup>').join('');
  const def = c.models.find(m => m.study_key === 'ppo_study_v1') || c.models.find(m => m.study_key === 't136_ppo_cont_v1' && m.iteration === 98) || c.models[0];
  $('model').value = def.id;
  $('days').innerHTML = c.horizons.map(d => `<option value="${d}"${d === 3 ? ' selected' : ''}>${d} ${d === 1 ? 'dzień' : 'dni'}</option>`).join('');
  $('t0').min = c.range.from; $('t0').max = c.range.to; $('t0').value = '2026-07-10T12:00';
  $('model').onchange = showModel; $('t0').onchange = drawTimeline; $('days').onchange = drawTimeline;
  showModel();
  await listReplays();
  $('liveBtn').onclick = startLive;
  $('replays').onchange = () => $('replays').value && load($('replays').value);
  $('play').onclick = () => setPlay(!S.playing);
  $('pd').onclick = () => jump(S.decisions, -1); $('nd').onclick = () => jump(S.decisions, 1);
  $('pf').onclick = () => jump(S.fills.map(f => f.step), -1); $('nf').onclick = () => jump(S.fills.map(f => f.step), 1);
  $('slider').oninput = () => { setPlay(false); seek(+$('slider').value); };
  $('win').onchange = () => { $('follow').checked = true; S.viewT = 0; seek(S.cur, true); };
  $('follow').onchange = () => { S.viewT = 0; seek(S.cur, true); };
  $('bookBtn').onclick = openBook; $('saveBtn').onclick = saveLive;
  $('modalClose').onclick = () => { $('modal').style.display = 'none'; $('frame').src = 'about:blank'; };
  $('inSearch').oninput = () => S.lastStep && drawInputs(S.lastStep);
  $('tl').onclick = ev => { const r = $('tl').getBoundingClientRect(); const t = tlTime((ev.clientX - r.left) / r.width);
    $('t0').value = new Date(Math.floor(t / 60000) * 60000).toISOString().slice(0, 16); drawTimeline(); };
  window.addEventListener('resize', drawTimeline);
  document.addEventListener('keydown', e => {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
    if (e.key === ' ') { e.preventDefault(); setPlay(!S.playing); }
    if (e.key === 'ArrowRight') stepForward(1); if (e.key === 'ArrowLeft') seek(S.cur - 1);
  });
  const q = new URLSearchParams(location.search).get('replay');
  if (q) load(q);
  $('status').textContent = 'wybierz model i moment startu (kliknij na pasku czasu), potem „Uruchom na żywo”';
}
function modelById(id) { return S.models.find(m => m.id === id); }
function modelByPath(p) { const n = p.replace(/\\/g, '/'); return S.models.find(m => n.endsWith(m.id)); }
function showModel() {
  const m = modelById($('model').value);
  const r = m.result ? ` · wynik ${m.eval_block} (${m.result.note || 'poza treningiem'}): ${m.result.pnl_usd >= 0 ? '+' : ''}${m.result.pnl_usd.toFixed(2)} USD ze 100` : '';
  $('modelInfo').textContent = `${m.actions} · trenowany na danych ${m.train_from} → ${m.train_to}${r}`;
  drawTimeline();
}
// ------------------------------------------------------------------------------------------- timeline
function tlBounds() { return [Date.parse(S.range.from + 'Z'), Date.parse((S.range.data_to || S.range.to) + 'Z')]; }
function tlTime(f) { const [a, b] = tlBounds(), h = Date.parse(S.range.to + 'Z'); return Math.max(a, Math.min(h - 3600000, a + f * (b - a))); }
function drawTimeline() {
  const cv = $('tl'); if (!S.range) return;
  const W = cv.clientWidth, H = cv.clientHeight; cv.width = W * devicePixelRatio; cv.height = H * devicePixelRatio;
  const g = cv.getContext('2d'); g.scale(devicePixelRatio, devicePixelRatio); g.clearRect(0, 0, W, H);
  const [a, b] = tlBounds(), X = t => 8 + (W - 16) * (t - a) / (b - a);
  g.fillStyle = '#18202b'; g.fillRect(8, 13, W - 16, 10);
  const hx = X(Date.parse(S.range.to + 'Z'));
  if (hx < W - 8) { g.fillStyle = '#2a1b1f'; g.fillRect(hx, 13, W - 8 - hx, 10); g.fillStyle = '#ff5c5c'; g.fillRect(hx - 1, 8, 2, 20);
    g.fillStyle = '#ff8a8a'; g.font = '10px Segoe UI'; g.fillText('holdout (zamknięty)', hx + 4, 35); }
  const m = modelById($('model').value);
  if (m) { const x0 = X(Date.parse(m.train_from + 'T00:00Z')), x1 = X(Date.parse(m.train_to + 'T00:00Z'));
    g.fillStyle = '#3c2f55'; g.fillRect(x0, 13, x1 - x0, 10); g.fillStyle = '#c792ea'; g.font = '10px Segoe UI';
    g.fillStyle = '#e9d5ff'; g.font = '9px Segoe UI'; g.fillText('okres treningu wybranego modelu', x0 + 4, 21.5); }
  g.fillStyle = '#7d8a9c'; g.font = '10px Segoe UI';
  for (let d = new Date(a); d < b; d.setUTCMonth(d.getUTCMonth() + 1)) {
    const t = Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), 1); if (t < a) continue;
    g.fillRect(X(t), 10, 1, 14); g.fillText(new Date(t).toISOString().slice(0, 7), X(t) + 2, 9);
  }
  g.fillText('dane ' + S.range.from.slice(0, 10) + ' → ' + (S.range.data_to || S.range.to).slice(0, 10) + ' · wybór startu tylko przed holdoutem (' + S.range.to.slice(0, 10) + ')', 10, 35);
  g.fillStyle = '#f6d55c'; g.fillText('▮ start i horyzont', Math.min(W - 110, hx - 230), 35);
  const t0 = Date.parse($('t0').value + 'Z');
  if (t0) { const t1 = Math.min(b, Math.floor(t0 / DAY) * DAY + (+$('days').value) * DAY);
    g.fillStyle = '#f6d55c55'; g.fillRect(X(t0), 12, Math.max(2, X(t1) - X(t0)), 10);
    g.fillStyle = '#f6d55c'; g.fillRect(X(t0) - 1, 6, 3, 22); }
  if (S.live && S.ov && S.ov.t.length) { g.fillStyle = '#4da3ff'; g.fillRect(X(S.ov.t[S.cur]) - 1, 8, 2, 18); }
}
async function listReplays() {
  const r = await api('/api/replays');
  $('replays').innerHTML = '<option value="">— zapisane replaye —</option>' + r.replays.map(x => {
    const m = modelByPath(x.ckpt);
    const nm = m ? `${m.version}, ziarno ${m.seed}, ${m.stage}` : x.ckpt.split(/[\\/]runs[\\/]/).pop();
    return `<option value="${x.id}">${x.start.replace('T', ' ')} → ${x.end.replace('T', ' ')} · ${nm}</option>`; }).join('');
}

// ------------------------------------------------------------------------------------------- live mode
function resetData(meta) {
  setPlay(false);
  S.meta = meta; S.stepCache.clear(); S.layer = null; S.heat = null; S.unit = null; S.cur = 0;
  S.ov = {t: [], open: [], high: [], low: [], close: [], volume: [], mark: [], equity: [], exposure: [], pos_btc: [], pnl: [],
    fees_cum: [], funding_cum: [], reward: [], sl: [], tp: [], lev: [], value: [], kind: [], n_fills: [], act_status: [], active: []};
  S.ev = {t_ms: [], kind: [], side: [], px: [], sz: [], fee: [], code: [], fill_kind: [], step: []};
  S.details = []; S.acts = {}; S.fills = []; S.decisions = []; S.n = 0; S.xs = []; S.liveDone = false;
}
async function startLive() {
  const body = {model: $('model').value, t0: $('t0').value, days: +$('days').value};
  setPlay(false); $('liveBtn').disabled = true;
  try {
    const {sid} = await api('/api/live', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
    let st;
    for (;;) {
      st = await api(`/api/live/${sid}/status`);
      if (st.state === 'ready') break;
      if (st.state === 'error') throw new Error(st.error);
      $('status').textContent = `przygotowanie danych rynku i modelu… ${(100 * st.progress).toFixed(0)} % (pierwszy raz dla danego dnia może trwać ok. minuty)`;
      await new Promise(r => setTimeout(r, 700));
    }
    S.live = sid; S.rid = null; resetData(st.meta);
    const m = st.meta.model;
    $('status').textContent = `NA ŻYWO: ${m.study} · ${m.version}, ziarno ${m.seed} · start ${st.meta.t0.replace('T', ' ')} UTC ze 100 USDC · dane do ${st.meta.end.replace('T', ' ')}` +
      (st.meta.in_training_period ? ' · UWAGA: ten moment leży w okresie treningu modelu' : ' · poza okresem treningu');
    drawChart(); drawNet();
    await fetchNext(30); seek(0); setPlay(true);
  } catch (e) { $('status').textContent = 'błąd: ' + e.message; }
  finally { $('liveBtn').disabled = false; }
}
async function fetchNext(n) {
  if (!S.live || S.fetching || S.liveDone) return;
  S.fetching = true;
  try {
    const r = await api(`/api/live/${S.live}/next?n=${n}`);
    appendBatch(r);
  } finally { S.fetching = false; }
}
function appendBatch(r) {
  const k0 = S.ov.t.length;
  for (const k in r.rows) S.ov[k].push(...r.rows[k]);
  S.details.push(...r.details);
  for (const L in r.acts) { if (!S.acts[L]) S.acts[L] = []; S.acts[L].push(...r.acts[L]); }
  const KEEP = 4320;                                   // activations of the last 3 days kept in the browser
  for (const L in S.acts) if (S.acts[L].length > KEEP) for (let i = S.acts[L].length - KEEP - 1; i >= 0 && S.acts[L][i]; i--) S.acts[L][i] = null;
  const e = r.events;
  for (let i = 0; i < e.kind.length; i++) {
    for (const k in S.ev) S.ev[k].push(e[k][i]);
    if (e.kind[i] === 3 || e.kind[i] === 5) S.fills.push({t: e.t_ms[i], px: e.px[i], sz: e.sz[i], side: e.side[i], fee: e.fee[i], step: e.step[i], kind: e.kind[i], fk: e.fill_kind[i]});
  }
  r.rows.active.forEach((a, j) => { if (a) S.decisions.push(k0 + j); });
  S.n = S.ov.t.length; S.liveDone = r.done;
  $('slider').max = Math.max(0, S.n - 1);
  extendChart(k0);
}
function stepForward(k) {
  if (S.cur + k < S.n) { seek(S.cur + k); return; }
  if (S.live && !S.liveDone) fetchNext(Math.max(k, 10)).then(() => seek(Math.min(S.n - 1, S.cur + k)));
}
async function saveLive() {
  if (!S.live) { $('status').textContent = 'zapisać można sesję na żywo'; return; }
  const r = await api(`/api/live/${S.live}/save`);
  await listReplays(); $('status').textContent = `zapisano replay ${r.replay}`;
}

// ------------------------------------------------------------------------------------------------ load
async function load(rid) {
  setPlay(false);
  $('status').textContent = 'wczytywanie…';
  S.live = null; S.rid = rid; S.stepCache.clear(); S.layer = null; S.heat = null;
  const [m, ov, ev] = await Promise.all([api(`/api/r/${rid}/meta`), api(`/api/r/${rid}/overview`), api(`/api/r/${rid}/events`)]);
  S.meta = m; S.ov = ov; S.ev = ev;
  S.n = ov.t.length;
  S.fills = [];
  for (let i = 0; i < ev.kind.length; i++) if (ev.kind[i] === 3 || ev.kind[i] === 5)
    S.fills.push({i, t: ev.t_ms[i], px: ev.px[i], sz: ev.sz[i], side: ev.side[i], fee: ev.fee[i], step: ev.step[i], kind: ev.kind[i], fk: ev.fill_kind[i]});
  S.decisions = ov.active.map((a, i) => a ? i : -1).filter(i => i >= 0);
  $('slider').max = S.n - 1;
  const md = modelByPath(m.ckpt);
  const v = m.verify ? ` · zgodny ze zwykłą ewaluacją: ${m.verify.passed ? 'tak' : 'NIE'}` : '';
  $('status').textContent = `ZAPISANY REPLAY: ${md ? `${md.version}, ziarno ${md.seed}, ${md.stage}` : m.ckpt} · ${m.start.replace('T', ' ')} → ${m.end.replace('T', ' ')} UTC · ` +
    `${m.mode === 'slice' ? 'wycinek rachunku ewaluacji' : 'świeży rachunek'} · ${S.n} decyzji · ${S.fills.length} transakcji${v}`;
  if (md) { $('model').value = md.id; showModel(); }
  drawChart(); drawNet();
  seek(S.fills.length ? S.fills[0].step : 0);
}

// ----------------------------------------------------------------------------------------------- chart
function candleData(i0, i1) {
  const ov = S.ov, n = i1 - i0, b = Math.max(1, Math.ceil(n / 900));
  const x = [], o = [], h = [], l = [], c = [], v = [];
  for (let s = i0; s < i1; s += b) {
    let oo = null, hh = -Infinity, ll = Infinity, cc = null, vv = 0;
    for (let k = s; k < Math.min(i1, s + b); k++) {
      if (ov.open[k] == null) continue;
      if (oo == null) oo = ov.open[k];
      hh = Math.max(hh, ov.high[k]); ll = Math.min(ll, ov.low[k]); cc = ov.close[k]; vv += ov.volume[k];
    }
    x.push(ts(ov.t[s] + b * 30000)); o.push(oo); h.push(oo == null ? null : hh); l.push(oo == null ? null : ll); c.push(cc); v.push(vv);
  }
  return {x, o, h, l, c, v, b};
}
function idxOf(ms) { const t = S.ov.t; let lo = 0, hi = t.length - 1; while (lo < hi) { const m = (lo + hi + 1) >> 1; if (t[m] <= ms) lo = m; else hi = m - 1; } return lo; }
// panels of the main chart: [title, domain]; trace order fixed (indices used by extendChart / refreshView)
const PANELS = [['Cena BTC: świece 1 min, mark (fiolet), SL (czerwona kropk.), TP (zielona kropk.), transakcje ▲▼', [0.47, 1]],
  ['Wolumen rynku (BTC / min)', [0.385, 0.455]],
  ['Kapitał konta (USD) — linia przerywana = start 100 USD', [0.255, 0.37]],
  ['Ekspozycja = pozycja × mark / kapitał (dodatnia long, ujemna short)', [0.145, 0.24]],
  ['Koszty narastająco (USD): prowizje (pomarańcz.), funding (niebieski; ujemny = zapłacony)', [0.06, 0.13]],
  ['Zmiana kapitału w minucie (USD)', [0.0, 0.045]]];
function drawChart() {
  const ov = S.ov, x = ov.t.map(t => ts(t + 60000));       // step values are taken at t_after = decision + 1 min
  S.xs = x;
  const nz = a => a.map(v => v ? v : null);
  const fl = S.fills;
  const traces = [
    {type: 'candlestick', x: [], open: [], high: [], low: [], close: [], name: 'świece', yaxis: 'y',
     increasing: {line: {color: '#2ecc71', width: 1}, fillcolor: '#2ecc71'}, decreasing: {line: {color: '#ff5c5c', width: 1}, fillcolor: '#ff5c5c'}, hoverinfo: 'x+y'},
    {type: 'scattergl', mode: 'lines', x, y: ov.mark, name: 'mark', line: {color: '#c792ea', width: 1}, yaxis: 'y'},
    {type: 'scattergl', mode: 'lines', x, y: nz(ov.sl), name: 'SL', line: {color: '#ff5c5c', width: 1.4, dash: 'dot', shape: 'hv'}, yaxis: 'y', connectgaps: false},
    {type: 'scattergl', mode: 'lines', x, y: nz(ov.tp), name: 'TP', line: {color: '#2ecc71', width: 1.4, dash: 'dot', shape: 'hv'}, yaxis: 'y', connectgaps: false},
    {type: 'scatter', mode: 'markers', x: fl.map(f => ts(f.t)), y: fl.map(f => f.px), name: 'transakcja', yaxis: 'y', customdata: fl.map(f => f.step),
     marker: {size: 11, symbol: fl.map(f => f.side > 0 ? 'triangle-up' : 'triangle-down'), color: fl.map(f => f.side > 0 ? '#2ecc71' : '#ff5c5c'),
       line: {color: '#fff', width: 1}},
     text: fl.map(f => `${f.kind === 5 ? 'LIKWIDACJA ' : ''}${f.side > 0 ? 'BUY' : 'SELL'} ${fmt(f.sz, 5)} BTC @ ${fmt(f.px, 1)}<br>prowizja ${fmt(f.fee, 4)} USD · decyzja ${f.step}`), hoverinfo: 'text'},
    {type: 'bar', x: [], y: [], name: 'wolumen', yaxis: 'y2', marker: {color: '#5b6b80'}},
    {type: 'scattergl', mode: 'lines', x, y: ov.equity, name: 'kapitał', yaxis: 'y3', line: {color: '#4da3ff', width: 1.6}},
    {type: 'scattergl', mode: 'lines', x, y: ov.exposure, name: 'ekspozycja', yaxis: 'y4', line: {color: '#f6d55c', width: 1.3, shape: 'hv'}},
    {type: 'scattergl', mode: 'lines', x, y: ov.fees_cum, name: 'prowizje', yaxis: 'y5', line: {color: '#ffa53d', width: 1.3}},
    {type: 'scattergl', mode: 'lines', x, y: ov.funding_cum, name: 'funding', yaxis: 'y5', line: {color: '#82aaff', width: 1.3}},
    {type: 'bar', x, y: ov.reward, name: 'zmiana kapitału', yaxis: 'y6', marker: {color: ov.reward.map(r => r >= 0 ? '#2ecc71' : '#ff5c5c')}},
  ];
  const eq0 = S.meta.equity0_usd || 100;
  const shapes = [cursorShape(ov.t[0] || 0)];
  PANELS.forEach(([, d], k) => shapes.push({type: 'rect', xref: 'paper', yref: 'paper', x0: 0, x1: 1, y0: d[0], y1: d[1],
    fillcolor: k % 2 ? '#141b25' : '#10161e', line: {color: '#2c394b', width: 1}, layer: 'below'}));
  shapes.push({type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y3', y0: eq0, y1: eq0, line: {color: '#9fb3c8', width: 1, dash: 'dash'}});
  const lay = {...DARK, showlegend: false, dragmode: 'pan', hovermode: 'closest', uirevision: S.rid || S.live,
    plot_bgcolor: 'rgba(0,0,0,0)', bargap: 0.1,
    xaxis: {type: 'date', rangeslider: {visible: false}, gridcolor: '#1c2430', anchor: 'y6'}, shapes,
    annotations: PANELS.map(([t, d]) => ({text: t, xref: 'paper', yref: 'paper', x: 0.003, y: d[1] - 0.004, xanchor: 'left', yanchor: 'top',
      showarrow: false, font: {size: 10.5, color: '#c3cedb'}, bgcolor: '#0b0f14cc', borderpad: 2})),
    margin: {l: 64, r: 10, t: 4, b: 34}};
  PANELS.forEach(([, d], k) => {
    lay['yaxis' + (k ? k + 1 : '')] = {domain: d, gridcolor: '#1f2936', zeroline: k >= 3, zerolinecolor: '#8796a8', zerolinewidth: 1,
      tickfont: {size: 9.5}, autorange: false, fixedrange: true, nticks: k ? 3 : 8};
  });
  Plotly.newPlot('chart', traces, lay, {responsive: true, scrollZoom: true, displaylogo: false});
  const el = $('chart');
  el.on('plotly_click', ev => {
    setPlay(false);
    const pf = ev.points.find(q => q.curveNumber === 4);
    if (pf) { seek(pf.customdata); highlightFill(pf.pointIndex); return; }
    const p = ev.points[0], tx = pms(p.x);
    let best = -1, bd = Infinity;
    S.fills.forEach((f, k) => { const d = Math.abs(f.t - tx); if (d < bd) { bd = d; best = k; } });
    if (best >= 0 && bd <= 90000 && p.yaxis && p.yaxis._id === 'y' && Math.abs(S.fills[best].px - p.y) / p.y < 0.002) {
      seek(S.fills[best].step); highlightFill(best); return;
    }
    seek(idxOf(tx - 60000));
  });
  el.on('plotly_relayouting', () => { if ($('follow').checked) $('follow').checked = false; });   // user drags / zooms
  el.on('plotly_relayout', ev => {
    if (S.autoRange || ev['xaxis.range[0]'] === undefined) return;
    $('follow').checked = false;
    fitView();
  });
  S.chartReady = true;
  S.viewT = 0;
  seek(S.cur, true);
}
// live mode: new decisions -> data of the line traces; candles / ranges follow in refreshView
function extendChart(k0) {
  if (!S.chartReady) return;
  const ov = S.ov, el = $('chart'), nz = a => a.map(v => v ? v : null);
  S.xs = (S.xs || []).slice(0, k0).concat(ov.t.slice(k0).map(t => ts(t + 60000)));
  const ser = [ov.mark, nz(ov.sl), nz(ov.tp), ov.equity, ov.exposure, ov.fees_cum, ov.funding_cum, ov.reward];
  Plotly.restyle(el, {x: ser.map(() => S.xs), y: ser}, [1, 2, 3, 6, 7, 8, 9, 10]);
  Plotly.restyle(el, {'marker.color': [ov.reward.map(r => r >= 0 ? '#2ecc71' : '#ff5c5c')]}, [10]);
  const fl = S.fills;
  Plotly.restyle(el, {x: [fl.map(f => ts(f.t))], y: [fl.map(f => f.px)], customdata: [fl.map(f => f.step)],
    'marker.symbol': [fl.map(f => f.side > 0 ? 'triangle-up' : 'triangle-down')], 'marker.color': [fl.map(f => f.side > 0 ? '#2ecc71' : '#ff5c5c')],
    text: [fl.map(f => `${f.kind === 5 ? 'LIKWIDACJA ' : ''}${f.side > 0 ? 'BUY' : 'SELL'} ${fmt(f.sz, 5)} BTC @ ${fmt(f.px, 1)}<br>prowizja ${fmt(f.fee, 4)} USD · decyzja ${f.step}`)]}, [4]);
}
function cursorShape(t) { return {type: 'line', xref: 'x', yref: 'paper', x0: ts(t + 60000), x1: ts(t + 60000), y0: 0, y1: 1, line: {color: '#f6d55c', width: 1.2}}; }
function highlightFill(k) { Plotly.restyle('chart', {'marker.size': [S.fills.map((_, i) => i === k ? 17 : 11)]}, [4]); }
// min / max of a series over visible indices [i0, i1)
function span(arrs, i0, i1) {
  let lo = Infinity, hi = -Infinity;
  for (const a of arrs) for (let k = i0; k < i1; k++) { const v = a[k]; if (v == null || !Number.isFinite(v) || v === 0 && a.zeroIsNull) continue; if (v < lo) lo = v; if (v > hi) hi = v; }
  return lo <= hi ? [lo, hi] : null;
}
function padR(r, f = 0.06, minW = 1e-9) { if (!r) return [0, 1]; let [a, b] = r; if (b - a < minW) { const m = (a + b) / 2; a = m - minW / 2; b = m + minW / 2; } const w = b - a; return [a - w * f, b + w * f]; }
// x range of the view for the cursor time t (ms of decision), then candles + y ranges of the visible part
function viewRange(t) {
  const w = +$('win').value, ov = S.ov, a0 = ov.t[0] + 60000, b0 = ov.t[Math.max(0, S.n - 1)] + 60000;
  if (!w) return [a0, Math.max(b0, a0 + 3600000)];
  return [t + 60000 - 0.8 * w, t + 60000 + 0.2 * w];
}
function fitView(range) {
  const el = $('chart'), ov = S.ov;
  if (!S.chartReady || !S.n) return;
  const r = range || el.layout.xaxis.range.map(pms);
  const i0 = Math.max(0, idxOf(r[0] - 60000)), i1 = Math.min(S.n, idxOf(r[1] - 60000) + 1);
  const c = candleData(i0, i1);
  // price: candles; SL / TP / mark included unless they would squeeze the candles more than 2.5x
  const lows = c.l.filter(v => v != null), highs = c.h.filter(v => v != null);
  let pr = lows.length ? [Math.min(...lows), Math.max(...highs)] : span([ov.mark], i0, i1);
  if (pr) {
    const sl = ov.sl.map(v => v || null), tp = ov.tp.map(v => v || null);
    const all = span([sl, tp, ov.mark], i0, i1);
    if (all) { const u = [Math.min(pr[0], all[0]), Math.max(pr[1], all[1])]; if (u[1] - u[0] <= 2.5 * Math.max(pr[1] - pr[0], pr[1] * 1e-4)) pr = u; }
  }
  const eq0 = S.meta.equity0_usd || 100;
  const eqR = span([ov.equity], i0, i1);
  const ex = span([ov.exposure], i0, i1) || [0, 0];
  const co = span([ov.fees_cum, ov.funding_cum], i0, i1) || [0, 0];
  const rw = span([ov.reward], i0, i1) || [0, 0], rm = Math.max(Math.abs(rw[0]), Math.abs(rw[1]), 0.1);
  const vm = Math.max(1e-6, ...c.v.filter(v => v != null));
  const upd = {'xaxis.range': [ts(r[0]), ts(r[1])],
    'yaxis.range': padR(pr, 0.06, (pr ? pr[1] : 1) * 1e-4),
    'yaxis2.range': [0, vm * 1.1],
    'yaxis3.range': padR(eqR, 0.08, 2),
    'yaxis4.range': padR([Math.min(0, ex[0]), Math.max(0, ex[1])], 0.1, 2),
    'yaxis5.range': padR([Math.min(0, co[0]), Math.max(0, co[1])], 0.1, 0.2),
    'yaxis6.range': [-rm * 1.1, rm * 1.1]};
  S.autoRange = true;
  Plotly.restyle(el, {x: [c.x, c.x], open: [c.o, null], high: [c.h, null], low: [c.l, null], close: [c.c, null], y: [null, c.v]}, [0, 5]);
  Plotly.relayout(el, upd).then(() => { S.autoRange = false; });
}
let viewLast = 0, viewPend = null;
function refreshView(t, force) {           // at most ~6 relayouts per second while playing
  const now = performance.now();
  const go = () => {
    viewLast = performance.now();
    const el = $('chart');
    const tt = S.ov.t[S.cur];
    let r = null;
    if ($('follow').checked) r = viewRange(tt);
    else if (el.layout.xaxis.range) {
      const [a, b] = el.layout.xaxis.range.map(pms), x = tt + 60000;
      r = (x < a || x > b) ? [x - 0.8 * (b - a), x + 0.2 * (b - a)] : [a, b];
    } else r = viewRange(tt);
    fitView(r);
  };
  if (force || !S.playing || now - viewLast > 160) { clearTimeout(viewPend); go(); return; }
  clearTimeout(viewPend); viewPend = setTimeout(go, 170);
}
function drawAccount(i) {
  const ov = S.ov, eq0 = S.meta.equity0_usd || 100, sgn = v => v > 0 ? 'pos' : v < 0 ? 'neg' : '';
  const pos = ov.pos_btc[i], pnl = ov.pnl[i], exv = ov.exposure[i];
  const side = pos > 0 ? 'LONG' : pos < 0 ? 'SHORT' : 'brak pozycji';
  const cell = (lab, val, cls = '', wide = false) => `<div${wide ? ' class="wide"' : ''}><span>${lab}</span><b class="${cls}">${val}</b></div>`;
  $('acc').innerHTML = [
    cell('kapitał', fmt(ov.equity[i], 2) + ' USD'),
    cell('wynik od startu', (pnl >= 0 ? '+' : '') + fmt(pnl, 2) + ' USD (' + (pnl >= 0 ? '+' : '') + fmt(100 * pnl / eq0, 1) + ' %)', sgn(pnl)),
    cell('pozycja', pos ? `${side} ${fmt(Math.abs(pos), 5)} BTC` : side, sgn(pos)),
    cell('ekspozycja / dźwignia', `${fmt(exv, 2)}× · ${ov.lev[i]}×`, sgn(exv)),
    cell('SL', ov.sl[i] ? fmt(ov.sl[i], 1) : '—', ov.sl[i] ? 'neg' : 'dim'),
    cell('TP', ov.tp[i] ? fmt(ov.tp[i], 1) : '—', ov.tp[i] ? 'pos' : 'dim'),
    cell('prowizje razem', fmt(ov.fees_cum[i], 3) + ' USD'),
    cell('funding razem', (ov.funding_cum[i] >= 0 ? '+' : '') + fmt(ov.funding_cum[i], 3) + ' USD', sgn(ov.funding_cum[i])),
    cell('mark', fmt(ov.mark[i], 1) + ' USD', '', true),
  ].join('');
}

// ----------------------------------------------------------------------------------------------- cursor
function seek(i, force) {
  if (!S.ov || !S.n) return;
  i = Math.max(0, Math.min(S.n - 1, i | 0));
  S.cur = i; $('slider').value = i; $('stepNo').textContent = `decyzja ${i + 1} / ${S.n}`;
  const t = S.ov.t[i];
  $('clock').textContent = iso(t) + ' UTC';
  if (S.chartReady) {
    Plotly.relayout($('chart'), {'shapes[0].x0': ts(t + 60000), 'shapes[0].x1': ts(t + 60000)});
    refreshView(t, force);
  }
  drawAccount(i);
  requestStep(i);
  netThrottle(i);
}
let netLast = 0, netPend = null;
function netThrottle(i) {                       // redraw at most ~8 times per second while playing
  const now = performance.now();
  if (!S.playing || now - netLast > 120) { netLast = now; drawNetCanvas(i); return; }
  clearTimeout(netPend); netPend = setTimeout(() => { netLast = performance.now(); drawNetCanvas(S.cur); }, 130);
}
function jump(list, dir) {
  setPlay(false);
  if (!list.length) return;
  if (dir > 0) { const n = list.find(s => s > S.cur); if (n != null) seek(n); }
  else { let p = null; for (const s of list) { if (s < S.cur) p = s; else break; } if (p != null) seek(p); }
}
let playT = null;
function setPlay(on) {
  S.playing = on; $('play').textContent = on ? '⏸ Pauza' : '▶ Play';
  if (playT) { clearInterval(playT); playT = null; }
  if (on) {
    let last = performance.now(), acc = 0;
    playT = setInterval(() => {
      const now = performance.now(); acc += (now - last) / 1000 * +$('speed').value; last = now;
      const k = Math.floor(acc); if (k <= 0) return;
      if (S.live) {                       // live: the server computes the next decisions only while playing
        if (S.cur + k > S.n - 1) {
          if (S.liveDone) { seek(S.n - 1); setPlay(false); $('status').textContent += ' · koniec danych sesji'; return; }
          fetchNext(Math.min(500, Math.max(10, Math.ceil(+$('speed').value * 0.6))));
          acc = Math.min(acc, 3); return;                 // wait for the data
        }
        acc -= k; seek(S.cur + k); drawTimeline();
        if (S.n - S.cur < +$('speed').value) fetchNext(Math.min(500, Math.max(10, Math.ceil(+$('speed').value * 0.6))));
        return;
      }
      acc -= k;
      if (S.cur + k >= S.n - 1) { seek(S.n - 1); setPlay(false); return; }
      seek(S.cur + k);
    }, 60);
  }
}

// -------------------------------------------------------------------------------------- decision panel
async function requestStep(i) {
  const tok = ++S.lastStepReq;
  let d = S.live ? S.details[i] : S.stepCache.get(i);
  if (S.live && d && d.input === undefined) d.input = S.acts['actor.input'] && S.acts['actor.input'][i];
  if (!d && !S.live) {
    if (S.playing) await new Promise(r => setTimeout(r, 120));
    if (tok !== S.lastStepReq) return;
    try { d = await api(`/api/r/${S.rid}/step?i=${i}`); } catch (e) { return; }
    S.stepCache.set(i, d); if (S.stepCache.size > 400) S.stepCache.delete(S.stepCache.keys().next().value);
  }
  if (tok !== S.lastStepReq || !d) return;
  S.lastStep = d; drawStep(i, d);
}
function rejectName(c) { return (S.meta.reject_names[c] || (c ? 'kod ' + c : '')); }
function drawStep(i, d) {
  const m = S.meta, dl = m.delays_ms, t = d.t_before / 1e6;
  const fills = S.fills.filter(f => f.step === i);
  const evs = [];
  for (let k = 0; k < S.ev.kind.length; k++) if (S.ev.step[k] === i && S.ev.kind[k] !== 4) evs.push(k);
  $('times').innerHTML = [
    ['obserwacja (stan rynku i konta)', isoMs(t - dl.obs_delay)],
    ['decyzja aktora', isoMs(t)],
    ['dotarcie zlecenia na giełdę', isoMs(t + dl.action_latency)],
    ...evs.map(k => [`${EVK[S.ev.kind[k]] || S.ev.kind[k]}${S.ev.kind[k] === 3 ? ` ${S.ev.side[k] > 0 ? 'BUY' : 'SELL'} ${fmt(S.ev.sz[k], 5)} @ ${fmt(S.ev.px[k], 1)}` : ''}${S.ev.kind[k] === 1 ? ' (' + rejectName(S.ev.code[k]) + ')' : ''}`, isoMs(S.ev.t_ms[k])]),
    ['nagroda (stan konta)', isoMs(d.t_after / 1e6)],
  ].map(([a, b]) => `<div><span>${a}</span><span>${b}</span></div>`).join('');
  $('chosen').textContent = d.desc;
  $('vs').textContent = `V(s) = ${fmt(d.values, 4)}`;
  const kv = [['log π(a|s)', fmt(d.logp, 4)]];
  if (d.engine_values) {
    const e = d.engine_values, a = d.actions;
    kv.push(['akcja przed zaokrągleniem', `[${a.map(x => fmt(x, 4)).join(', ')}]`]);
    if (e.kind >= 2) kv.push(['rozmiar (ułamek dostępnego)', fmt(100 * e.frac, 3) + ' %']);
    kv.push(['dźwignia docelowa', e.lev + '×']);
    if (e.sl_kind === 2) kv.push(['SL odległość', fmt(e.sl_bps, 2) + ' bps']);
    if (e.tp_kind === 2) kv.push(['TP odległość', fmt(e.tp_bps, 2) + ' bps']);
  }
  $('chosenKv').innerHTML = kv.map(([a, b]) => `<span>${a}</span><b>${b}</b>`).join('');
  const ex = [['zlecenie', (m.status_names[d.act_status] || d.act_status) + (d.act_status === 4 ? ' — ' + rejectName(d.last_reject) : '')],
    ['żądane / wykonane', `${fmt(d.act_req_lots / 1e5, 5)} / ${fmt(d.act_fill_lots / 1e5, 5)} BTC`],
    ['nominał wykonania', fmt(d.act_fill_notional, 2) + ' USD'],
    ['dźwignia po kroku', d.lev_after + '×' + (d.lev_reject ? ' (zmiana odrzucona: ' + rejectName(d.lev_reject) + ')' : '')],
    ['SL', d.sl_set ? 'ustawiony ' + fmt(d.sl_px_set, 1) : d.sl_reject ? 'odrzucony: ' + rejectName(d.sl_reject) : d.sl_cancel ? 'anulowany' : (d.sl_px_end ? 'aktywny ' + fmt(d.sl_px_end, 1) : '—')],
    ['TP', d.tp_set ? 'ustawiony ' + fmt(d.tp_px_set, 1) : d.tp_reject ? 'odrzucony: ' + rejectName(d.tp_reject) : d.tp_cancel ? 'anulowany' : (d.tp_px_end ? 'aktywny ' + fmt(d.tp_px_end, 1) : '—')],
    ['wyzwolenia SL / TP', `${d.sl_n} / ${d.tp_n}`],
    ['pozycja przed → po', `${fmt(d.pos_before / 1e5, 5)} → ${fmt(d.pos_after / 1e5, 5)} BTC`],
    ['prowizje / funding', `${fmt(d.fees, 4)} / ${fmt(d.funding, 4)} USD`],
    ['nagroda ΔE', usd(d.equity_after - d.equity_before)], ['equity po', fmt(d.equity_after, 4) + ' USD']];
  $('exec').innerHTML = ex.map(([a, b]) => `<span>${a}</span><b>${b}</b>`).join('');
  drawProbs(d); drawCont(d); drawInputs(d);
}
function labels() {
  const m = S.meta;
  if (m.action_mode === 'continuous') return {order: ORDER_C, lev: [...Array(m.cont_spec.lev_max).keys()].map(k => k + 1 + '×'), sl: TPSL_C, tp: TPSL_C};
  const g = m.grid, f = g.size_fracs.map(x => Math.round(100 * x) + '%');
  return {order: ['NOOP', 'CLOSE', ...f.map(x => 'BUY ' + x), ...f.map(x => 'SELL ' + x)], lev: g.leverages.map(l => l + '×'),
    sl: ['KEEP', 'CANCEL', ...g.sl_bps.map(b => 'SET ' + b)], tp: ['KEEP', 'CANCEL', ...g.tp_bps.map(b => 'SET ' + b)]};
}
function bars(id, lab, p, chosen, title) {
  Plotly.react(id, [{type: 'bar', x: lab, y: p, marker: {color: p.map((_, k) => k === chosen ? '#f6d55c' : '#4da3ff')},
    hovertemplate: '%{x}: %{y:.4f}<extra></extra>'}],
    {...DARK, margin: {l: 34, r: 6, t: 16, b: 34}, title: {text: title, font: {size: 10}, x: 0.02, y: 0.97},
     yaxis: {range: [0, 1], gridcolor: '#1c2430'}, xaxis: {tickfont: {size: 8.5}}, bargap: 0.15}, {displayModeBar: false, responsive: true});
}
function drawProbs(d) {
  const L = labels(), a = d.actions;
  bars('pOrder', L.order, d.p_order, Math.round(a[0]), 'zlecenie');
  bars('pLev', L.lev, d.p_lev, Math.round(a[1]), 'dźwignia');
  const tl = [...L.sl.map(x => 'SL ' + x), ...L.tp.map(x => 'TP ' + x)];
  bars('pTpsl', tl, [...d.p_sl, ...d.p_tp], -1, 'SL | TP');
  const hi = [Math.round(a[2]), L.sl.length + Math.round(a[3])];
  Plotly.restyle('pTpsl', {'marker.color': [tl.map((_, k) => hi.includes(k) ? '#f6d55c' : (k < L.sl.length ? '#ff8a8a' : '#7fdbca'))]});
}
function lgamma(z) { // Lanczos
  const g = 7, c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
    12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - lgamma(1 - z);
  z -= 1; let x = c[0]; for (let i = 1; i < g + 2; i++) x += c[i] / (z + i);
  const t = z + g + 0.5; return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}
function betaPdf(u, a, b) { return Math.exp((a - 1) * Math.log(u) + (b - 1) * Math.log(1 - u) + lgamma(a + b) - lgamma(a) - lgamma(b)); }
function drawCont(d) {
  const m = S.meta;
  if (m.action_mode !== 'continuous') { $('contP').style.display = 'none'; return; }
  $('contP').style.display = '';
  const sp = m.cont_spec, a = d.actions, bt = d.betas, act = [a[0] >= 2, Math.round(a[2]) === 2, Math.round(a[3]) === 2];
  const map = [u => 100 * (sp.size_frac_min + u * (1 - sp.size_frac_min)),
    u => Math.exp(Math.log(sp.sl_bps_min) + u * (Math.log(sp.sl_bps_max) - Math.log(sp.sl_bps_min))),
    u => Math.exp(Math.log(sp.tp_bps_min) + u * (Math.log(sp.tp_bps_max) - Math.log(sp.tp_bps_min)))];
  const names = ['rozmiar %', 'SL bps', 'TP bps'], cols = ['#f6d55c', '#ff8a8a', '#7fdbca'];
  const tr = [], lay = {...DARK, margin: {l: 30, r: 6, t: 14, b: 28}, showlegend: false, grid: {rows: 1, columns: 3, pattern: 'independent'}};
  for (let j = 0; j < 3; j++) {
    const ax = j ? j + 1 : '', U = [...Array(120).keys()].map(k => 0.0005 + k * 0.999 / 119);
    const A = bt[2 * j], B = bt[2 * j + 1];
    tr.push({x: U.map(map[j]), y: U.map(u => betaPdf(u, A, B)), xaxis: 'x' + ax, yaxis: 'y' + ax, mode: 'lines',
      line: {color: act[j] ? cols[j] : '#3a4555', width: act[j] ? 1.6 : 1}, hoverinfo: 'skip'});
    if (act[j]) tr.push({x: [map[j](a[4 + j])], y: [betaPdf(a[4 + j], A, B)], xaxis: 'x' + ax, yaxis: 'y' + ax, mode: 'markers',
      marker: {color: '#fff', size: 7}, hovertemplate: `wybrano %{x:.3f}<extra></extra>`});
    lay['xaxis' + ax] = {type: j ? 'log' : 'linear', title: {text: names[j] + (act[j] ? '' : ' (nieaktywne)'), font: {size: 9}}, tickfont: {size: 8}, gridcolor: '#1c2430'};
    lay['yaxis' + ax] = {tickfont: {size: 8}, gridcolor: '#1c2430'};
  }
  Plotly.react('pCont', tr, lay, {displayModeBar: false, responsive: true});
}
function drawInputs(d) {
  if (!d.input) { $('inputs').innerHTML = '<span class="dim">brak</span>'; return; }
  const m = S.meta, names = m.input_names, nm = m.n_market, nt = m.n_t136, x = d.input;
  const f = $('inSearch').value.trim().toLowerCase();
  const fNames = k => k < nm ? names[k] : k < nm + nt ? 't136_h' + String(k - nm).padStart(2, '0') : names[k - nt];
  const rows = [];
  for (let k = 0; k < x.length; k++) rows.push({k, n: fNames(k), v: x[k], g: k < nm ? 'rynek' : k < nm + nt ? 't136' : 'konto'});
  let show = f ? rows.filter(r => r.n.toLowerCase().includes(f)) : [...rows.filter(r => r.g === 'konto'), ...rows.filter(r => r.g === 'rynek').sort((a, b) => Math.abs(b.v) - Math.abs(a.v)).slice(0, 40)];
  $('inputs').innerHTML = `<div class="dim" style="padding:2px 0 4px">${x.length} wejść (rynek ${nm} standaryzowanych, t136 ${nt}, konto ${x.length - nm - nt}); bez filtra: konto + 40 największych |z| rynku</div>` +
    '<table>' + show.map(r => `<tr><td class="dim">${r.g}</td><td class="n" title="${r.n}">${r.n}</td><td class="v ${r.v >= 0 ? 'pos' : 'neg'}">${fmt(r.v, 4)}</td></tr>`).join('') + '</table>';
  if (nt) {
    $('t136').style.display = '';
    const y = x.slice(nm, nm + nt);
    Plotly.react('t136', [{type: 'bar', x: y.map((_, k) => k), y, marker: {color: y.map(v => v >= 0 ? '#2ecc71' : '#ff5c5c')},
      hovertemplate: 't136_h%{x}: %{y:.4f}<extra></extra>'}],
      {...DARK, margin: {l: 30, r: 6, t: 14, b: 18}, title: {text: '87 wartości t136 podane PPO (B)', font: {size: 10}, x: 0.02}}, {displayModeBar: false, responsive: true});
  } else $('t136').style.display = 'none';
}

// ---------------------------------------------------------------------------- networks as neuron blocks
const NET = {layout: null, scale: {}, vals: {}, cache: new Map(), hover: null};
function drawNet() { NET.layout = null; NET.scale = {}; NET.cache.clear(); layoutNet(); drawNetCanvas(S.cur); }
function layoutNet() {
  const cv = $('netCv'), nets = (S.meta && S.meta.nets) || [];
  const W = cv.clientWidth, H = cv.clientHeight;
  const blocks = [], gapL = 10, gapN = 26, top = 24, bottom = 30;
  const nb = nets.reduce((a, n) => a + n.layers.length, 0);
  const weight = l => l.names ? 19 : Math.max(2.5, Math.sqrt(l.units));   // named outputs: room for labels
  const totW = nets.reduce((a, n) => a + n.layers.reduce((b, l) => b + weight(l), 0), 0);
  const avail = W - 16 - gapL * (nb - nets.length) - gapN * (nets.length - 1);
  let x = 8;
  nets.forEach((n, ni) => {
    const x0 = x;
    n.layers.forEach((l, li) => {
      const wb = Math.max(26, avail * weight(l) / totW), hb = H - top - bottom - 14;
      let cell = 2; const wg = l.names ? 22 : wb;          // named outputs: one narrow column + labels at its right
      for (let c = 22; c >= 2; c--) { const cols = Math.max(1, Math.floor(wg / c)); if (Math.ceil(l.units / cols) * c <= hb) { cell = c; break; } }
      const cols = Math.max(1, Math.min(l.units, Math.floor((l.names ? 22 : wb) / cell))), rows = Math.ceil(l.units / cols);
      const bw = cols * cell, bh = rows * cell, by = top + (hb - bh) / 2;
      blocks.push({...l, net: ni, x, y: by, w: bw, h: bh, cols, cell, wb});
      x += wb + (li < n.layers.length - 1 ? gapL : 0);
    });
    n.x0 = x0; n.x1 = x; x += gapN;
  });
  NET.layout = {blocks, nets, W, H};
  cv.onmousemove = ev => netHover(ev); cv.onmouseleave = () => { $('netTip').style.display = 'none'; };
}
async function netValues(i) {
  if (S.live) { const o = {}; for (const k in S.acts) o[k] = S.acts[k][i]; return o; }
  if (NET.cache.has(i)) return NET.cache.get(i);
  const v = await api(`/api/r/${S.rid}/actstep?i=${i}`);
  NET.cache.set(i, v); if (NET.cache.size > 300) NET.cache.delete(NET.cache.keys().next().value);
  return v;
}
function colorOf(v, sc) {
  if (v == null || Number.isNaN(v)) return '#222a35';
  if (sc === 'prob') { const t = Math.max(0, Math.min(1, v)); return `rgb(${40 + 215 * t},${40 + 175 * t},${50})`; }
  const t = Math.max(-1, Math.min(1, v / sc)), a = Math.abs(t);
  return t >= 0 ? `rgb(${30 + 225 * a},${30 + 60 * a},${40 + 10 * a})` : `rgb(${30 + 20 * a},${40 + 110 * a},${50 + 205 * a})`;
}
function layerScale(b, x) {
  if (b.scale === 'prob') return 'prob';
  if (b.scale === 'z') return 3;
  if (b.title && b.title.includes('Tanh')) return 1;
  const a = x.map(v => Math.abs(v || 0)).sort((p, q) => p - q), p95 = a[Math.floor(0.95 * (a.length - 1))] || 1;
  const old = NET.scale[b.key];
  NET.scale[b.key] = old ? 0.9 * old + 0.1 * p95 : p95;      // slowly adapting scale: colours stay comparable in time
  return Math.max(1e-6, NET.scale[b.key]);
}
let netTok = 0;
async function drawNetCanvas(i) {
  if (!S.meta || !S.n) return;
  const tok = ++netTok;
  const vals = await netValues(i);
  if (tok !== netTok) return;
  NET.vals = vals;
  const cv = $('netCv');
  if (!NET.layout || NET.layout.W !== cv.clientWidth || NET.layout.H !== cv.clientHeight) layoutNet();
  const {blocks, nets, W, H} = NET.layout;
  cv.width = W * devicePixelRatio; cv.height = H * devicePixelRatio;
  const g = cv.getContext('2d'); g.scale(devicePixelRatio, devicePixelRatio);
  g.fillStyle = '#121821'; g.fillRect(0, 0, W, H);
  g.font = '11px Segoe UI'; g.fillStyle = '#d7dee8';
  nets.forEach(n => { g.fillText(n.name, n.x0, 13); });
  const byKey = {};
  for (const b of blocks) {
    byKey[b.key] = b;
    const x = vals[b.key], sc = x ? layerScale(b, x) : 1;
    for (let u = 0; u < b.units; u++) {
      const cx = b.x + (u % b.cols) * b.cell, cy = b.y + Math.floor(u / b.cols) * b.cell;
      g.fillStyle = colorOf(x ? x[u] : null, sc);
      g.fillRect(cx, cy, Math.max(1, b.cell - (b.cell > 3 ? 1 : 0)), Math.max(1, b.cell - (b.cell > 3 ? 1 : 0)));
    }
    if (b.segments) for (const [s0, s1, nm] of b.segments) if (nm === 't136') {
      g.strokeStyle = '#f6d55c'; g.lineWidth = 1;
      for (let u = s0; u < s1; u++) g.strokeRect(b.x + (u % b.cols) * b.cell + 0.5, b.y + Math.floor(u / b.cols) * b.cell + 0.5, b.cell - 1, b.cell - 1);
    }
    g.fillStyle = '#7d8a9c'; g.font = '9.5px Segoe UI';
    wrapText(g, `${b.title} · ${b.units}`, b.x, H - 26, Math.max(b.wb, 40));
    g.font = '10.5px Segoe UI';
    if (b.names) b.names.forEach((nm, u) => { g.fillStyle = '#d7dee8'; g.fillText(`${nm}: ${x ? (100 * x[u]).toFixed(0) + '%' : '—'}`, b.x + b.w + 5, b.y + b.cell * u + b.cell / 2 + 4); });
  }
  // arrows inside each network and from the 87 t136 signals into the actor input
  g.strokeStyle = '#4a5566'; g.fillStyle = '#4a5566';
  for (let k = 1; k < blocks.length; k++) if (blocks[k].net === blocks[k - 1].net) arrow(g, blocks[k - 1], blocks[k]);
  const sig = byKey['t136.block4'], inp = blocks.find(b => b.key === 'actor.input');
  if (sig && inp && S.meta.n_t136) { g.strokeStyle = '#f6d55c'; g.fillStyle = '#f6d55c'; curve(g, sig, inp, '87 sygnałów → wejście aktora'); }
  const d = S.live ? S.details[i] : S.lastStep;
  $('netInfo').textContent = d && d.t136_vs_agent_input_max_abs != null && !Number.isNaN(d.t136_vs_agent_input_max_abs)
    ? `sygnały t136 liczone na żywo vs podane agentowi: max |Δ| ${d.t136_vs_agent_input_max_abs.toExponential(1)}` : '';
}
function wrapText(g, t, x, y, w) {
  const words = t.split(' '); let line = '', yy = y;
  for (const wd of words) { const tt = line ? line + ' ' + wd : wd; if (g.measureText(tt).width > w && line) { g.fillText(line, x, yy); line = wd; yy += 10; } else line = tt; }
  g.fillText(line, x, yy);
}
function arrow(g, a, b) {
  const y = Math.min(a.y + a.h / 2, b.y + b.h / 2), x0 = a.x + a.wb - 2, x1 = b.x - 2;
  if (x1 - x0 < 4) return;
  g.beginPath(); g.moveTo(x0, y); g.lineTo(x1, y); g.stroke();
  g.beginPath(); g.moveTo(x1, y); g.lineTo(x1 - 5, y - 3); g.lineTo(x1 - 5, y + 3); g.fill();
}
function curve(g, a, b, label) {
  const x0 = a.x + a.w / 2, y0 = a.y + a.h, x1 = b.x + b.w / 2, y1 = b.y + b.h, yb = Math.max(y0, y1) + 8;
  g.lineWidth = 1.2; g.beginPath(); g.moveTo(x0, y0); g.bezierCurveTo(x0, yb, x1, yb, x1, y1); g.stroke();
  g.beginPath(); g.moveTo(x1, y1); g.lineTo(x1 - 4, y1 + 6); g.lineTo(x1 + 4, y1 + 6); g.fill();
  g.font = '10px Segoe UI'; g.fillText(label, (x0 + x1) / 2 - 70, yb + 11); g.lineWidth = 1;
}
function unitName(b, u) {
  const m = S.meta;
  if (b.names) return b.names[u];
  if (b.key === 't136.input') return m.input_names[u];
  if (b.key.endsWith('.input')) return u < m.n_market ? m.input_names[u] : u < m.n_market + m.n_t136 ? 'sygnał t136 #' + (u - m.n_market) : m.input_names[u - m.n_t136];
  if (b.key === 't136.block4') return 'sygnał t136 #' + u;
  if (b.segments) { const s = b.segments.find(([a, c]) => u >= a && u < c); if (s) return `${s[2]} #${u - s[0]}`; }
  return 'neuron #' + u;
}
function netHover(ev) {
  if (!NET.layout) return;
  const r = $('netCv').getBoundingClientRect(), x = ev.clientX - r.left, y = ev.clientY - r.top;
  const b = NET.layout.blocks.find(q => x >= q.x && x < q.x + q.w && y >= q.y && y < q.y + q.h);
  const tip = $('netTip');
  if (!b) { tip.style.display = 'none'; return; }
  const u = Math.floor((y - b.y) / b.cell) * b.cols + Math.floor((x - b.x) / b.cell);
  if (u >= b.units) { tip.style.display = 'none'; return; }
  const v = NET.vals[b.key] ? NET.vals[b.key][u] : null;
  tip.textContent = `${b.title}\n${unitName(b, u)}\nwartość: ${v == null ? '—' : Number(v).toFixed(4)}`;
  tip.style.display = 'block'; tip.style.left = Math.min(x + 14, r.width - 260) + 'px'; tip.style.top = Math.max(24, y - 10) + 'px';
}
window.addEventListener('resize', () => { NET.layout = null; drawNetCanvas(S.cur); });

// ------------------------------------------------------------------------------------------- order book
async function openBook() {
  setPlay(false);
  const prev = $('status').textContent;
  $('status').textContent = 'arkusz: odtwarzanie akcji w silniku…';
  try {
    const r = S.live ? await api(`/api/live/${S.live}/book?i=${S.cur}`) : await api(`/api/r/${S.rid}/book?i=${S.cur}`);
    if (S.live) listReplays();
    $('modalTtl').textContent = `Arkusz zleceń · ±10 min wokół decyzji ${S.cur + 1} (${iso(S.ov.t[S.cur])} UTC)`;
    $('frame').src = r.url; $('modal').style.display = 'block'; $('status').textContent = prev;
  } catch (e) { $('status').textContent = 'arkusz: ' + e.message; }
}
init();
