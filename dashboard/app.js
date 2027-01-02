// open-predico dashboard. Static: draws the JSON that build.py writes to data/. No framework.
"use strict";

const DATA = "data/";
const STEP = 900;
const MON = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(" ");
const WEEKDAYS = "Mon Tue Wed Thu Fri Sat Sun".split(" ");
const LABEL = { energy: "Energy", price: "Price", wind: "Wind", solar: "Solar", solar_be: "Solar" };
const cache = {};
const json = p =>
  (cache[p] ??= fetch(DATA + p).then(r => {
    if (!r.ok) throw new Error(`${p}: HTTP ${r.status}`);
    return r.json();
  }));
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const pad = v => String(v).padStart(2, "0");
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const minus = s => String(s).replace(/^-/, "−");
const f1 = v => (v == null || Number.isNaN(v) ? "–" : minus(v.toFixed(1)));
const f3 = v => (v == null || Number.isNaN(v) ? "–" : v.toFixed(3));
const pct = v => (v == null || Number.isNaN(v) ? "–" : `${Math.round(v * 100)}%`);
const mean = a => { let s = 0, n = 0; for (const v of a) if (v != null && !Number.isNaN(v)) { s += v; n++; } return n ? s / n : null; };
const fmtUTC = s => { const d = new Date(s * 1000); return `${d.getUTCDate()} ${MON[d.getUTCMonth()]} ${d.getUTCFullYear()}, ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())} UTC`; };
const fmtDay = key => { const [y, m, d] = key.split("-"); return `${+d} ${MON[+m - 1]} ${y}`; };

// Madrid calendar for a UTC second, cached per hour (offsets are whole hours). Berlin shares
// Madrid's offsets, so it serves the German markets too.
const MAD = new Intl.DateTimeFormat("en-CA", { timeZone: "Europe/Madrid", year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", hourCycle: "h23", weekday: "short" });
const hourCache = new Map();
function madrid(sec) {
  const h = Math.floor(sec / 3600);
  let v = hourCache.get(h);
  if (!v) {
    const p = Object.fromEntries(MAD.formatToParts(new Date(h * 3600e3)).map(x => [x.type, x.value]));
    v = { day: `${p.year}-${p.month}-${p.day}`, month: `${p.year}-${p.month}`, hour: +p.hour, wd: WEEKDAYS.indexOf(p.weekday) };
    hourCache.set(h, v);
  }
  return v;
}

// --- Charts: a registry so resizes and theme switches redraw every chart --------------------
const charts = new Set();
function mount(el, build, height) {
  const h = () => (typeof height === "function" ? height(el.clientWidth) : height);
  const c = { el, build: () => build(el.clientWidth || 600, h()), inst: null, h };
  c.inst = c.build();
  charts.add(c);
  new ResizeObserver(() => {
    if (!document.body.contains(el)) { c.inst?.destroy(); charts.delete(c); return; }
    if (el.clientWidth && c.inst) c.inst.setSize({ width: el.clientWidth, height: c.h() });
  }).observe(el);
  return c;
}
function redrawAll() {
  for (const c of charts) {
    if (!document.body.contains(c.el)) { charts.delete(c); continue; }
    const x = c.inst?.scales?.x;
    const keep = x && { min: x.min, max: x.max };
    c.inst?.destroy();
    c.inst = c.build();
    if (keep && c.keepX) c.inst.setScale("x", keep);
  }
}
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redrawAll);
new MutationObserver(redrawAll).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

function axisBase() {
  return {
    stroke: css("--ink-soft"), font: `11px ${css("--mono")}`, labelFont: `12px ${css("--sans")}`,
    grid: { stroke: css("--grid"), width: 1 }, ticks: { stroke: css("--grid"), width: 1, size: 4 },
  };
}
function timeValues(u, splits, ax, space, incr) {
  return splits.map(s => {
    const d = new Date(s * 1000), date = `${pad(d.getUTCDate())}-${pad(d.getUTCMonth() + 1)}`;
    if (incr >= 86400 * 25) return `${MON[d.getUTCMonth()]} ${d.getUTCFullYear()}`;
    if (incr >= 86400) return date;
    const hm = `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`;
    return d.getUTCHours() === 0 && d.getUTCMinutes() === 0 ? `${hm}\n${date}` : hm;
  });
}
const yValues = (u, s) => s.map(v => minus(Math.abs(v) >= 1000 ? Math.round(v).toLocaleString("en-GB") : +v.toFixed(2)));
function axes(yLabel, xValues = timeValues, xOpts = {}) {
  const a = axisBase();
  return [{ ...a, values: xValues, space: 64, size: 44, ...xOpts }, { ...a, label: yLabel, labelSize: yLabel ? 20 : 0, size: 58, values: yValues }];
}
const tzUTC = ts => uPlot.tzDate(new Date(ts * 1000), "Etc/UTC");

function tooltip(rows) {
  let tt;
  return {
    hooks: {
      init: u => { tt = document.createElement("div"); tt.className = "tt"; tt.hidden = true; u.over.appendChild(tt); },
      setCursor: u => {
        const { left, top, idx } = u.cursor;
        const html = idx == null || left < 0 ? null : rows(u, idx);
        if (!html) { tt.hidden = true; return; }
        tt.innerHTML = html;
        tt.hidden = false;
        const w = tt.offsetWidth, h = tt.offsetHeight, W = u.over.clientWidth, H = u.over.clientHeight;
        const x = left + 16 + w > W ? Math.max(0, left - 16 - w) : left + 16;
        tt.style.transform = `translate(${x}px, ${Math.min(Math.max(0, top - h / 2), Math.max(0, H - h))}px)`;
      },
    },
  };
}
const ttHTML = (title, rows) =>
  `<div class="t">${esc(title)}</div>` +
  rows.map(([c, k, v, dash]) => `<div class="r"><i style="background:${c};${dash ? "height:0;border-top:3px dotted " + c + ";background:none" : ""}"></i><span>${esc(k)}</span><span>${v}</span></div>`).join("");
// Default tooltip: every visible series with a `tt` label.
const seriesRows = fmtX => (u, idx) => {
  const rows = [];
  u.series.forEach((s, i) => { if (i && s.show && s.tt) { const v = u.data[i][idx]; if (v != null) rows.push([s._color, s.tt, f1(v)]); } });
  return rows.length ? ttHTML(fmtX(u.data[0][idx]), rows) : null;
};
function line(label, color, opts = {}) {
  return { label, tt: label, stroke: color, _color: color, width: 2, points: { show: false }, ...opts };
}
// Shades [start, end) spans (seconds) behind the series: the playground days.
function shade(spans) {
  return {
    hooks: {
      drawAxes: u => {
        const { left, top, width, height } = u.bbox;
        u.ctx.save(); u.ctx.fillStyle = css("--pg");
        for (const [a, b] of spans) {
          const x0 = Math.max(u.valToPos(a, "x", true), left), x1 = Math.min(u.valToPos(b, "x", true), left + width);
          if (x1 > x0) u.ctx.fillRect(x0, top, x1 - x0, height);
        }
        u.ctx.restore();
      },
    },
  };
}

function nowMarker(nowSec) {
  return {
    hooks: {
      drawAxes: u => {
        const { left, top, width, height } = u.bbox, x = Math.max(u.valToPos(nowSec, "x", true), left);
        if (x >= left + width) return;
        u.ctx.save(); u.ctx.fillStyle = css("--future"); u.ctx.fillRect(x, top, left + width - x, height); u.ctx.restore();
      },
      draw: u => {
        const { left, top, width, height } = u.bbox, x = u.valToPos(nowSec, "x", true), dpr = devicePixelRatio || 1;
        if (x < left || x > left + width) return;
        const ctx = u.ctx; ctx.save();
        ctx.strokeStyle = css("--ink-soft"); ctx.setLineDash([4 * dpr, 3 * dpr]); ctx.lineWidth = dpr;
        ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, top + height); ctx.stroke();
        const d = new Date(nowSec * 1000);
        ctx.fillStyle = css("--ink-soft"); ctx.font = `${10 * dpr}px ${css("--mono")}`;
        ctx.fillText(`NOW ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())} UTC`, x + 6 * dpr, top + 12 * dpr);
        ctx.restore();
      },
    },
  };
}
const chartHeight = w => Math.max(280, Math.min(440, w * 0.45));

// UI bits
function seg(id, options, value) {
  return `<div class="seg" role="group" id="${id}">${options.map(([v, l]) => `<button data-v="${v}" aria-pressed="${v === value}">${esc(l)}</button>`).join("")}</div>`;
}
function onSeg(root, id, fn) {
  const g = root.querySelector(`#${id}`);
  g?.addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return;
    g.querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", String(x === b)));
    fn(b.dataset.v);
  });
}
// The selected country and variable (COUNTRIES, below), merged: id = its data key (build.py
// MARKETS), name = "Spain mFRR energy", resources = [its Predico resource].
const mk = () => {
  const c = COUNTRIES.find(x => x.id === sel.c), v = c.vars.find(x => x.id === sel.v);
  return { ...c, ...v, c: c.id, v: v.id, id: v.data ?? c.data, name: `${c.name} ${v.name}`, resources: [v.resource] };
};
const shortsOf = (m, meta) => m.resources.map(r => meta.short[r]);
const targetSeg = (id, shorts, value) => (shorts.length > 1 ? seg(id, shorts.map(t => [t, LABEL[t]]), value) : "");
const kpi = (k, v, d = "", cls = "") => `<div class="kpi"><span class="k">${esc(k)}</span><span class="v">${v}</span><span class="d ${cls}">${d}</span></div>`;
const relClass = r => (r == null || Math.abs(r - 1) < 5e-4 ? "" : r < 1 ? "good" : "bad");
const relText = r => (r == null ? "no baseline" : `${f3(r)} × baseline`);

// Colours per model family, dash per variant: the same config always looks the same.
const FAMILY = [["slot_climatology", "--ink-soft"], ["t0", "--accent-ink"], ["chronos", "#3b6fd1"], ["timesfm", "#8a63d2"], ["timestral", "#d08a1e"], ["timeh2o", "#1f9a8a"], ["ciproto", "#7a8f2a"]];
const DASHES = [[], [7, 4], [2, 3], [10, 3, 2, 3], [4, 4], [1, 2]];
let CONFIGS = [];
function configStyle(name) {
  const fam = FAMILY.find(([p]) => name.startsWith(p));
  const color = fam ? (fam[1].startsWith("--") ? css(fam[1]) : fam[1]) : "#c2456b";
  const sibs = CONFIGS.filter(c => (fam ? c.startsWith(fam[0]) : !FAMILY.some(([p]) => c.startsWith(p))));
  return { color, dash: DASHES[Math.max(0, sibs.indexOf(name)) % DASHES.length] };
}
// A line swatch with the config's colour and dash, as in the charts.
const swatch = name => { const st = configStyle(name); return `<svg width="22" height="6" aria-hidden="true" style="flex:none"><line x1="0" x2="22" y1="3" y2="3" stroke="${st.color}" stroke-width="2.5" stroke-dasharray="${st.dash.join(" ")}"/></svg>`; };

// Config names as readable parts: t0gamma_cov_ecmwfd2_knmi_ctx90 -> t0-gamma, covariates, 90 d,
// IFS + ICON-D2 + KNMI. `wx` = the market's weather models (weather.json), what a plain `cov`
// config reads. Unknown parts land in `notes` as they are.
const MODEL_NAMES = [["wind_pair_t0_timestral_six", "t0-gamma + Timestral (wind pair)"], ["slot_climatology", "Climatology"], ["t0gamma", "t0-gamma"], ["t0chronos2", "t0-gamma + Chronos-2"], ["chronos2chronos3", "Chronos-2 + Chronos-3"], ["chronos2", "Chronos-2"], ["chronos3", "Chronos-3"], ["timesfm3", "TimesFM 3"], ["timestral5m", "Timestral 5M"], ["timeh2o", "TimeH2O (H2O.ai)"], ["ciproto", "CI Proto (Continuous Intelligence)"], ["elia", "Elia (TSO)"], ["entsoe", "TSO (ENTSO-E)"]];
const WX = { ecmwf: "IFS", icond2: "ICON-D2", knmi: "KNMI", aifs: "AIFS" };
const wxShort = name => name.replace("ECMWF ", "").replace("KNMI HARMONIE-AROME", "KNMI").replace("Météo-France ", "");
function parseConfig(name, wx = []) {
  const known = MODEL_NAMES.find(([p]) => name === p || name.startsWith(p + "_"));
  const parts = name.slice(known ? known[0].length : name.indexOf("_") + 1 || name.length).split("_").filter(Boolean);
  const r = { model: known ? known[1] : name.split("_")[0], cov: null, ctx: null, weather: null, notes: [] };
  let explicit = null;
  for (const p of parts) {
    let x;
    if (p === "cov" || p === "uni") r.cov = p === "cov";
    else if ((x = p.match(/^ctx(\d+)$/) ?? p.match(/^(\d+)d$/))) r.ctx = +x[1];
    else if (p === "ecmwfd2") (explicit ??= []).push("IFS", "ICON-D2");
    else if (WX[p]) (explicit ??= []).push(WX[p]);
    // WeatherNext 3 (weather.json lists it; callers drop it from wx): `wn3` = the market's models + WN3
    else if (p === "wn3") (explicit ??= wx.map(wxShort)).push("WN3");
    else if (p === "wn3only") explicit = ["WN3"];
    // the noX ablations predate KNMI and AIFS: IFS + ICON-D2 minus one
    else if (p === "noecmwf") explicit = ["ICON-D2"];
    else if (p === "noicond2") explicit = ["IFS"];
    else if (p === "cap") r.notes.push("+ PV capacity");
    else if ((x = p.match(/^o(\d\d)(\d\d)$/))) r.notes.push(`origin ${x[1]}:${x[2]}`);
    else if ((x = p.match(/^no(\d+)$/))) r.notes.push(`without ESIOS ${x[1]}`);
    else if ((x = p.match(/^dayahead(\d+)h$/))) r.notes.push(`issued ${x[1]}:00 D-1`);
    else if (p === "a69") r.notes.push("day-ahead (A69)");
    else r.notes.push(p);
  }
  if (r.cov) r.weather = explicit ?? wx.map(wxShort);
  return r;
}
const cfgLabel = (name, wx) => {
  const p = parseConfig(name, wx);
  return [p.model, p.cov == null ? "" : p.cov ? "cov" : "uni", p.ctx == null ? "" : `${p.ctx} d`, p.weather?.join(" + ") ?? "", ...p.notes].filter(Boolean).join(", ");
};

// --- Daily scores (same formulas as src/openpredico/evaluation/metrics.py) ------------------
function dailyScores(x, q10, q50, q90, obs) {
  const days = new Map();
  for (let i = 0; i < x.length; i++) {
    const o = obs[i], m = q50[i];
    if (o == null || m == null) continue;
    const key = madrid(x[i]).day;
    let d = days.get(key);
    if (!d) days.set(key, (d = { key, t: x[i], n: 0, se: 0, ae: 0, wk: 0, cov: 0 }));
    d.n++; d.se += (o - m) ** 2; d.ae += Math.abs(o - m);
    d.wk += q90[i] - q10[i] + 10 * Math.max(0, q10[i] - o) + 10 * Math.max(0, o - q90[i]);
    if (o >= q10[i] && o <= q90[i]) d.cov++;
  }
  return [...days.values()].map(d => ({ key: d.key, t: d.t, n: d.n, rmse: Math.sqrt(d.se / d.n), mae: d.ae / d.n, winkler: d.wk / d.n, coverage: d.cov / d.n }));
}

// --- Live --------------------------------------------------------------------------------
// q*: the continuous forecast as it stood at the gate. s*: the session submission Predico
// registered (the values it scores). b*: slot climatology from the same run's inputs.
// t*: the TSO's own forecast. official: Predico's daily scores (build.py, publish.py).
const STATE = { sub: "submitted", cont: "not submitted", miss: "no forecast" };
const covClass = c => (c == null ? "" : Math.abs(c - 0.8) <= 0.05 ? "good" : "warn");
const facts = pairs => `<dl class="facts">${pairs.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${v}</dd>`).join("")}</dl>`;
// The live config as plain facts: foundation model(s), context, covariates.
function modelFacts(config, wx) {
  const p = parseConfig(config, wx);
  return facts([["Foundation model", esc(p.model)], ["Context window", p.ctx == null ? "–" : `${p.ctx} days`], ["Covariates", p.cov == null ? "–" : p.cov ? "yes" : "no"], ...(p.weather?.length ? [["Weather models", esc(p.weather.join(", "))]] : [])]);
}
// Month calendar of target days: rows are weeks (Mon–Sun), two months side by side.
function calendar(months, record, pgMark = true) {
  const byKey = new Map(record.map(d => [d.key, d]));
  return months.map(ym => {
    const [y, mo] = ym.split("-").map(Number), first = new Date(Date.UTC(y, mo - 1, 1)), n = new Date(Date.UTC(y, mo, 0)).getUTCDate();
    const lead = (first.getUTCDay() + 6) % 7;
    let cells = WEEKDAYS.map(w => `<span class="cal-h">${w.slice(0, 2)}</span>`).join("") + "<span></span>".repeat(lead);
    for (let d = 1; d <= n; d++) {
      const k = `${ym}-${pad(d)}`, r = byKey.get(k);
      cells += r ? `<button class="day ${r.state}${r.pg && pgMark ? " pg" : ""}" data-k="${k}" title="${fmtDay(k)}: ${STATE[r.state]}${r.pg ? " (playground)" : ""}">${d}</button>` : `<span class="day none">${d}</span>`;
    }
    return `<div class="cal-m"><div class="cal-t">${MON[mo - 1]} ${y}</div><div class="cal-g">${cells}</div></div>`;
  }).join("");
}

async function renderLive(root) {
  const [live, meta, wxAll] = await Promise.all([json("live.json"), json("meta.json"), json("weather.json").catch(() => ({}))]);
  const m = mk(), shorts = shortsOf(m, meta), wx = (wxAll[m.id]?.models ?? []).map(r => r.name).filter(n => n !== "WeatherNext 3");
  const head = `<div class="head"><div><h1>Live forecasts</h1></div>`;
  if (!live.available || !shorts.some(s => live.targets[s])) {
    root.innerHTML = `${head}</div><div class="card"><p class="empty">No live forecasts are published yet. The first ones appear half an hour after the next gate.</p></div>`;
    return;
  }
  let target = shorts[0];
  root.innerHTML = `${head}<div class="controls">${targetSeg("lv-t", shorts, target)}</div></div><div id="lv-body" style="display:grid;gap:18px"></div>`;
  onSeg(root, "lv-t", v => { target = v; draw(); });
  draw();

  function draw() {
    const T = live.targets[target], unit = meta.units[target];
    const n = T.q50.length, x = Array.from({ length: n }, (_, i) => T.start + i * STEP);
    const nul = () => new Array(n).fill(null);
    const [s10, s50, s90] = ["s10", "s50", "s90"].map(k => T[k] ?? nul());
    // Scored = Predico's registered values where it has them, else the continuous forecast.
    const pick = (s, q) => s.map((v, i) => v ?? q[i]);
    const e10 = pick(s10, T.q10), e50 = pick(s50, T.q50), e90 = pick(s90, T.q90);
    const model = dailyScores(x, e10, e50, e90, T.obs);
    const base = new Map(dailyScores(x, T.b10, T.b50, T.b90, T.obs).map(d => [d.key, d]));
    const dayInfo = new Map();
    for (let i = 0; i < n; i++) {
      const key = madrid(x[i]).day;
      let d = dayInfo.get(key);
      if (!d) dayInfo.set(key, (d = { key, i0: i, i1: i, rows: 0, sub: 0 }));
      d.i1 = i;
      if (e50[i] != null) d.rows++;
      if (s50[i] != null) d.sub++;
    }
    const record = [...dayInfo.values()];
    const counts = { sub: 0, cont: 0, miss: 0 };
    for (const d of record) { d.state = d.rows === 0 ? "miss" : d.sub ? "sub" : "cont"; d.pg = T.env_days?.[d.key] === "playground"; counts[d.state]++; }
    const pgDays = record.filter(d => d.pg);
    const t50 = T.t50 ?? nul(), hasTso = t50.some(v => v != null);
    const t10 = T.t10 ?? nul(), t90 = T.t90 ?? nul(), tsoBand = hasTso && t10.some((v, i) => v != null && v !== t90[i]);
    const tso = hasTso ? new Map(dailyScores(x, t10, t50, t90, T.obs).map(d => [d.key, d])) : new Map();
    // TSO scores for RMSE and MAE; Winkler and coverage only if it has a band (ENTSO-E's point
    // forecast has q10 = q90, so its Winkler would only measure the missing band).
    const withTso = { rmse: hasTso, mae: hasTso, winkler: tsoBand, coverage: tsoBand };
    const off = (T.official ?? []).filter(r => (r.horizon ?? 1) === 1);
    const months = [...new Set(record.map(d => d.key.slice(0, 7)))];
    let calEnd = months.length - 1;
    const body = root.querySelector("#lv-body");
    body.innerHTML = `${live.demo ? `<div class="banner"><b>Demo data.</b> No live forecasts are published yet: the last 21 backtest days of <span class="mono">${esc(T.model)}</span> in the live format.</div>` : ""}
      <div class="card">
        <div class="card-head"><div><h2>Forecast vs measured</h2><p class="sub">Dotted: the model forecast at the gate. Solid: the submission registered by Predico; days without it were not submitted.</p></div>
        <div class="controls">${seg("lv-r", [["7", "7 days"], ["30", "30 days"], ["all", "All"]], "7")}</div></div>
        <div class="chart" id="lv-chart"></div>
        <div class="legend" id="lv-legend">
          <button data-s="6" aria-pressed="true"><span class="sw" style="border-color:var(--obs)"></span>Observed (${m.source})</button>
          <button data-s="3" aria-pressed="true"><span class="sw thick" style="border-color:var(--sub)"></span>Submitted forecast</button>
          <button data-s="4" aria-pressed="true"><span class="sw dot" style="border-color:var(--cont)"></span>Model forecast</button>
          <button data-s="1,2" aria-pressed="true"><span class="sw box"></span>Interval (q10–q90)</button>
          <button data-s="5" aria-pressed="false"><span class="sw dash" style="border-color:var(--base)"></span>Climatology</button>
          ${hasTso ? `<button data-s="7" aria-pressed="true"><span class="sw dash" style="border-color:var(--tso)"></span>${m.source} forecast (TSO)</button>` : ""}
        </div>
      </div>
      <div class="card"><div class="card-head"><div><h2>Scores against benchmarks in current month</h2><p class="sub" id="lv-span"></p></div></div>
        <div class="tablewrap" id="lv-sum"></div>
        <p class="note">Climatology: the mean of the same quarter-hour over the last 28 days, from the same run's inputs. Ratio: the forecast's score divided by the ${hasTso ? "TSO's" : "climatology's"}, on the days both are scored; below 1 is better. Median forecast: each day, the score of the forecaster ranked in the middle on Predico, averaged over the month. Best forecaster: the forecaster with the lowest average score over the month, anonymous; their daily scores averaged. Coverage target: 80%.</p>
      </div>
      <div class="card"><div class="card-head"><div><h2>Predico ranking</h2><p class="sub" id="lv-off-s"></p></div></div>
        <div id="lv-off"></div></div>
      <div class="grid2">
        <div class="card"><div class="card-head"><div><h2>Submission record</h2></div>
          <div class="controls"><button class="chip" id="cal-p" aria-label="Previous month">‹</button><button class="chip" id="cal-n" aria-label="Next month">›</button></div></div>
          <div class="cal" id="lv-days"></div>
          <div class="legend"><span class="chip static"><b class="good">■</b> submitted ${counts.sub}</span><span class="chip static">⋯ not submitted ${counts.cont}</span><span class="chip static">▨ no forecast ${counts.miss}</span>${pgDays.length ? `<span class="chip static">faded: playground (qualifying, not scored) ${pgDays.length}</span>` : ""}</div>
        </div>
        <div class="card"><div class="card-head"><div><h2>Model and inputs</h2></div><span class="pill ${T.env === "production" ? "" : "warn"}">${esc(T.env)}</span></div>
          <h3>Model</h3>${modelFacts(T.model, wx)}
          <h3>Inputs</h3><div class="chips">${(T.features.length ? T.features : ["(arrives with the first published run)"]).map(f => `<span class="chip static">${esc(f)}</span>`).join("")}</div>
        </div>
      </div>
      <div class="card"><div class="card-head"><div><h2>Daily scores</h2></div></div>
        <div class="tablewrap" style="max-height:520px" id="lv-daily"></div></div>`;

    const data = [x, e10, e90, s50, T.q50, T.b50, T.obs, t50];
    const span = x[n - 1] - x[0];
    let range = "7";
    const setRange = r => {
      range = r;
      const max = x[n - 1] + STEP, min = r === "all" ? x[0] : Math.max(x[0], max - +r * 86400);
      main.inst.setScale("x", { min, max });
    };
    const shown = [true, true, true, true, true, false, true, hasTso];
    const main = mount(root.querySelector("#lv-chart"), (w, h) => new uPlot({
      width: w, height: h, tzDate: tzUTC, legend: { show: false },
      scales: { x: { time: true } },
      cursor: { drag: { x: true, y: false }, points: { size: 7, width: 2, fill: css("--surface") }, bind: { dblclick: () => () => { setRange(range); return null; } } },
      series: [{},
        { stroke: css("--accent"), width: 1, dash: [2, 3], points: { show: false } },
        { stroke: css("--accent"), width: 1, dash: [2, 3], points: { show: false } },
        line("Submitted", css("--sub"), { width: 6 }),
        line("Model", css("--cont"), { width: 2, dash: [2, 4], cap: "round" }),
        line("Climatology", css("--base"), { width: 1.5, dash: [6, 4] }),
        line("Observed", css("--obs"), { width: 2 }),
        line("TSO forecast", css("--tso"), { width: 1.5, dash: [8, 3, 2, 3] }),
      ].map((s, i) => (i ? { ...s, show: shown[i] } : s)),
      bands: [{ series: [2, 1], fill: css("--band") }],
      axes: axes(`${LABEL[target]} (${unit})`),
      plugins: [shade(pgDays.map(d => [x[d.i0], x[d.i1] + STEP])), nowMarker(Date.now() / 1000), tooltip((u, i) => {
        const rows = [], on = k => u.series[k].show;
        if (on(6) && T.obs[i] != null) rows.push([css("--obs"), "Observed", `${f1(T.obs[i])} ${unit}`]);
        if (on(3) && s50[i] != null) rows.push([css("--sub"), "Submitted", `${f1(s50[i])} ${unit}`]);
        if (on(4) && T.q50[i] != null) rows.push([css("--cont"), "Model", `${f1(T.q50[i])} ${unit}`, true]);
        if (on(1) && e10[i] != null) rows.push([css("--accent"), "q10–q90", `${f1(e10[i])} … ${f1(e90[i])}`]);
        if (on(5) && T.b50[i] != null) rows.push([css("--base"), "Climatology", `${f1(T.b50[i])} ${unit}`]);
        if (on(7) && t50[i] != null) rows.push([css("--tso"), `${m.source} forecast`, `${f1(t50[i])} ${unit}`]);
        return rows.length ? ttHTML(fmtUTC(x[i]) + (dayInfo.get(madrid(x[i]).day)?.pg ? ", playground" : ""), rows) : null;
      })],
    }, data, root.querySelector("#lv-chart")), chartHeight);
    main.keepX = true;
    setRange(span < 7 * 86400 ? "all" : "7");
    onSeg(root, "lv-r", setRange);
    root.querySelector("#lv-legend").addEventListener("click", e => {
      const b = e.target.closest("button"); if (!b) return;
      const on = b.getAttribute("aria-pressed") !== "true";
      b.setAttribute("aria-pressed", String(on));
      b.dataset.s.split(",").forEach(i => { shown[+i] = on; main.inst.setSeries(+i, { show: on }); });
    });
    const zoomDay = k => { const d = dayInfo.get(k); if (d) main.inst.setScale("x", { min: x[d.i0], max: x[d.i1] + STEP }); };

    // Calendar: two months, arrows move one month.
    const drawCal = () => {
      root.querySelector("#lv-days").innerHTML = calendar(months.slice(Math.max(0, calEnd - 1), calEnd + 1), record);
      root.querySelector("#cal-p").disabled = calEnd <= 1;
      root.querySelector("#cal-n").disabled = calEnd >= months.length - 1;
    };
    drawCal();
    root.querySelector("#cal-p").addEventListener("click", () => { calEnd = Math.max(1, calEnd - 1); drawCal(); });
    root.querySelector("#cal-n").addEventListener("click", () => { calEnd = Math.min(months.length - 1, calEnd + 1); drawCal(); });
    root.querySelector("#lv-days").addEventListener("click", e => { const b = e.target.closest("button[data-k]"); if (b) zoomDay(b.dataset.k); });

    // Benchmarks over the month of the latest scored day.
    const month = model.length ? model.at(-1).key.slice(0, 7) : months.at(-1);
    const inMonth = model.filter(d => d.key.startsWith(month)), offM = off.filter(r => r.day.startsWith(month));
    const ref = hasTso ? tso : base, refName = hasTso ? "TSO" : "climatology";
    root.querySelector("#lv-span").textContent = inMonth.length ? `${MON[+month.slice(5) - 1]} ${month.slice(0, 4)}: ${inMonth.length} scored day${inMonth.length === 1 ? "" : "s"}` : "No scored days this month yet.";
    const METRICS = [["rmse", "RMSE (q50)", f1, unit], ["mae", "MAE (q50)", f1, unit], ["winkler", "Winkler (q10–q90)", f1, unit], ["coverage", "Coverage (q10–q90)", pct, ""]];
    const offMean = (track, k) => mean(offM.filter(r => r.track === track).map(r => r[k]));
    const TRACK = { rmse: "deterministic", winkler: "probabilistic" };
    root.querySelector("#lv-sum").innerHTML = `<table><thead><tr><th>Metric</th><th class="n">Forecast</th>${hasTso ? `<th class="n">TSO</th>` : ""}<th class="n">Climatology</th><th class="n">Median forecast</th><th class="n">Best forecaster</th><th class="n">Ratio vs ${refName}</th><th>Unit</th></tr></thead><tbody>${METRICS.map(([k, label, f, u]) => {
      const own = mean(inMonth.map(d => d[k])), clim = mean(inMonth.filter(d => base.has(d.key)).map(d => base.get(d.key)[k]));
      const tsoV = withTso[k] ? mean(inMonth.filter(d => tso.has(d.key)).map(d => tso.get(d.key)[k])) : null;
      const both = inMonth.filter(d => ref.has(d.key)), okRef = hasTso ? withTso[k] : true;
      const r = k === "coverage" || !okRef || !both.length ? null : mean(both.map(d => d[k])) / mean(both.map(d => ref.get(d.key)[k]));
      const tr = TRACK[k];
      return `<tr><td>${label}</td><td class="n ${k === "coverage" ? covClass(own) : ""}"><b>${f(own)}</b></td>${hasTso ? `<td class="n muted">${f(tsoV)}</td>` : ""}<td class="n muted">${f(clim)}</td><td class="n muted">${tr ? f1(offMean(tr, "median")) : "–"}</td><td class="n muted">${tr ? f1(offMean(tr, "best")) : "–"}</td><td class="n ${relClass(r)}">${r == null ? "–" : f3(r)}</td><td class="muted">${u}</td></tr>`;
    }).join("")}</tbody></table>`;

    // Predico ranking this month: average rank, standing, daily rank.
    const offEl = root.querySelector("#lv-off");
    const offMonth = off.length ? off.map(r => r.day).sort().at(-1).slice(0, 7) : null, rk = off.filter(r => r.day.startsWith(offMonth));
    if (!rk.length) offEl.innerHTML = `<p class="empty">No official scores yet. Predico scores a day once its measurements are in, usually a day or two after delivery.</p>`;
    else {
      root.querySelector("#lv-off-s").textContent = `${MON[+offMonth.slice(5) - 1]} ${offMonth.slice(0, 4)}, D+1, as scored by Predico so far.`;
      const tracks = [["deterministic", "RMSE"], ["probabilistic", "Winkler"]].filter(([t]) => rk.some(r => r.track === t));
      const last = t => rk.filter(r => r.track === t).sort((a, b) => a.day.localeCompare(b.day)).at(-1);
      offEl.innerHTML = `<div class="kpis">${tracks.map(([t, l]) => { const rs = rk.filter(r => r.track === t), z = last(t); return kpi(`Average rank, ${l}`, f1(mean(rs.map(r => r.rank))), `of ${Math.round(mean(rs.map(r => r.participants)))} forecasters`) + kpi(`Standing, ${l}`, z.standing == null ? "–" : `${z.standing}<span class="muted" style="font-size:14px"> / ${z.standing_of}</span>`, "by monthly average score"); }).join("")}</div>
        <div class="chart" id="lv-rank"></div>
        <div class="legend">${tracks.map(([t, l], i) => `<span class="legend-i"><span class="sw" style="border-color:${i ? "var(--tso)" : "var(--accent-ink)"}"></span>Daily rank, ${l}</span>`).join("")}</div>`;
      const dd = [...new Set(rk.map(r => r.day))].sort(), xs = dd.map(d => Date.UTC(+d.slice(0, 4), +d.slice(5, 7) - 1, +d.slice(8)) / 1000);
      const ys = tracks.map(([t]) => dd.map(d => rk.find(r => r.day === d && r.track === t)?.rank ?? null));
      const maxN = Math.max(...rk.map(r => r.participants));
      mount(root.querySelector("#lv-rank"), (w, h) => new uPlot({
        width: w, height: h, tzDate: tzUTC, legend: { show: false }, scales: { x: { time: true }, y: { dir: -1, range: [1, maxN] } },
        cursor: { points: { size: 6, width: 2, fill: css("--surface") } },
        series: [{}, ...tracks.map(([, l], i) => ({ ...line(`Rank, ${l}`, i ? css("--tso") : css("--accent-ink")), points: { show: true, size: 5 } }))],
        axes: axes("Rank"),
        plugins: [tooltip(seriesRows(s => fmtUTC(s).split(",")[0]))],
      }, [xs, ...ys], root.querySelector("#lv-rank")), 240);
    }

    // Daily scores, newest first: forecast, the reference (TSO if it has that score, else
    // climatology) and their ratio; a vertical rule between metrics.
    const scoredDay = new Map(model.map(d => [d.key, d]));
    const groups = [["rmse", `RMSE (${unit})`, f1], ["mae", `MAE (${unit})`, f1], ["winkler", `Winkler (${unit})`, f1], ["coverage", "Coverage", pct]];
    const refOf = k => (withTso[k] ? ["TSO", tso] : ["Climatology", base]);
    const subs = k => ["Forecast", refOf(k)[0], ...(k === "coverage" ? [] : ["Ratio"])];
    const ncol = groups.reduce((a, [k]) => a + subs(k).length, 0);
    const cell = (d, key, k, f) => {
      const v = d?.[k], c = refOf(k)[1].get(key)?.[k], r = k === "coverage" || v == null || c == null ? null : v / c;
      return `<td class="n sep ${k === "coverage" ? covClass(v) : ""}">${f(v)}</td><td class="n muted">${f(c)}</td>${k === "coverage" ? "" : `<td class="n ${relClass(r)}">${r == null ? "–" : f3(r)}</td>`}`;
    };
    root.querySelector("#lv-daily").innerHTML = `<table><thead>
      <tr><th rowspan="2">Day</th><th rowspan="2">Status</th>${groups.map(([k, l]) => `<th class="n sep" colspan="${subs(k).length}">${l}</th>`).join("")}</tr>
      <tr>${groups.flatMap(([k]) => subs(k).map((h, j) => `<th class="n${j ? "" : " sep"}">${h}</th>`)).join("")}</tr></thead><tbody>${[...record].reverse().map(r => {
        const d = scoredDay.get(r.key);
        return `<tr class="click${r.pg ? " pg" : ""}" data-k="${r.key}"><td class="mono" style="white-space:nowrap">${fmtDay(r.key)}</td><td><span class="pill ${r.state === "sub" ? "" : r.state === "cont" ? "warn" : "muted"}">${STATE[r.state]}${r.pg ? ", playground" : ""}</span></td>${d ? groups.map(([k, , f]) => cell(d, r.key, k, f)).join("") : `<td class="muted sep" colspan="${ncol}">${r.state === "miss" ? "no forecast" : "awaiting measurements"}</td>`}</tr>`;
      }).join("")}</tbody></table>`;
    root.querySelector("#lv-daily").addEventListener("click", e => { const tr = e.target.closest("tr[data-k]"); if (tr) zoomDay(tr.dataset.k); });
  }
}

// --- Backtest ----------------------------------------------------------------------------
function leaderboard(days, baseline) {
  const rows = {};
  for (const [t, d] of Object.entries(days)) {
    for (const [c, s] of Object.entries(d.configs)) {
      const r = (rows[c] ??= { config: c });
      for (const m of ["rmse", "winkler"]) {
        const a = s[m], b = d.configs[baseline][m];
        let sa = 0, sb = 0, nb = 0;
        for (let i = 0; i < a.length; i++) if (a[i] != null && b[i] != null) { sa += a[i]; sb += b[i]; nb++; }
        r[`${t} ${m}`] = mean(a);
        r[`${t} ${m} rel`] = nb ? sa / sb : null;
      }
      r[`${t} coverage`] = mean(s.coverage);
      r[`${t} days`] = s.rmse.filter(v => v != null).length;
    }
  }
  const out = Object.values(rows);
  for (const r of out) {
    const rel = Object.keys(r).filter(k => k.endsWith(" rel")).map(k => r[k]);
    r.score = rel.every(v => v) ? Math.exp(mean(rel.map(Math.log))) : null;
  }
  out.sort((a, b) => (a.score ?? 9) - (b.score ?? 9));
  out.forEach((r, i) => (r.rank = r.score == null ? null : i + 1));
  return out;
}

async function renderBacktest(root) {
  const [allDays, meta, prof, wxAll] = await Promise.all([json("days.json"), json("meta.json"), json("profiles.json"), json("weather.json").catch(() => ({}))]);
  // Backtest configs predate AROME (live since 2026-12-27): a plain `cov` config reads the rest.
  const m = mk(), wx = (wxAll[m.id]?.models ?? []).map(r => r.name).filter(n => n !== "WeatherNext 3" && n !== "Météo-France AROME"), targets = shortsOf(m, meta).filter(t => allDays[t]);
  if (!targets.length) {
    root.innerHTML = `<div class="head"><div><h1>Backtest</h1></div></div><div class="card"><p class="empty">No backtest of ${esc(m.name)} is published yet.</p></div>`;
    return;
  }
  const days = Object.fromEntries(targets.map(t => [t, allDays[t]]));
  CONFIGS = meta.configs.map(c => c.name).filter(c => targets.some(t => days[t].configs[c]));
  const type = Object.fromEntries(meta.configs.map(c => [c.name, c.type]));
  const info = Object.fromEntries(CONFIGS.map(c => [c, parseConfig(c, wx)]));
  const label = c => cfgLabel(c, wx);
  const lb = leaderboard(days, meta.baseline), t0 = targets[0], live = meta.live_config[m.id];
  // Configs with notes (ablations, alternative origins) stay out of the table, except the live
  // config and the TSO's forecast.
  const rowsLb = lb.filter(r => !info[r.config].notes.length || r.config === live || type[r.config] === "TSO forecast");
  rowsLb.forEach((r, i) => (r.rank = r.score == null ? null : i + 1));
  const isRef = c => c === meta.baseline || type[c] === "TSO forecast";
  const top = rowsLb.filter(r => !isRef(r.config)).slice(0, 3).map(r => r.config);
  let sel = [...top, ...CONFIGS.filter(isRef)].filter(c => CONFIGS.includes(c)), absolute = false, sortK = "rank", sortDir = 1;

  root.innerHTML = `
    <div class="head"><div><h1>Backtest</h1><p class="lede">Test year 1 Nov 2025 – 31 Oct 2026. Each forecast is issued at ${meta.origin?.[t0] ?? "14:00"} ${m.city} on D-1 with the available data. ${m.missingTruth}</p></div></div>
    <div class="card"><div class="card-head"><div><h2>Leaderboard</h2></div>
      <div class="controls"><label class="tog"><input type="checkbox" id="bt-abs"> absolute scores</label></div></div>
      <div class="tablewrap" id="bt-lb"></div>
      <details><summary class="sub">How the scores work</summary><ul class="sub">
        <li><b>RMSE</b> (Predico's q50 score): √(mean (obs − q50)²) over a local day.</li>
        <li><b>Winkler</b> (Predico's q10/q90 score, α = 0.2): mean of (q90 − q10) + 10·max(0, q10 − obs) + 10·max(0, obs − q90). Rewards narrow intervals, penalises misses.</li>
        <li><b>Coverage</b>: share of quarter-hours inside [q10, q90]; a calibrated model gets 80%.</li>
        <li><b>Score</b>: geometric mean of the ${targets.length > 1 ? "four normalised values (RMSE and Winkler, both targets)" : "two normalised values (RMSE and Winkler)"}; rank sorts by it.</li></ul></details>
    </div>
    <div class="card"><div class="card-head"><div><h2>Day viewer</h2></div>
      <div class="controls">${targetSeg("dv-t", targets, t0)}<input type="date" id="dv-d" value="${days[t0].days.at(-1)}" min="${days[t0].days[0]}" max="${days[t0].days.at(-1)}"></div></div>
      <div class="chart" id="dv-chart"></div>
      <div class="legend sub"><span>Lines: q50 of each selected config</span><span class="legend-i"><span class="sw box"></span>q10–q90 (first selected)</span><span class="legend-i"><span class="sw" style="border-color:var(--obs)"></span>Observed</span></div></div>
    <div class="card"><div class="card-head"><div><h2>By month</h2></div><div class="controls">${targetSeg("mo-t", targets, t0)}${seg("mo-m", [["rmse", "RMSE"], ["winkler", "Winkler"]], "rmse")}</div></div><div class="chart" id="mo-chart"></div></div>
    <div class="card"><div class="card-head"><div><h2>Absolute error of q50 by hour and weekday (${m.city} time)</h2></div><div class="controls">${targetSeg("pr-t", targets, t0)}</div></div>
      <div class="grid2"><div class="chart" id="pr-h"></div><div class="chart" id="pr-w"></div></div></div>
    <div class="card"><div class="card-head"><div><h2>Win rate</h2><p class="sub">Cell (row A, column B): share of days scored for both where A has the lower score. Read across a row.</p></div>
      <div class="controls">${targetSeg("wr-t", targets, t0)}${seg("wr-m", [["rmse", "RMSE"], ["winkler", "Winkler"]], "rmse")}</div></div>
      <div class="tablewrap" id="wr"></div></div>`;

  const lbEl = root.querySelector("#bt-lb");
  // Sortable columns: [key, header, value for sorting, cell html, numeric].
  const yesNo = v => (v == null ? "–" : v ? "yes" : "no");
  function drawLb() {
    const rows = rowsLb;
    const tl = t => (targets.length > 1 ? `${LABEL[t]} ` : "");
    const cols = targets.flatMap(t => [[`${t} rmse rel`, `${tl(t)}RMSE vs clim.`, f3], [`${t} winkler rel`, `${tl(t)}Winkler vs clim.`, f3], [`${t} coverage`, `${tl(t)}Coverage`, pct],
      ...(absolute ? [[`${t} rmse`, `${tl(t)}RMSE`, f1], [`${t} winkler`, `${tl(t)}Winkler`, f1], [`${t} days`, "Days", String]] : [])]);
    const weather = rows.some(r => info[r.config].weather?.length);
    const COLS = [
      ["sel", "Plot", r => (sel.includes(r.config) ? 0 : 1), r => `<input type="checkbox" data-c="${esc(r.config)}" aria-label="Show ${esc(label(r.config))} in the charts"${sel.includes(r.config) ? " checked" : ""}>`, true],
      ["rank", "Rank", r => r.rank, r => (r.rank <= 3 ? `<span class="medal" title="${["Gold", "Silver", "Bronze"][r.rank - 1]}">${r.rank}</span>` : r.rank ?? "–"), true],
      ["model", "Model", r => info[r.config].model, r => `<span class="legend-i" title="${esc(r.config)}">${swatch(r.config)}${esc(info[r.config].model)}</span>${r.config === live ? ' <span class="pill">live</span>' : ""}`],
      ["cov", "Covariates", r => yesNo(info[r.config].cov), r => yesNo(info[r.config].cov)],
      ["ctx", "Context", r => info[r.config].ctx, r => (info[r.config].ctx == null ? "–" : `${info[r.config].ctx} d`), true],
      ...(weather ? [["wx", "Weather", r => info[r.config].weather?.join(", ") ?? "", r => esc(info[r.config].weather?.join(", ") || "–")]] : []),
      ["score", "Score", r => r.score, r => `<b>${f3(r.score)}</b>`, true],
      ...cols.map(([k, h, f]) => [k, h, r => r[k], r => f(r[k]), true]),
    ];
    const col = COLS.find(c => c[0] === sortK) ?? COLS[0];
    const val = r => col[2](r);
    const sorted = [...rows].sort((a, b) => {
      const x = val(a), y = val(b);
      if (x == null || x === "") return 1; if (y == null || y === "") return -1;  // empty last
      return (col[4] ? x - y : String(x).localeCompare(String(y))) * sortDir;
    });
    const cls = k => (k === "score" || k.endsWith("rel") ? "rel" : "");
    lbEl.innerHTML = `<table><thead><tr>${COLS.map(([k, h, , , num]) => `<th class="${num ? "n" : ""}" data-k="${k}" style="cursor:pointer" aria-sort="${k === sortK ? (sortDir > 0 ? "ascending" : "descending") : "none"}">${h}${k === sortK ? (sortDir > 0 ? " ↑" : " ↓") : ""}</th>`).join("")}</tr></thead><tbody>${sorted.map(r =>
      `<tr class="${r.config === live ? "live" : ""} ${r.rank <= 3 ? `m${r.rank}` : ""}">${COLS.map(([k, , v, html, num]) => `<td class="${num ? "n" : ""} ${cls(k) ? relClass(v(r)) : ["cov", "ctx", "wx"].includes(k) ? "muted" : ""}">${html(r)}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
  }
  lbEl.addEventListener("change", e => {
    const c = e.target.dataset?.c; if (!c) return;
    sel = sel.includes(c) ? sel.filter(x => x !== c) : [...sel, c];
    redrawSel();
  });
  lbEl.addEventListener("click", e => {
    const th = e.target.closest("th[data-k]"); if (!th) return;
    sortDir = th.dataset.k === sortK ? -sortDir : 1; sortK = th.dataset.k;
    drawLb();
  });
  drawLb();
  root.querySelector("#bt-abs").addEventListener("change", e => { absolute = e.target.checked; drawLb(); });

  const cfgSeries = c => { const st = configStyle(c); return line(label(c), st.color, { dash: st.dash, width: c === live ? 2.5 : 1.75 }); };

  // By month
  let moT = t0, moM = "rmse";
  const months = t => [...new Set(days[t].days.map(d => d.slice(0, 7)))];
  const mo = mount(root.querySelector("#mo-chart"), (w, h) => {
    const ms = months(moT), x = ms.map((m, i) => i);
    const ys = sel.map(c => ms.map(m => mean(days[moT].days.map((d, i) => (d.startsWith(m) ? days[moT].configs[c]?.[moM][i] : null)))));
    return new uPlot({ width: w, height: h, legend: { show: false }, scales: { x: { time: false } },
      cursor: { points: { size: 6, width: 2, fill: css("--surface") } },
      series: [{}, ...sel.map(c => ({ ...cfgSeries(c), points: { show: true, size: 5 } }))],
      axes: axes(`${moM === "rmse" ? "RMSE" : "Winkler"} (${meta.units[moT]})`, (u, s) => s.map(i => (Number.isInteger(i) && ms[i] ? `${MON[+ms[i].slice(5) - 1]}\n${ms[i].slice(0, 4)}` : "")), { space: 40 }),
      plugins: [tooltip(seriesRows(i => { const m = ms[i]; return `${MON[+m.slice(5) - 1]} ${m.slice(0, 4)}`; }))],
    }, [x, ...ys], root.querySelector("#mo-chart"));
  }, 300);
  onSeg(root, "mo-t", v => { moT = v; rebuild(mo); });
  onSeg(root, "mo-m", v => { moM = v; rebuild(mo); });

  // Profiles
  let prT = t0;
  const prof1 = (el, key, labels) => mount(el, (w, h) => {
    const x = labels.map((_, i) => i);
    return new uPlot({ width: w, height: h, legend: { show: false }, scales: { x: { time: false } }, cursor: { points: { size: 6, width: 2, fill: css("--surface") } },
      series: [{}, ...sel.map(cfgSeries)],
      axes: axes(`MAE (${meta.units[prT]})`, (u, s) => s.map(i => labels[i] ?? ""), { space: 34 }),
      plugins: [tooltip(seriesRows(i => labels[i]))],
    }, [x, ...sel.map(c => prof[prT][c]?.[key] ?? x.map(() => null))], el);
  }, 260);
  const ph = prof1(root.querySelector("#pr-h"), "hour", Array.from({ length: 24 }, (_, h) => `${pad(h)}:00`));
  const pw = prof1(root.querySelector("#pr-w"), "weekday", WEEKDAYS);
  onSeg(root, "pr-t", v => { prT = v; rebuild(ph); rebuild(pw); });

  // Day viewer
  let dvT = t0;
  const target = await json(`target/${mk().id}.json`);
  const off = (meta.start - target.start) / STEP;
  const x = Array.from({ length: meta.n }, (_, i) => meta.start + i * STEP);
  const dayIdx = new Map();
  x.forEach((s, i) => { const k = madrid(s).day; const r = dayIdx.get(k); r ? (r[1] = i) : dayIdx.set(k, [i, i]); });
  const dv = { el: root.querySelector("#dv-chart") };
  async function drawDay() {
    const key = root.querySelector("#dv-d").value, r = dayIdx.get(key);
    if (!r) return;
    const steps = await Promise.all(sel.map(c => json(`steps/${dvT}/${c}.json`)));
    const [i0, i1] = r, sl = a => a.slice(i0, i1 + 1);
    const xs = sl(x), obs = target[dvT].slice(off + i0, off + i1 + 1);
    const first = steps[0];
    const build = (w, h) => new uPlot({
      width: w, height: h, tzDate: tzUTC, legend: { show: false }, scales: { x: { time: true } },
      cursor: { points: { size: 6, width: 2, fill: css("--surface") } },
      series: [{}, { stroke: "transparent", points: { show: false } }, { stroke: "transparent", points: { show: false } }, ...sel.map(cfgSeries), line("Actual", css("--obs"), { width: 2.25 })],
      bands: first ? [{ series: [2, 1], fill: css("--band") }] : [],
      axes: axes(`${LABEL[dvT]} (${meta.units[dvT]})`),
      plugins: [tooltip(seriesRows(fmtUTC))],
    }, [xs, first ? sl(first.q10) : xs.map(() => null), first ? sl(first.q90) : xs.map(() => null), ...steps.map(s => sl(s.q50)), obs], dv.el);
    if (dv.c) { dv.c.build = () => build(dv.el.clientWidth, chartHeight(dv.el.clientWidth)); rebuild(dv.c); } else dv.c = mount(dv.el, build, chartHeight);
  }
  onSeg(root, "dv-t", v => { dvT = v; drawDay(); });
  root.querySelector("#dv-d").addEventListener("change", drawDay);
  await drawDay();

  function redrawSel() { rebuild(mo); rebuild(ph); rebuild(pw); drawDay(); drawWr(); }

  // Win rate
  let wrT = t0, wrM = "rmse";
  function drawWr() {
    const order = lb.map(r => r.config).filter(c => sel.includes(c));
    const d = days[wrT].configs;
    const cell = (a, b) => { let w = 0, n = 0; const A = d[a][wrM], B = d[b][wrM]; for (let i = 0; i < A.length; i++) if (A[i] != null && B[i] != null) { n++; if (A[i] < B[i]) w++; } return n ? w / n : null; };
    root.querySelector("#wr").innerHTML = order.length < 2 ? `<p class="empty">Tick at least two configs in the leaderboard.</p>` :
      `<table><thead><tr><th>A \\ B</th>${order.map(c => `<th class="n" title="${esc(c)}" style="white-space:normal;min-width:8em">${esc(label(c))}</th>`).join("")}</tr></thead><tbody>${order.map(a => `<tr><td title="${esc(a)}" style="white-space:nowrap">${esc(label(a))}</td>${order.map(b => {
        if (a === b) return `<td></td>`;
        const v = cell(a, b), g = v == null ? 0 : (v - 0.5) * 2;
        const bg = g >= 0 ? `color-mix(in srgb, var(--accent) ${Math.round(g * 70)}%, transparent)` : `color-mix(in srgb, var(--bad) ${Math.round(-g * 55)}%, transparent)`;
        return `<td class="n" style="background:${bg}">${pct(v)}</td>`;
      }).join("")}</tr>`).join("")}</tbody></table>`;
  }
  drawWr();
  onSeg(root, "wr-t", v => { wrT = v; drawWr(); });
  onSeg(root, "wr-m", v => { wrM = v; drawWr(); });
}
function rebuild(c) { c.inst?.destroy(); c.inst = c.build(); }

// --- Target data -------------------------------------------------------------------------
async function renderTarget(root) {
  const [target, meta] = await Promise.all([json(`target/${mk().id}.json`), json("meta.json")]);
  const mkt = mk(), shorts = shortsOf(mkt, meta), scatter = "price" in target;
  const n = target[shorts[0]].length, x = Array.from({ length: n }, (_, i) => target.start + i * STEP);
  const cal = x.map(madrid);
  let t = shorts[0];
  root.innerHTML = `
    <div class="head"><div><h1>Target data</h1><p class="lede">${mkt.about(fmtDay(cal[0].day), fmtDay(cal[n - 1].day), mkt.v)}</p></div>
    <div class="controls">${targetSeg("tg-t", shorts, t)}</div></div>
    <div class="kpis" id="tg-k"></div>
    <div class="card"><div class="card-head"><div><h2>Time series</h2></div><div class="controls">${seg("tg-r", [["14", "14 days"], ["90", "90 days"], ["all", "All"]], "90")}</div></div>
      <div class="chart" id="tg-ts"></div></div>
    <div class="card"><div class="card-head"><div><h2>Typical patterns (${mkt.city} time)</h2></div></div>
      <div class="grid3"><div class="chart" id="tg-p1"></div><div class="chart" id="tg-p2"></div><div class="chart" id="tg-p3"></div></div></div>
    <div class="grid2">
      <div class="card"><div class="card-head"><div><h2>Distribution</h2><p class="sub">Clipped to the 0.5–99.5% range for display.</p></div></div><div class="chart" id="tg-h"></div></div>
      ${scatter ? `<div class="card"><div class="card-head"><div><h2>Price vs energy</h2><p class="sub">A random sample of 5,000 quarter-hours.</p></div></div><canvas class="scatter" id="tg-sc" role="img" aria-label="Scatter of mFRR price against net mFRR energy"></canvas></div>` : ""}
    </div>
`;

  let range = "90";
  const ts = mount(root.querySelector("#tg-ts"), (w, h) => new uPlot({
    width: w, height: h, tzDate: tzUTC, legend: { show: false }, scales: { x: { time: true } },
    cursor: { drag: { x: true, y: false }, points: { size: 6, width: 2, fill: css("--surface") }, bind: { dblclick: () => () => { setR(range); return null; } } },
    series: [{}, line(LABEL[t], css("--accent-ink"), { width: 1.25 })],
    axes: axes(`${LABEL[t]} (${meta.units[t]})`),
    plugins: [tooltip(seriesRows(fmtUTC))],
  }, [x, target[t]], root.querySelector("#tg-ts")), chartHeight);
  ts.keepX = true;
  const setR = r => { range = r; ts.inst.setScale("x", { min: r === "all" ? x[0] : x[n - 1] - +r * 86400, max: x[n - 1] }); };
  onSeg(root, "tg-r", setR);

  function quant(a, q) { if (!a.length) return null; const s = Float64Array.from(a).sort(); const p = (s.length - 1) * q, lo = Math.floor(p); return s[lo] + (s[Math.min(lo + 1, s.length - 1)] - s[lo]) * (p - lo); }
  function profile(keyFn, keys) {
    const g = new Map(keys.map(k => [k, []]));
    target[t].forEach((v, i) => { if (v != null) g.get(keyFn(i))?.push(v); });
    return { mean: keys.map(k => mean(g.get(k))), q10: keys.map(k => quant(g.get(k), 0.1)), q90: keys.map(k => quant(g.get(k), 0.9)) };
  }
  const months = [...new Set(cal.map(c => c.month))];
  const monthIdx = new Map(months.map((m, i) => [m, i]));
  const monthName = i => `${MON[+months[i].slice(5) - 1]} ${months[i].slice(0, 4)}`;
  const PROFILES = [
    ["tg-p1", "Quarter-hour of day", i => cal[i].hour * 4 + Math.floor((x[i] % 3600) / 900), Array.from({ length: 96 }, (_, i) => i), i => `${pad(i / 4)}:00`, i => `${pad(Math.floor(i / 4))}:${pad((i % 4) * 15)}`, 16],
    ["tg-p2", "Weekday", i => cal[i].wd, [0, 1, 2, 3, 4, 5, 6], i => WEEKDAYS[i], i => WEEKDAYS[i], 1],
    ["tg-p3", "Month", i => monthIdx.get(cal[i].month), months.map((_, i) => i), i => `${MON[+months[i].slice(5) - 1]}\n${months[i].slice(2, 4)}`, monthName, 3],
  ];
  const profCharts = PROFILES.map(([id, title, keyFn, keys, tick, ttl, step]) => mount(root.querySelector(`#${id}`), (w, h) => {
    const p = profile(keyFn, keys);
    return new uPlot({ width: w, height: h, title, legend: { show: false }, scales: { x: { time: false } }, cursor: { points: { size: 5, width: 2, fill: css("--surface") } },
      series: [{}, { stroke: css("--accent"), width: 1, points: { show: false } }, { stroke: css("--accent"), width: 1, points: { show: false } }, line("Mean", css("--accent-ink"), { width: 2 })],
      bands: [{ series: [2, 1], fill: css("--band") }],
      axes: axes("", (u, s) => s.map(i => (Number.isInteger(i) && i in keys ? tick(i) : "")), { space: 20, incrs: [step] }),
      plugins: [tooltip((u, i) => ttHTML(ttl(i), [[css("--accent-ink"), "Mean", f1(p.mean[i])], [css("--accent"), "q10–q90", `${f1(p.q10[i])} … ${f1(p.q90[i])}`]]))],
    }, [keys, p.q10, p.q90, p.mean], root.querySelector(`#${id}`));
  }, 230));

  function stats() {
    const v = target[t].filter(a => a != null), s = Float64Array.from(v).sort(), m = mean(v);
    const sd = Math.sqrt(mean(v.map(a => (a - m) ** 2)));
    root.querySelector("#tg-k").innerHTML = kpi("Mean", f1(m), meta.units[t]) + kpi("Std", f1(sd)) +
      kpi("Exact zeros", pct(v.filter(a => a === 0).length / v.length)) + kpi("Negative", pct(v.filter(a => a < 0).length / v.length)) +
      kpi("Min / max", `${minus(Math.round(s[0]))} / ${Math.round(s[s.length - 1])}`);
    return s;
  }
  const hist = mount(root.querySelector("#tg-h"), (w, h) => {
    const s = stats(), lo = quant(s, 0.005), hi = quant(s, 0.995), bins = 80, width = (hi - lo) / bins;
    const counts = new Array(bins).fill(0);
    for (const v of s) counts[Math.min(bins - 1, Math.max(0, Math.floor((Math.min(Math.max(v, lo), hi) - lo) / width)))]++;
    const centers = counts.map((_, i) => lo + (i + 0.5) * width);
    return new uPlot({ width: w, height: h, legend: { show: false }, scales: { x: { time: false } }, cursor: { points: { show: false } },
      series: [{}, { label: "Quarter-hours", stroke: css("--accent-ink"), fill: css("--band"), paths: uPlot.paths.bars({ size: [0.92, 100] }), points: { show: false } }],
      axes: axes("Quarter-hours", (u, sp) => sp.map(v => minus(Math.round(v))), { space: 50 }),
      plugins: [tooltip((u, i) => ttHTML(`${f1(centers[i] - width / 2)} … ${f1(centers[i] + width / 2)}`, [[css("--accent-ink"), "Quarter-hours", counts[i].toLocaleString("en-GB")]]))],
    }, [centers, counts], root.querySelector("#tg-h"));
  }, 280);

  // Scatter on a plain canvas (5,000 points; static). Spain only: price vs energy.
  const scEl = root.querySelector("#tg-sc");
  const pairs = []; if (scatter) for (let i = 0; i < n; i++) if (target.energy[i] != null && target.price[i] != null) pairs.push([target.energy[i], target.price[i]]);
  let seed = 1; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const sample = Array.from({ length: Math.min(5000, pairs.length) }, () => pairs[Math.floor(rnd() * pairs.length)]);
  const drawScatter = w => {
    const dpr = devicePixelRatio || 1, h = 360; scEl.width = w * dpr; scEl.height = h * dpr;
    const ctx = scEl.getContext("2d"); ctx.scale(dpr, dpr); ctx.clearRect(0, 0, w, h);
    const xs = sample.map(p => p[0]), ys = sample.map(p => p[1]);
    const qx = [quant(xs, 0.002), quant(xs, 0.998)], qy = [quant(ys, 0.002), quant(ys, 0.998)];
    const L = 58, B = 40, X = v => L + ((v - qx[0]) / (qx[1] - qx[0])) * (w - L - 12), Y = v => h - B - ((v - qy[0]) / (qy[1] - qy[0])) * (h - B - 10);
    ctx.font = `11px ${css("--mono")}`; ctx.fillStyle = css("--ink-soft"); ctx.strokeStyle = css("--grid");
    for (let k = 0; k <= 4; k++) {
      const vx = qx[0] + ((qx[1] - qx[0]) * k) / 4, vy = qy[0] + ((qy[1] - qy[0]) * k) / 4;
      ctx.beginPath(); ctx.moveTo(X(vx), 10); ctx.lineTo(X(vx), h - B); ctx.stroke(); ctx.fillText(minus(Math.round(vx)), X(vx) - 14, h - B + 16);
      ctx.beginPath(); ctx.moveTo(L, Y(vy)); ctx.lineTo(w - 12, Y(vy)); ctx.stroke(); ctx.fillText(minus(Math.round(vy)), 8, Y(vy) + 4);
    }
    ctx.font = `12px ${css("--sans")}`;
    ctx.fillText("Net mFRR energy (MWh)", L, h - 6);
    ctx.fillStyle = css("--accent-ink"); ctx.globalAlpha = 0.28;
    for (const [a, b] of sample) if (a >= qx[0] && a <= qx[1] && b >= qy[0] && b <= qy[1]) ctx.fillRect(X(a) - 1.2, Y(b) - 1.2, 2.4, 2.4);
    ctx.globalAlpha = 1; ctx.fillStyle = css("--ink-soft"); ctx.fillText("Price (EUR/MWh) ↑", L + 6, 22);
  };
  if (scatter) mount(scEl, w => { drawScatter(w); return { destroy() {}, setSize: ({ width }) => drawScatter(width) }; }, 360);

  setR(range);
  onSeg(root, "tg-t", v => {
    t = v;
    rebuild(ts); setR(range);
    profCharts.forEach(rebuild); rebuild(hist);
  });
}

// --- Input features ----------------------------------------------------------------------
// GitHub traffic of the repo (build.py repo_stats): daily page views and clones.
async function renderStats(root) {
  const s = await json("stats.json");
  if (!s.available) { root.innerHTML = `<div class="card"><p class="empty">Repository stats are not available yet.</p></div>`; return; }
  const sum = (a, n = a.length) => a.slice(-n).reduce((x, y) => x + y, 0), int = v => v.toLocaleString("en-GB");
  const first = fmtUTC(s.x[0]).split(",")[0];
  root.innerHTML = `
    <div class="head"><div><h1>Repository stats</h1><p class="lede">Daily page views and clones of the <a href="https://github.com/arnaud-vs/open-predico" target="_blank" rel="noopener">GitHub repo</a> since ${first}, as GitHub's traffic API reports them (it keeps 14 days; a daily job stores them in <span class="mono">open-predico/repo-stats</span>). Unique counts are per day, so they are not summed over days.</p></div></div>
    <div class="kpis">${kpi("Page views", int(sum(s.views)), `${int(sum(s.views, 14))} in the last 14 days`)}${kpi("Clones", int(sum(s.clones)), `${int(sum(s.clones, 14))} in the last 14 days`)}${kpi("Days recorded", int(s.x.length))}</div>
    <div class="grid2">
      <div class="card"><div class="card-head"><div><h2>Page views</h2><p class="sub">Per UTC day: views and unique visitors.</p></div></div><div class="chart" id="st-v"></div></div>
      <div class="card"><div class="card-head"><div><h2>Clones</h2><p class="sub">Per UTC day: clones and unique cloners.</p></div></div><div class="chart" id="st-c"></div></div>
    </div>`;
  const draw = (id, k, name, uname) => mount(root.querySelector(id), (w, h) => new uPlot({
    width: w, height: h, tzDate: tzUTC, legend: { show: false }, scales: { x: { time: true } },
    cursor: { points: { size: 6, width: 2, fill: css("--surface") } },
    series: [{}, { ...line(name, css("--accent-ink")), points: { show: true, size: 4 } }, { ...line(uname, css("--ink-soft"), { dash: [4, 3], width: 1.5 }), points: { show: true, size: 3 } }],
    axes: axes("per day"),
    plugins: [tooltip(seriesRows(d => fmtUTC(d).split(",")[0]))],
  }, [s.x, s[k], s[`${k}_u`]], root.querySelector(id)), 280);
  draw("#st-v", "views", "Views", "Unique visitors");
  draw("#st-c", "clones", "Clones", "Unique cloners");
}

async function renderInputs(root) {
  const cat = await json("catalog.json"), used = await liveFeatures(mk());
  const groups = new Set(cat.flatMap(r => (r.group ? r.group.split(", ") : [])));
  const cats = [...new Set(cat.map(r => r.category))].map(c => ({ c, n: cat.filter(r => r.category === c).length, used: cat.filter(r => r.category === c && r.used).length })).sort((a, b) => b.used - a.used || b.n - a.n);
  root.innerHTML = `
    <div class="head"><div><h1>Input features</h1><p class="lede">Used marks series that have been considered in the backtest process.</p></div></div>
    ${used.size ? `<div class="card"><div class="card-head"><div><h2>Used by the live model</h2></div></div><div class="chips">${[...used].sort().map(f => `<span class="chip static mono">${esc(f)}</span>`).join("")}</div></div>` : ""}
    <div class="kpis">${kpi("Series", cat.length.toLocaleString("en-GB"))}${kpi("Used", String(cat.filter(r => r.used).length))}${kpi("Feature groups", String(groups.size))}</div>
    <div class="card"><div class="card-head"><div><h2>Catalog</h2><p class="sub" id="in-n"></p></div>
      <div class="controls"><select id="in-c" aria-label="Category"><option value="">All categories</option>${cats.map(c => `<option value="${esc(c.c)}">${esc(c.c)} (${c.used}/${c.n})</option>`).join("")}</select>
      <label class="tog"><input type="checkbox" id="in-u"> used only</label>
      <input type="search" id="in-q" placeholder="Search: mFRR, wind, 600…" aria-label="Search name, description or id"></div></div>
      <div class="tablewrap" style="max-height:640px" id="in-t"></div>
      <button class="chip" id="in-more" hidden>Show all</button></div>`;
  let limit = 200;
  const draw = () => {
    const c = root.querySelector("#in-c").value, u = root.querySelector("#in-u").checked, q = root.querySelector("#in-q").value.trim().toLowerCase();
    const rows = cat.filter(r => (!c || r.category === c) && (!u || r.used) && (!q || [r.name, r.name_es, r.description].some(s => (s ?? "").toLowerCase().includes(q)) || String(r.id) === q));
    root.querySelector("#in-n").textContent = `${rows.length.toLocaleString("en-GB")} of ${cat.length.toLocaleString("en-GB")} series`;
    root.querySelector("#in-more").hidden = rows.length <= limit;
    root.querySelector("#in-t").innerHTML = `<table><thead><tr><th>Used</th><th>Category</th><th>Source</th><th class="n">ID</th><th>Name</th><th>Group</th><th>Availability</th><th>Columns</th><th>Description</th></tr></thead><tbody>${rows.slice(0, limit).map(r =>
      `<tr><td>${r.used ? '<span class="pill">used</span>' : ""}</td><td class="muted">${esc(r.category)}${r.subcategory ? `<br><small>${esc(r.subcategory)}</small>` : ""}</td><td class="mono">${esc(r.source)}</td><td class="n">${esc(r.id)}</td><td>${esc(r.name)}${r.area ? `<br><small class="muted">${esc(r.area)}</small>` : ""}</td><td class="mono">${esc(r.group)}</td><td>${esc(r.availability)}</td><td class="mono">${esc(r.column)}</td><td class="desc">${esc(r.description)}</td></tr>`).join("")}</tbody></table>`;
  };
  ["in-c", "in-u"].forEach(id => root.querySelector(`#${id}`).addEventListener("change", draw));
  root.querySelector("#in-q").addEventListener("input", draw);
  root.querySelector("#in-more").addEventListener("click", () => { limit = Infinity; draw(); });
  draw();
}

// Feature columns the latest live run of each of the market's targets used (live.json).
async function liveFeatures(m) {
  const [live, meta] = await Promise.all([json("live.json").catch(() => null), json("meta.json")]), out = new Set();
  for (const t of shortsOf(m, meta)) for (const f of live?.targets?.[t]?.features ?? []) out.add(f);
  return out;
}

// Outside Spain: the market's feature columns from configs/groups.toml (build.py writes them),
// and a map of the weather points with their weights where the market reads Open-Meteo.
async function renderFeatures(root) {
  const m = mk(), rows = (await json("features.json"))[m.id], used = await liveFeatures(m);
  const geo = (await json("geo.json").catch(() => ({})))[m.id];
  const wx = (await json("weather.json").catch(() => ({})))[m.id];
  root.innerHTML = `
    <div class="head"><div><h1>Input features</h1><p class="lede">Columns of <span class="mono">configs/groups.toml</span>. Live marks the columns the latest live run used.</p></div></div>
    ${geo ? `<div class="card"><div class="card-head"><div><h2>Weather sampling</h2><p class="sub">${geo.sets.map(s => `${s.points.length} points (${s.weighted ? "weighted by PV capacity; dot size = weight" : "plain mean"}): ${s.fresh ? `latest runs of ${s.runs.join(", ")}` : `${s.runs.join(", ")} run of D-1`}`).join("; ")}. Outline: ${esc(geo.label)}.</p></div></div>
      <div class="map" id="ft-map" role="img" aria-label="Map of the weather points"></div>
      <p class="sub">Boundaries: ${esc(geo.credit)}.</p></div>` : ""}
    ${wx ? weatherTimeline(wx, m) : ""}
    <div class="card"><div class="card-head"><div><h2>Feature columns</h2><p class="sub">${rows.length} columns, ${rows.filter(r => used.has(r.column)).length} in the latest live run</p></div></div>
      <div class="tablewrap"><table><thead><tr><th>Live</th><th>Group</th><th>Column</th><th>Source</th><th>Availability</th><th>Description</th></tr></thead><tbody>${rows.map(r =>
        `<tr><td>${used.has(r.column) ? '<span class="pill">live</span>' : ""}</td><td class="mono">${esc(r.group)}</td><td class="mono">${esc(r.column)}</td><td class="mono">${esc(r.source)}</td><td>${esc(r.availability)}</td><td class="desc">${esc(r.description)}</td></tr>`).join("")}</tbody></table></div></div>`;
  // In the chart registry, so a theme switch redraws it in the new colours.
  if (geo && window.L) mount(root.querySelector("#ft-map"), () => drawMap(root.querySelector("#ft-map"), geo, CITIES[m.c] ?? []), 440);
}

// A few major cities as labels on the plain map.
const CITIES = {
  be: [["Brussels", 50.85, 4.35], ["Antwerp", 51.22, 4.40], ["Ghent", 51.05, 3.72], ["Liège", 50.63, 5.57], ["Charleroi", 50.41, 4.44]],
  de: [["Berlin", 52.52, 13.40], ["Hamburg", 53.55, 9.99], ["Leipzig", 51.34, 12.37], ["Dresden", 51.05, 13.74], ["Rostock", 54.09, 12.10]],
};

function drawMap(el, geo, cities) {
  const map = L.map(el, { scrollWheelZoom: false, attributionControl: false });
  const regions = L.geoJSON(geo.regions, {
    style: { color: css("--accent-ink"), weight: 1.5, fillColor: css("--accent"), fillOpacity: 0.12 },
    onEachFeature: (f, layer) => layer.bindTooltip(esc(f.properties.name)),
  });
  const bounds = regions.getBounds();
  for (const s of geo.sets) for (const [lat, lon] of s.points) bounds.extend([lat, lon]);
  map.fitBounds(bounds.pad(0.05));  // view first: vector layers added to a map without one throw
  // No tiles: the country on the grey background, the regions we use, a few cities.
  if (geo.country) L.geoJSON(geo.country, { interactive: false, style: { color: css("--ink-soft"), weight: 1.5, fillColor: css("--surface"), fillOpacity: 1 } }).addTo(map);
  regions.addTo(map);
  for (const [name, lat, lon] of cities)
    L.marker([lat, lon], { icon: L.divIcon({ className: "city", html: `<i></i>${esc(name)}`, iconSize: null, iconAnchor: [3, 8] }), interactive: false, keyboard: false }).addTo(map);
  for (const s of geo.sets) for (const [lat, lon, w] of s.points) {
    const r = s.weighted ? 5 + Math.sqrt(w) * 30 : 7;
    L.circleMarker([lat, lon], { radius: r, color: css("--surface"), weight: 2, fillColor: css("--tso"), fillOpacity: 0.9 })
      .bindTooltip(`${lat.toFixed(2)}, ${lon.toFixed(2)}${s.weighted ? `, weight ${(w * 100).toFixed(1)}%` : ""}<br>${s.runs.join(", ")}`)
      .addTo(map);
  }
  return { destroy: () => map.remove(), setSize: () => map.invalidateSize() };
}

// --- Weather runs timeline (Input features, targets that read Open-Meteo) -------------------
// One row per weather model: each archived run as a bar from init to when it is on the API
// (openmeteo.LATENCY), the run we read highlighted; origin, submit and gate as vertical lines.
// Intraday: the target day, no chosen run yet, a gate every hour. The axis is in the market's
// local time, like the origin and gate; runs keep their UTC names in the hover text and table.
function weatherTimeline(w, m) {
  const intraday = !!m.intraday, H = 3600, OTHER = "color-mix(in srgb, var(--ink-soft) 40%, transparent)";
  const t0 = intraday ? w.day_start : Math.min(...w.models.map(r => r.used)) - 6 * H;
  const t1 = intraday ? w.day_end : w.gate + 2 * H;
  const L = 150, R = 20, W = 900, rowH = 30, top = 22, n = w.models.length, plotH = n * rowH, Hh = top + plotH + 30;
  const X = s => L + ((s - t0) / (t1 - t0)) * (W - L - R);
  const hm = s => { const d = new Date(s * 1000); return `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`; };
  const local = new Intl.DateTimeFormat("en-GB", { timeZone: m.tz, hour: "2-digit", minute: "2-digit", hourCycle: "h23" });
  const loc = s => local.format(new Date(s * 1000));
  const date = new Intl.DateTimeFormat("en-GB", { timeZone: m.tz, day: "numeric", month: "short" });
  const dur = s => `${Math.floor(s / H)}h${pad(Math.round((s % H) / 60))}`;
  // ponytail: one UTC offset for the whole window (no DST switch inside it).
  const utc = new Intl.DateTimeFormat("en-GB", { timeZone: m.tz, timeZoneName: "shortOffset" }).formatToParts(new Date(t0 * 1000)).find(p => p.type === "timeZoneName").value.replace("GMT", "UTC");
  const off = (+utc.slice(3) || 0) * H, city = m.city, zone = `${city} time (${utc})`;
  let svg = `<text x="${L - 10}" y="${top - 8}" text-anchor="end" style="fill:var(--ink-soft);font-family:var(--sans)">${esc(zone)}</text>`;
  for (let s = Math.ceil((t0 + off) / (3 * H)) * 3 * H - off; s <= t1; s += 3 * H) {  // grid every 3 local hours
    svg += `<line x1="${X(s)}" x2="${X(s)}" y1="${top}" y2="${top + plotH}" style="stroke:var(--grid)"/>`;
    svg += `<text x="${X(s)}" y="${top + plotH + 14}" text-anchor="middle" style="fill:var(--ink-soft)">${loc(s)}</text>`;
    if (loc(s) === "00:00") svg += `<text x="${X(s)}" y="${top + plotH + 27}" text-anchor="middle" style="fill:var(--ink-soft)">${date.format(new Date(s * 1000))}</text>`;
  }
  w.models.forEach((r, i) => {
    const y = top + i * rowH + rowH / 2;
    svg += `<text x="${L - 10}" y="${y + 4}" text-anchor="end" style="fill:var(--ink);font-family:var(--sans)">${esc(r.name)}</text>`;
    const inits = [];
    for (let s = Math.floor((t0 - r.latency) / r.cycle) * r.cycle; s < t1; s += r.cycle) inits.push(s);
    inits.sort((p, q) => (p === r.used) - (q === r.used));  // the run we read drawn last, on top
    // A run slower than the cycle (IFS: out 6h40 after init, every 6 h) overlaps the next one:
    // alternate lanes so each bar keeps its own end.
    const lanes = Math.ceil(r.latency / r.cycle);
    for (const s of inits) {
      const a = Math.max(s, t0), b = Math.min(s + r.latency, t1), used = !intraday && s === r.used;
      if (b <= a) continue;
      const yl = y + (lanes > 1 ? ((Math.round(s / r.cycle) % lanes) - (lanes - 1) / 2) * 9 : 0);
      const title = `${r.name} ${hm(s)} UTC run (${loc(s)} ${city}): available ~${loc(s + r.latency)} ${city} (${hm(s + r.latency)} UTC), ${dur(r.latency)} after init${used ? "; the run used" : ""}`;
      svg += `<g><title>${esc(title)}</title><rect x="${X(a)}" y="${yl - (used ? 4 : 2.5)}" width="${Math.max(2, X(b) - X(a))}" height="${used ? 8 : 5}" rx="${used ? 4 : 2.5}" style="fill:${used ? "var(--accent-ink)" : OTHER}"/>`;
      if (s + r.latency <= t1) svg += `<circle cx="${X(s + r.latency)}" cy="${yl}" r="${used ? 5 : 3.5}" style="fill:${used ? "var(--accent-ink)" : "var(--ink-soft)"};stroke:var(--surface);stroke-width:1.5"/>`;
      svg += `<rect x="${X(a)}" y="${yl - 5}" width="${Math.max(8, X(b) - X(a))}" height="10" fill="transparent"/></g>`;
    }
  });
  const vline = (s, color, dash, label) =>
    `<g><title>${esc(label)}</title><line x1="${X(s)}" x2="${X(s)}" y1="${top - 6}" y2="${top + plotH}" style="stroke:${color};stroke-width:2${dash ? `;stroke-dasharray:${dash}` : ""}"/></g>`;
  if (intraday) for (let s = Math.ceil(t0 / H) * H; s < t1; s += H) svg += vline(s, "var(--ink-soft)", "2 3", `Hourly intraday gate ${loc(s)} ${m.city}`);
  else {
    svg += vline(w.origin, "var(--base)", "6 4", `Origin ${loc(w.origin)} ${m.city} (${hm(w.origin)} UTC)`);
    svg += vline(w.submit, "var(--cont)", "2 3", `Live run ${loc(w.submit)} ${m.city} (${hm(w.submit)} UTC)`);
    svg += vline(w.gate, "var(--ink)", "", `Predico gate ${loc(w.gate)} ${m.city} (${hm(w.gate)} UTC)`);
  }
  const legend = intraday
    ? `<span class="legend-i"><span class="sw" style="border-color:${OTHER};border-top-width:6px"></span>run: init to availability</span><span class="legend-i"><span class="sw dot" style="border-color:var(--ink-soft)"></span>hourly intraday gates</span>`
    : `<span class="legend-i"><span class="sw thick" style="border-color:var(--accent-ink)"></span>run used</span><span class="legend-i"><span class="sw" style="border-color:${OTHER};border-top-width:6px"></span>other runs: init to availability</span><span class="legend-i"><span class="sw dash" style="border-color:var(--base)"></span>origin ${loc(w.origin)} ${m.city}</span><span class="legend-i"><span class="sw dot" style="border-color:var(--cont)"></span>live run ${loc(w.submit)}</span><span class="legend-i"><span class="sw" style="border-color:var(--ink)"></span>Predico gate ${loc(w.gate)} ${m.city}</span>`;
  const rows = w.models.map(r => {
    const runs = Array.from({ length: 24 / (r.cycle / H) }, (_, k) => pad((k * r.cycle) / H)).join(", ");
    return `<tr><td>${esc(r.name)}</td><td class="mono">${runs}</td><td class="n">${dur(r.latency)}</td>${intraday ? "" : `<td class="mono">${hm(r.used)} UTC, ${fmtDay(new Date(r.used * 1000).toISOString().slice(0, 10))}</td><td class="n">${loc(r.used + r.latency)}</td><td class="n">${dur(w.submit - r.used - r.latency)}</td>`}</tr>`;
  }).join("");
  return `<div class="card"><div class="card-head"><div><h2>Weather runs and gates</h2><p class="sub">${intraday
      ? `Today (${fmtDay(w.day)}). Each hourly run reads the latest run of every model available at that moment.`
      : `Session of D-1 = ${fmtDay(w.day)}. Highlighted: the run each model contributes to the live run at ${loc(w.submit)} ${m.city}.`}</p></div></div>
    <div class="chart" style="overflow-x:auto"><svg viewBox="0 0 ${W} ${Hh}" width="100%" role="img" aria-label="Timeline of weather model runs, their availability and the gate; the table below lists the same" style="font:11px var(--mono);display:block;min-width:640px">${svg}</svg></div>
    <div class="legend sub">${legend}</div>
    <div class="tablewrap"><table><thead><tr><th>Model</th><th>Runs (UTC)</th><th class="n">Out after</th>${intraday ? "" : `<th>Run used</th><th class="n">Out at (${esc(city)})</th><th class="n">Margin to live run</th>`}</tr></thead><tbody>${rows}</tbody></table></div></div>`;
}

// --- Countries and variables (Predico resources) -------------------------------------------
// data: build.py MARKETS key (target/<data>.json, features.json, geo.json, weather.json).
// city/tz/gateLocal/source/missingTruth/about: tab texts.
const de50Hertz = (name, what) => (from, to) => `Target German ${name} from ${from} to ${to} at 15-min granularity: ENTSO-E actual generation, ${what}, 50Hertz control area. As Predico does, points the curve omits repeat the previous value (curve type A03).`;
const COUNTRIES = [
  { id: "es", name: "Spain", program: "EDP", data: "es-mfrr", catalog: true, city: "Madrid", tz: "Europe/Madrid", gateLocal: "17:00 Madrid on D-1", source: "ESIOS",
    missingTruth: "Quarter-hours without truth (no mFRR activation, so no price) are left out.",
    about: (from, to, v) => `Target Spanish ${v === "price" ? "mFRR price (EUR/MWh)" : "mFRR energy (net MWh per quarter-hour, upward positive)"} from ${from} to ${to} at 15-min granularity. Missing energy is filled with 0 (no activation); missing price stays empty. No data during the Iberian blackout (28 Apr – 6 May 2025).`,
    vars: [{ id: "energy", name: "mFRR energy", resource: "spain_mfrr_energy" }, { id: "price", name: "mFRR price", resource: "spain_mfrr_price" }] },
  { id: "de", name: "Germany", program: "50Hertz", ended: "Predico's 50Hertz challenge ended on 31 December 2026: no live forecasts after 1 January 2027.", city: "Berlin", tz: "Europe/Berlin", gateLocal: "15:00 Berlin on D-1", source: "ENTSO-E", missingTruth: "",
    vars: [
      { id: "wind", name: "Wind", resource: "germany_wind_50hertz_ca", data: "de-wind", about: de50Hertz("wind", "offshore + onshore (A75 B18 + B19)") },
      { id: "solar", name: "Solar", resource: "germany_solar_50hertz_ca", data: "de-solar", about: de50Hertz("solar", "solar (A75 B16)") },
    ] },
  { id: "be", name: "Belgium", program: "Elia", data: "be-solar", city: "Brussels", tz: "Europe/Brussels", gateLocal: "10:00 Brussels on D-1", source: "Elia", missingTruth: "",
    about: (from, to) => `Target Belgian solar from ${from} to ${to} at 15-min granularity: Elia's measured PV, Belgium total (TSO and DSO connected). Elia dataset ods032 up to 25 Oct 2026, then ods209 and ods210, as Predico scores it; the same series scores the D+1 and the intraday sessions.`,
    vars: [
      { id: "solar", name: "Solar D+1", resource: "belgium_solar_opendata_elia" },
      { id: "solar-intraday", name: "Solar intraday", resource: "belgium_solar_opendata_elia", intraday: true, gateLocal: "every hour, intraday" },
    ] },
];
const TABS = { live: renderLive, backtest: renderBacktest, target: renderTarget, inputs: root => (mk().catalog ? renderInputs : renderFeatures)(root), stats: renderStats };
const TAB_NAMES = { live: "Live", backtest: "Backtest", target: "Target data", inputs: "Input features" };
const saved = (() => { try { return JSON.parse(localStorage.getItem("sel")) ?? {}; } catch { return {}; } })();
let sel = { c: "es", v: "energy", tab: "live" };

// Hash: #<country>/<variable>/<section>; missing parts fall back to the last choice.
function parseHash() {
  const [a, b, c] = location.hash.slice(1).split("/");
  if (TABS[a]) return { ...sel, ...saved, tab: a };  // old links: #live, #backtest, ...
  const C = COUNTRIES.find(x => x.id === a) ?? COUNTRIES.find(x => x.id === saved.c) ?? COUNTRIES[0];
  const V = C.vars.find(x => x.id === b) ?? C.vars.find(x => x.id === saved.v) ?? C.vars[0];
  return { c: C.id, v: V.id, tab: TAB_NAMES[c] ? c : TAB_NAMES[saved.tab] ? saved.tab : "live" };
}
const href = (c, v, tab) => `#${c}/${v}/${tab}`;

// Intraday sessions (Belgian solar): Live = the freshest published forecast at lead 0 (the latest
// run before each quarter-hour's hourly gate) against Elia's most recent forecast at the same
// gate (build.py intraday); Backtest = results/<target>/intraday. Predico's ranking: horizon 0.
async function renderIntraday(root, tab) {
  const [all, meta, live] = await Promise.all([json("intraday.json").catch(() => ({})), json("meta.json"), json("live.json").catch(() => ({}))]);
  const m = mk(), short = shortsOf(m, meta)[0], D = all[short] ?? {}, unit = meta.units[short];
  if (tab === "backtest") {
    const bt = D.backtest ?? [];
    root.innerHTML = `<div class="head"><div><h1>Intraday backtest</h1><p class="lede">Each forecast is issued for the hourly intraday gates with the data available at the issue time, scored per local day.</p></div></div>
      <div class="card"><div class="card-head"><div><h2>Configs</h2></div></div>${bt.length ? `<div class="tablewrap"><table><thead><tr><th>Model</th><th>Period</th><th class="n">Days</th><th class="n">RMSE (${unit})</th><th class="n">Winkler (${unit})</th><th class="n">Coverage</th></tr></thead><tbody>${bt.map(r => `<tr><td title="${esc(r.config)}">${esc(cfgLabel(r.config.replace(/_intraday\d+h$/, "")))}</td><td>${fmtDay(r.from)} – ${fmtDay(r.to)}</td><td class="n">${r.days}</td><td class="n">${f1(r.rmse)}</td><td class="n">${f1(r.winkler)}</td><td class="n ${covClass(r.coverage)}">${pct(r.coverage)}</td></tr>`).join("")}</tbody></table></div>` : `<p class="empty">No intraday backtest is published yet.</p>`}</div>`;
    return;
  }
  const head = `<div class="head"><div><h1>Intraday live forecasts</h1><p class="lede">For each quarter-hour, the latest run before its hourly gate (lead 0), against Elia's most recent forecast at the same gate.</p></div></div>`;
  if (!D.q50) { root.innerHTML = `${head}<div class="card"><p class="empty">No intraday forecasts are published yet.</p></div>`; return; }
  const n = D.q50.length, x = Array.from({ length: n }, (_, i) => D.start + i * STEP);
  const fc = dailyScores(x, D.q10, D.q50, D.q90, D.obs);
  // Elia's forecast is scored only on the days its archive covers, and the forecast on the same quarter-hours.
  const both = D.q50.map((v, i) => (D.e50[i] != null ? v : null)), obsE = D.obs.map((v, i) => (D.e50[i] != null ? v : null));
  const fcE = new Map(dailyScores(x, D.q10, both, D.q90, obsE).map(d => [d.key, d]));
  // Only days the archive covers almost whole (a partial day is mostly night: ratios blow up).
  const nDay = new Map(fc.map(d => [d.key, d.n]));
  const el = new Map(dailyScores(x, D.e10, D.e50, D.e90, obsE).filter(d => d.n >= 0.9 * (nDay.get(d.key) ?? 96)).map(d => [d.key, d]));
  const off = (live.targets?.[short]?.official ?? []).filter(r => r.horizon === 0);
  root.innerHTML = `${head}
    <div class="card"><div class="card-head"><div><h2>Forecast vs measured</h2></div><div class="controls">${seg("id-r", [["3", "3 days"], ["14", "14 days"], ["all", "All"]], "3")}</div></div>
      <div class="chart" id="id-chart"></div>
      <div class="legend"><span class="legend-i"><span class="sw" style="border-color:var(--obs)"></span>Observed (Elia)</span><span class="legend-i"><span class="sw thick" style="border-color:var(--sub)"></span>Forecast at lead 0</span><span class="legend-i"><span class="sw box"></span>Interval (q10–q90)</span><span class="legend-i"><span class="sw dash" style="border-color:var(--tso)"></span>Elia most recent forecast</span></div></div>
    <div class="card"><div class="card-head"><div><h2>Daily scores at lead 0</h2></div></div>
      <div class="tablewrap" style="max-height:520px"><table><thead><tr><th rowspan="2">Day</th><th class="n sep" colspan="3">RMSE (${unit})</th><th class="n sep" colspan="3">Winkler (${unit})</th><th class="n sep" colspan="2">Coverage</th></tr>
        <tr><th class="n sep">Forecast</th><th class="n">Elia</th><th class="n">Ratio</th><th class="n sep">Forecast</th><th class="n">Elia</th><th class="n">Ratio</th><th class="n sep">Forecast</th><th class="n">Elia</th></tr></thead>
        <tbody>${[...fc].reverse().map(d => { const a = fcE.get(d.key), e = el.get(d.key), r = k => (a && e?.[k] ? a[k] / e[k] : null);
          return `<tr><td class="mono" style="white-space:nowrap">${fmtDay(d.key)}</td><td class="n sep">${f1(d.rmse)}</td><td class="n muted">${f1(e?.rmse)}</td><td class="n ${relClass(r("rmse"))}">${r("rmse") == null ? "–" : f3(r("rmse"))}</td><td class="n sep">${f1(d.winkler)}</td><td class="n muted">${f1(e?.winkler)}</td><td class="n ${relClass(r("winkler"))}">${r("winkler") == null ? "–" : f3(r("winkler"))}</td><td class="n sep ${covClass(d.coverage)}">${pct(d.coverage)}</td><td class="n muted">${pct(e?.coverage)}</td></tr>`; }).join("")}</tbody></table></div>
      <p class="note">Ratio: the forecast's score divided by Elia's on the quarter-hours both cover; below 1 is better. Elia's forecast is available from the start of its archive only. Predico scores intraday over all 24 leads, not lead 0 alone.</p></div>
    <div class="card"><div class="card-head"><div><h2>Predico ranking</h2></div></div>${off.length ? (() => {
      const mo = off.map(r => r.day).sort().at(-1).slice(0, 7), rk = off.filter(r => r.day.startsWith(mo));
      return `<div class="kpis">${[["deterministic", "RMSE"], ["probabilistic", "Winkler"]].map(([t, l]) => { const rs = rk.filter(r => r.track === t), z = rs.at(-1); return rs.length ? kpi(`Average rank, ${l}`, f1(mean(rs.map(r => r.rank))), `${MON[+mo.slice(5) - 1]} ${mo.slice(0, 4)}, of ${Math.round(mean(rs.map(r => r.participants)))}`) + kpi(`Standing, ${l}`, z.standing == null ? "–" : `${z.standing}<span class="muted" style="font-size:14px"> / ${z.standing_of}</span>`) : ""; }).join("")}</div>`;
    })() : `<p class="empty">No official intraday scores yet.</p>`}</div>`;
  let range = "3";
  const c = mount(root.querySelector("#id-chart"), (w, h) => new uPlot({
    width: w, height: h, tzDate: tzUTC, legend: { show: false }, scales: { x: { time: true } },
    cursor: { drag: { x: true, y: false }, points: { size: 6, width: 2, fill: css("--surface") }, bind: { dblclick: () => () => { setR(range); return null; } } },
    series: [{}, { stroke: css("--accent"), width: 1, dash: [2, 3], points: { show: false } }, { stroke: css("--accent"), width: 1, dash: [2, 3], points: { show: false } },
      line("Forecast", css("--sub"), { width: 4 }), line("Elia most recent", css("--tso"), { width: 1.5, dash: [8, 3, 2, 3] }), line("Observed", css("--obs"), { width: 2 })],
    bands: [{ series: [2, 1], fill: css("--band") }],
    axes: axes(`Solar (${unit})`),
    plugins: [tooltip(seriesRows(fmtUTC))],
  }, [x, D.q10, D.q90, D.q50, D.e50, D.obs], root.querySelector("#id-chart")), chartHeight);
  c.keepX = true;
  const setR = r => { range = r; const max = x[n - 1] + STEP; c.inst.setScale("x", { min: r === "all" ? x[0] : Math.max(x[0], max - +r * 86400), max }); };
  setR(range);
  onSeg(root, "id-r", setR);
}

function drawNav() {
  const C = COUNTRIES.find(x => x.id === sel.c), t = TAB_NAMES[sel.tab] ? sel.tab : "live";  // stats: not per country
  document.querySelector('.links a[href="#stats"]')?.toggleAttribute("aria-current", sel.tab === "stats");
  document.getElementById("countries").innerHTML = COUNTRIES.map(c => `<a href="${href(c.id, c.id === sel.c ? sel.v : c.vars[0].id, t)}"${c.id === sel.c && sel.tab !== "stats" ? ' aria-current="page"' : ""}>${esc(c.name)}</a>`).join("");
  document.getElementById("vars").innerHTML = sel.tab === "stats" ? "" : C.vars.map(v => `<a class="chip" href="${href(C.id, v.id, t)}"${v.id === sel.v ? ' aria-current="page"' : ""}>${esc(v.name)}</a>`).join("") + (C.ended ? `<span class="ended" role="status">${esc(C.ended)}</span>` : "");
  document.getElementById("sections").innerHTML = Object.entries(TAB_NAMES).map(([k, l]) => `<a href="${href(sel.c, sel.v, k)}"${k === sel.tab ? ' aria-current="page"' : ""}>${esc(l)}</a>`).join("");
}

function show() {
  sel = parseHash();
  try { localStorage.setItem("sel", JSON.stringify(sel)); } catch {}
  drawNav();
  const tab = sel.tab;
  document.querySelectorAll("section[data-tab]").forEach(s => (s.hidden = s.dataset.tab !== tab));
  const root = document.getElementById(`tab-${tab}`), key = `${sel.c}/${sel.v}`;
  if (root.dataset.key === key) return;
  root.dataset.key = key;
  root.innerHTML = `<p class="empty">Loading…</p>`;
  (mk().intraday && (tab === "live" || tab === "backtest") ? renderIntraday(root, tab) : TABS[tab](root)).catch(e => { root.innerHTML = `<div class="card"><p class="empty">Could not load this tab: ${esc(e.message)}</p></div>`; console.error(e); });
}
addEventListener("hashchange", show);
(document.fonts?.ready ?? Promise.resolve()).then(show);
