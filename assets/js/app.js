/**
 * GRAVITY — site controller.
 *
 * Reads the static feeds written by the pipeline (CONTRACTS.md §11–14:
 * today, model, evidence, scorecard, plus the optional live tape and the
 * full-universe lookup), renders every section, and wires the board, the
 * lookup table and the dossier drawer.
 *
 * Honesty: every missing value renders as "—"; nothing is imputed, rounded
 * into a different claim, or invented here. Probabilities always sit next to
 * the base rate they should be read against. A section whose field is absent
 * from the feed is hidden or says so — it never fills in.
 */

import { unlockSite, siteJSON, newerThan, currentSeq, fileSeq, newerFile, lockNow } from './lock.js';
import {
  DASH, isNum, esc, safeUrl, extLink, pct, pctUnits, price, compact, money, fixed, signedMoney,
  parseDay, fmtDay, parseTs, fmtTimeET, fmtStamp, etDate, ago, daysBetween, marketPhaseNow,
  CAT_LABEL, SUPPLY_CATS, humanize, ASIA, $, $$, prefersReducedMotion, fallbackLinks,
} from './util.js';
import {
  sparkline, probBar, familyBars, squeezeMeter, severity, priceChart, equityChart,
  calibrationChart, whisker, miniLine, intradayChart, sparkCloses, FAMILIES, FAMILY_LABEL, FAMILY_HELP,
  ATTR_FAMILIES, ATTR_LABEL, ATTR_HELP,
} from './charts.js';
import { mountField } from './field.js';

const LWC_URL = 'assets/vendor/lightweight-charts.standalone.production.js';   // served from this site (see assets/vendor/VENDOR)
const LWC_SRI = 'sha384-OK7vELvjHdhUFi31JYioPIcRHTROLdcDa6ZsNWgvgLaKj+9JqhU0Ad8g4wz3CXjA';
const WIRE_SHOW = 14;
const DAYS_SHOW = 20;
const LOOKUP_PAGE = 50;
const LIVE_POLL_MS = 5 * 60e3;

const S = {
  today: null,
  model: null,
  evidence: null,
  scorecard: null,
  live: null,
  liveAt: 0,
  errors: {},
  base: null,
  sample: false,
  newer: false,
  lastModified: null,
  recs: new Map(),
  sort: { key: 'rank', dir: 1 },
  filters: new Set(),
  tab: 'm0',
  field: null,
  disposers: { record: [], live: [] },
  uni: { status: 'idle', rows: [], bySym: new Map(), asof: null, session: null, fallback: false },
  look: { q: '', sort: 'prob', dir: -1, page: 0, filters: new Set() },
  size: 50000,
  sizeLab: null,
};

/* ── small helpers ─────────────────────────────────────────────────────── */
const arr = (x) => (Array.isArray(x) ? x : []);
const obj = (x) => (x && typeof x === 'object' && !Array.isArray(x) ? x : {});
const txt = (s) => (s == null || s === '' ? DASH : esc(s));
const liftTxt = (x) => (isNum(x) ? `${x.toFixed(x >= 10 ? 0 : 1)}×` : DASH);
const int = (x) => (isNum(x) ? Math.round(x).toLocaleString('en-US') : DASH);
const pad2 = (n) => String(n).padStart(2, '0');
const empty = (html) => `<p class="empty">${html}</p>`;


/** Dump odds as shown everywhere: "≥" when the model's output sits at the
 * out-of-sample cap (the true odds may be higher; history can't tell). */
function fmtProb(p, d = 0) {
  if (!p || !isNum(p.prob_dump)) return pct(null);
  if (p.model_used !== 'm0' && p.model_used !== 'm1') return pct(p.prob_dump, d);   // unknown model → no cap claim
  const cap = obj(obj(obj(S.today).model).prob_cap)[p.model_used];
  return `${isNum(cap) && p.prob_dump >= cap - 1e-4 ? '≥' : ''}${pct(p.prob_dump, d)}`;
}

/** The $30K board's walk-forward record (model.json "liquid") for the model that ranked it. */
function liqReport(which) {
  const liq = obj(obj(S.model).liquid);
  const honestM1 = which === 'm1' && obj(S.model).morning_set && S.model.morning_set !== 'official';
  const key = honestM1 && liq.m1 ? 'm1' : 'm0';
  return { liq, key, rep: obj(liq[key]) };
}
const liqBand = (rep, lo, hi) => arr(rep.bands).find((b) => b && b.lo === lo && b.hi === hi) || null;
const BOARD_MIN = () => (isNum(obj(obj(S.today).model).board_min_usd) ? S.today.model.board_min_usd : isNum(obj(obj(S.model).liquid).size) ? S.model.liquid.size : 30000);

/** One honest sentence about how the #1 has fared historically (model.json walk-forward). */
function backtestLine(which) {
  const oneT = obj(obj(S.today).top).one;
  if (oneT && oneT.model) {
    const ms = obj(S.model).morning_set;
    const okey = oneT.model === 'm1' && ms && ms !== 'official' ? 'm1' : 'm0';
    const r = obj(obj(obj(obj(S.model).one)[okey]).overall);
    if (isNum(r.hit)) {
      const q = oneT.min_usd || 100000;
      const net = isNum(r[`net_${q}`]) ? ` — after each pick's own estimated cost, a short ${shortPL(r[`net_${q}`])} per trade at ${sizeLabel(q)}${isNum(r.net_500000) ? `, ${shortPL(r.net_500000)} at $500K` : ''}${isNum(r.net_1000000) ? `, ${shortPL(r.net_1000000)} at $1M` : ''}` : '';
      return ` Backtest of the ONE (${okey === 'm1' ? (ms === 'pm' ? 'morning version, with the last pre-market trade before 8:00 ET' : 'morning version, with extended-hours trading before 9:00 ET') : oneT.model === 'm1' ? 'close-only version — the morning version has no honest backtest under this morning set' : 'close-only version'}; point-in-time universe, walk-forward, ${int(r.days)} sessions): it fell 5%+ open→close on ${Math.round(r.hit * 100)}% of sessions and 10%+ on ${Math.round((r.big10 || 0) * 100)}%, rose 5%+ instead on ${Math.round((r.pump || 0) * 100)}%, spiked 20%+ above the open on ${Math.round((r.squeeze || 0) * 100)}%, averaging ${pct(r.mean_oc, 1, true)} open→close before costs (median ${pct(r.median_oc, 1, true)})${net}. A tilt in the odds, never a sure thing.`;
    }
  }
  const { liq, key: lkey, rep } = liqReport(which);
  const b1 = liqBand(rep, 1, 1);
  const tmod = obj(obj(S.today).model);
  if (isNum(tmod.board_min_usd) && tmod.board_ranker !== 'liq') {
    return ` This board is limited to names that can take a ${sizeLabel(tmod.board_min_usd)} short, but the ${sizeLabel(tmod.board_min_usd)} ranker was unavailable this run, so it is ranked by dump odds — a combination with no backtest of its own.`;
  }
  if (b1 && isNum(b1.hit) && tmod.board_ranker === 'liq') {
    const sz = sizeLabel(isNum(liq.size) ? liq.size : BOARD_MIN());
    const onF = arr(obj(obj(S.model).features).liq_m1).includes('on_filings');
    const scope = lkey === 'm1' ? `the morning version of this rule (adds the last pre-market trade${onF ? ' and SEC filings accepted overnight, both' : ''} before 8:00 ET)` : 'this rule (close-only inputs)';
    const net = isNum(b1.net) ? ` — after each pick's own estimated cost at ${sz} (average ${pct(b1.cost, 1)}), a short ${shortPL(b1.net)} per trade` : '';
    return ` Backtest of ${scope} among names that could take a ${sz} short without moving the price (point-in-time universe, no Rule-201 names): the #1 fell 5%+ open→close on ${Math.round(b1.hit * 100)}% of sessions${isNum(b1.squeeze) ? `, spiked 20%+ above the open on ${Math.round(b1.squeeze * 100)}%` : ''}${isNum(b1.mean_oc) ? `, averaging ${pct(b1.mean_oc, 1, true)} open→close before costs` : ''}${net}. A tilt in the odds, never a sure thing.`;
  }
  const oos = (S.model && S.model.oos) || {};
  // M1's walk-forward only describes the live rule when it was trained on what the
  // 9:05 run knows (morning_set ≠ "official"); otherwise quote M0 and say so.
  const honestM1 = which === 'm1' && oos.m1 && obj(S.model).morning_set && S.model.morning_set !== 'official';
  const key = honestM1 ? 'm1' : 'm0';
  const m = oos[key];
  if (!m) return '';
  const scope = honestM1 ? (S.model.morning_set === 'pm' ? 'this morning rule, trained on the last pre-market trade before 8:00 ET (live inputs come from same-day bars, which Yahoo sometimes revises later)' : 'this morning rule, trained on extended-hours trades before 9:00 ET (live inputs come from same-day bars, which Yahoo sometimes revises later)')
    : which === 'm1' ? 'the close-only version of this rule (today\'s ranking also used a pre-market price, which has no backtest of its own)'
    : 'this exact rule';
  const hit = isNum(m.pub1_hit) ? m.pub1_hit : m.top1_hit;
  const sqr = isNum(m.pub1_squeeze_rate) ? m.pub1_squeeze_rate : m.top1_squeeze_rate;
  const avg = isNum(m.pub1_mean_oc) ? m.pub1_mean_oc : m.top1_mean_oc;
  if (!isNum(hit)) return '';
  const r10 = obj(obj(obj(obj(S.model).sim)[key]).realistic)['10000'];
  const net = r10 && isNum(r10.net_mean) ? ` — after each pick's own estimated cost at $10K, a short ${shortPL(r10.net_mean)} per trade` : '';
  return ` Backtest of ${scope} (point-in-time universe, no Rule-201 names, ≥$300K daily volume): the #1 fell 5%+ open→close on ${Math.round(hit * 100)}% of sessions${isNum(sqr) ? `, spiked 20%+ above the open on ${Math.round(sqr * 100)}%` : ''}${isNum(avg) ? `, averaging ${pct(avg, 1, true)} open→close before costs` : ''}${net}. A tilt in the odds, never a sure thing.`;
}

function host(u) {
  const s = safeUrl(u);
  if (!s) return null;
  try {
    return new URL(s).hostname.replace(/^www\./, '');
  } catch {
    return null;
  }
}

function setHTML(sel, html) {
  const el = typeof sel === 'string' ? $(sel) : sel;
  if (el) el.innerHTML = html;
  return el;
}

function safe(name, fn) {
  try {
    fn();
  } catch (e) {
    console.error(`[gravity] ${name} failed`, e);
  }
}

function dispose(list) {
  while (list.length) {
    const d = list.pop();
    try {
      if (typeof d === 'function') d();
    } catch { /* already gone */ }
  }
}

const PHASE_LABEL = {
  'pre-market': 'Pre-market', open: 'Market open', 'after-hours': 'After hours', closed: 'Market closed',
};
const STATUS_LABEL = { ETB: 'Easy to borrow', HTB: 'Hard to borrow', NONE: 'No borrow', UNKNOWN: 'Borrow unknown' };
const RED_FLAG = /^(OFFERING|ATM|DILUTION|PUMP|GAP|RUN)\b/;
const SOLID_FLAG = /^(NO BORROW|HALTED)$/;
const STRENGTH = { 1: 'mild', 2: 'moderate', 3: 'strong' };

const isAsia = (p) => arr(p.flags).includes('ASIA') || ASIA.has(p.country);
const sqWord = (v) => (!isNum(v) ? 'unknown' : v >= 70 ? 'high' : v >= 45 ? 'elevated' : 'low');

function lastBar(rows) {
  const r = arr(rows).filter((x) => Array.isArray(x) && isNum(x[4]));
  return r.length ? r[r.length - 1] : null;
}

/** A supply filing (offering / ATM / toxic financing / unregistered sale) in the 24 h before publish. */
function freshSupply(p) {
  const gen = parseTs(S.today && S.today.generated_at) || new Date();
  const cutoff = gen.getTime() - 24 * 3600e3;
  return arr(p.filings).some((e) => {
    if (!e || !SUPPLY_CATS.has(e.category)) return false;
    const t = parseTs(e.accepted);
    if (t) return t.getTime() >= cutoff && t.getTime() <= gen.getTime() + 3600e3;
    return typeof e.date === 'string' && e.date >= etDate(new Date(cutoff));
  });
}

/* ── shared fragments ──────────────────────────────────────────────────── */
function flagChips(flags, max = 99) {
  const f = arr(flags).filter(Boolean);
  if (!f.length) return '<span class="muted">No flags</span>';
  const shown = f.slice(0, max).map((x) => {
    const s = String(x);
    const cls = RED_FLAG.test(s) ? ' chip--red' : SOLID_FLAG.test(s) ? ' chip--solid' : '';
    return `<span class="chip${cls}">${esc(s)}</span>`;
  }).join('');
  const more = f.length > max ? `<span class="chip">+${f.length - max}</span>` : '';
  return `<span class="chips">${shown}${more}</span>`;
}

function borrowText(sh) {
  const s = obj(sh);
  const bits = [];
  if (isNum(s.fee_rate)) bits.push(`${pctUnits(s.fee_rate, s.fee_rate >= 10 ? 0 : 1)}/yr`);
  if (isNum(s.available)) bits.push(`${compact(s.available)} sh`);
  return bits.join(' · ') || (s.status === 'UNKNOWN' ? 'file unavailable' : DASH);
}

function borrowChip(sh) {
  const st = obj(sh).status || 'UNKNOWN';
  const cls = st === 'NONE' ? ' chip--solid' : '';
  return `<span class="chip${cls}" title="${esc(STATUS_LABEL[st] || st)}">${esc(st === 'NONE' ? 'No borrow' : st)}</span>`;
}

function borrowInline(sh) {
  return `<span class="borrow">${borrowChip(sh)}<span class="borrow__txt">${esc(borrowText(sh))}</span></span>`;
}

function reasonsList(reasons) {
  const rs = arr(reasons).filter((r) => r && r.text);
  if (!rs.length) return empty('No itemized reasons in this feed.');
  return `<ol class="reasons">${rs.map((r, i) => {
    const h = host(r.url);
    const fam = FAMILY_LABEL[r.family] || humanize(r.family) || 'Signal';
    const str = STRENGTH[r.strength] ? `<span class="str">${STRENGTH[r.strength]}</span>` : '';
    const src = h ? extLink(r.url, `${h} ↗`, 'src') : '';
    return `<li><span class="n">${pad2(i + 1)}</span><div><span class="fam">${esc(fam)}${str}</span><p>${esc(r.text)}</p>${src}</div></li>`;
  }).join('')}</ol>`;
}

function topReasons(reasons, n = 3) {
  return arr(reasons)
    .map((r, i) => ({ r, i }))
    .sort((a, b) => (b.r.strength || 0) - (a.r.strength || 0) || a.i - b.i)
    .slice(0, n)
    .map((x) => x.r);
}

function linksRow(p, label) {
  const own = obj(p && p.links);
  const entries = Object.keys(own).length ? Object.entries(own) : Object.entries(fallbackLinks(p.symbol));
  const a = entries.map(([k, u]) => (safeUrl(u) ? extLink(u, k) : '')).join('');
  return `<nav class="links" aria-label="${esc(label || `Research links for ${p.symbol}`)}">${a}</nav>`;
}

function filingTable(filings) {
  const fs = arr(filings).filter(Boolean);
  if (!fs.length) return empty('No filings in this feed.');
  const rows = fs.map((e) => {
    const when = parseTs(e.accepted) ? fmtStamp(e.accepted) : fmtDay(e.date, { weekday: false, year: true });
    const cat = CAT_LABEL[e.category] || humanize(e.category) || 'Filing';
    const extra = [];
    if (arr(e.items).length) extra.push(`Items ${arr(e.items).join(', ')}`);
    if (arr(e.text_tags).length) extra.push(arr(e.text_tags).map(humanize).join(', '));
    return `<tr><td>${esc(when)}</td><td class="f">${txt(e.form)}</td><td>${extLink(e.url, cat)}${extra.length ? ` <span class="muted">· ${esc(extra.join(' · '))}</span>` : ''}</td></tr>`;
  }).join('');
  return `<div class="table-scroll"><table class="ftable"><caption class="sr-only">SEC filings, newest first</caption><tbody>${rows}</tbody></table></div>`;
}

function newsList(news) {
  const ns = arr(news).filter((n) => n && n.title);
  if (!ns.length) return empty('No recent headlines in this feed.');
  return `<ul class="lst">${ns.map((n) => {
    const tone = n.polarity < 0 ? 'Bearish' : n.polarity > 0 ? 'Bullish' : '';
    const meta = [fmtStamp(n.published), n.source, tone, arr(n.tags).map(humanize).join(', ')].filter((x) => x && x !== DASH);
    return `<li><span class="meta">${esc(meta.join(' · ') || DASH)}</span>${extLink(n.url, n.title)}</li>`;
  }).join('')}</ul>`;
}

/* ── data loading ──────────────────────────────────────────────────────── */
async function getJSON(name) {
  try {
    const meta = {};
    const obj = await siteJSON(name, meta);       // fetched encrypted, decrypted in this browser only
    if (name === 'today.json') S.lastModified = meta.lastModified || 'locked';
    return obj;
  } catch (e) {
    S.errors[name] = e && e.message ? e.message : String(e);
    return null;
  }
}

function indexRecords() {
  S.recs.clear();
  const t = S.today || {};
  const put = (p, ctx) => {
    if (p && p.symbol && !S.recs.has(p.symbol)) S.recs.set(p.symbol, { pick: p, ...ctx });
  };
  if (t.top && t.top.one) put(t.top, { where: 'one' });      // the ONE's record (its own size block and consensus) wins
  arr(t.board).forEach((p) => put(p, { where: 'board' }));
  if (t.top) put(t.top, { where: 'board' });
  arr(t.squeeze_zone).forEach((p) => put(p, { where: 'zone' }));
  // R42: the classic pick — its own record, unless the name is already the ONE / on the board / in the zone (that record wins
  // and carries the classic, so a zone name keeps its "why it's off the board")
  if (t.classic && t.classic.symbol) {
    const r = S.recs.get(t.classic.symbol);
    if (r) r.classic = t.classic;
    else put(t.classic, { where: 'classic' });
  }
  arr(t.swing_board).forEach((p) => put(p, { where: 'swing' }));
  if (twinsAnchor()) {
    arr(t.twins).forEach((tw) => { if (tw && tw.pick) put(tw.pick, { where: 'twin' }); });
    arr(t.twins).forEach((tw) => {
      const r = tw && S.recs.get(tw.symbol);
      if (r) r.twin = tw;
    });
  }
  arr(t.swing_board).forEach((p) => {
    const r = p && S.recs.get(p.symbol);
    if (r && r.where !== 'swing') r.swing = p;
  });
}

/** The #1 the lookalikes were measured against — only feeds that say so (§14) get a twins section. */
function twinsAnchor() {
  const a = S.today && S.today.twins_anchor;
  return typeof a === 'string' && a ? a : null;
}

/* ── top bar & banners ─────────────────────────────────────────────────── */
function renderBar() {
  const t = S.today;
  setHTML('#st-session', t && t.session_date ? `Session <b>${esc(fmtDay(t.session_date))}</b>` : DASH);
  setHTML('#st-run', t && t.run ? `${esc(humanize(t.run))} run` : DASH);
  const btn = $('#feeds-btn');
  const src = arr(t && t.sources);
  if (btn) {
    if (!src.length) {
      btn.innerHTML = 'Feeds —';
      btn.setAttribute('aria-label', 'Data feed health: not reported');
    } else {
      const ok = src.filter((s) => s && s.ok).length;
      btn.innerHTML = `<span class="sq${ok < src.length ? ' bad' : ''}" aria-hidden="true"></span>Feeds ${ok}/${src.length}`;
      btn.setAttribute('aria-label', `Data feeds: ${ok} of ${src.length} worked in this run. Show details`);
    }
  }
  const pop = $('#feeds-pop');
  if (pop) {
    const list = src.map((s) => {
      const detail = [s.detail, s.asof ? fmtStamp(s.asof) : null].filter(Boolean).join(' · ');
      return `<li><span class="st ${s.ok ? 'ok' : 'bad'}">${s.ok ? 'OK' : 'FAILED'}</span><span>${txt(s.name)}</span>${detail ? `<span class="dt">${esc(detail)}</span>` : ''}</li>`;
    }).join('');
    const gen = t && t.generated_at ? `during the ${esc(t.run || '')} run published ${esc(fmtStamp(t.generated_at))}` : 'during the last run';
    pop.innerHTML = `<h2>Data sources</h2><p>Whether each public feed answered ${gen}. A failed feed means its fields show “—”, never a guess.</p>${list ? `<ul class="feeds-list">${list}</ul>` : empty('This feed did not report source health.')}`;
  }
  tickBar();
}

function tickBar() {
  const t = S.today;
  const phase = marketPhaseNow();
  setHTML('#st-phase', `<b>${esc(PHASE_LABEL[phase] || phase)}</b>`);
  const upd = $('#st-updated');
  if (upd) {
    upd.textContent = t && t.generated_at ? `Updated ${ago(t.generated_at)}` : 'Not published';
    if (t && t.generated_at) upd.title = fmtStamp(t.generated_at, { year: true });
  }
  if (S.booted) renderBanners();         // the "morning run has not published" banner appears without a reload
}

function renderBanners() {
  const sb = $('#sample-banner');
  if (sb) sb.hidden = !S.sample;
  const msgs = [];
  const t = S.today;
  if (!t) {
    msgs.push(`<b>Today's feed could not be loaded</b> (${esc(S.errors['today.json'] || 'unknown error')}). Sections show what is available.`);
  } else {
    if (t.late) msgs.push('<b>Published after the open</b> — not counted in the track record.');
    if (t.fallback && t.fallback.text) msgs.push(`<b>Close-only page.</b> ${esc(t.fallback.text)}`);
    if (t.withheld && t.withheld.reason && (!t.generated_at || String(t.withheld.at) > String(t.generated_at))) msgs.push(`<b>The latest run was withheld</b> (${esc(t.withheld.reason)}) — this is the last page that passed the data checks.`);
    const nowEt = etDate();
    if (!S.sample && t.session_date && t.session_date < nowEt) {
      msgs.push(`<b>This radar is for ${esc(fmtDay(t.session_date))}.</b> Today's run has not published yet — treat every number here as stale.`);
    } else if (!S.sample && t.run === 'evening' && t.session_date === nowEt && fmtTimeET(new Date().toISOString()) >= '08:45') {
      // the evening page is dated for this session, so the check above never fires — but the morning run should have
      // replaced it by ~8:30 ET (the pre-market model, the futures read and the overnight 8-K label are missing)
      msgs.push("<b>This is last night's watchlist.</b> The morning run has not published yet (it normally lands by 8:30 ET) — the pre-market checks are missing.");
    }
  }
  if (S.newer) msgs.push('A newer run has been published. <button class="btn btn--quiet" type="button" data-reload>Reload</button>');
  const el = $('#stale-banner');
  if (!el) return;
  el.hidden = !msgs.length;
  setHTML($('.wrap', el), msgs.map((m) => `<p>${m}</p>`).join(''));
}

function toggleFeeds(force) {
  const btn = $('#feeds-btn');
  const pop = $('#feeds-pop');
  if (!btn || !pop) return;
  const open = typeof force === 'boolean' ? force : pop.hidden;
  pop.hidden = !open;
  btn.setAttribute('aria-expanded', String(open));
}

/* ── hero ──────────────────────────────────────────────────────────────── */
function stat(label, value, note) {
  return `<div><dt class="eyebrow">${label}</dt><dd>${value}${note ? `<small>${note}</small>` : ''}</dd></div>`;
}

function renderHero() {
  const t = S.today;
  const top = t && t.top;
  const titleWrap = $('#hero-title-wrap');
  const body = $('#hero-body');
  const cap = $('#hero-caption');
  const eyebrow = $('#hero-eyebrow');
  const art = $('#hero-art');
  if (S.field) { S.field.destroy(); S.field = null; }
  $$('.hero-guide, .replay', art).forEach((n) => n.remove());

  const one = t && t.top && t.top.one ? t.top.one : null;
  if (eyebrow) {
    eyebrow.textContent = one
      ? (one.stand_aside
        ? `The ONE · STAND ASIDE${t.session_date ? ` · ${fmtDay(t.session_date)}` : ''}${one.tier ? ` · ${one.tier} conviction` : ''}`
        : `The ONE · shortable at ${sizeLabel(one.min_usd || 100000)}+${t.session_date ? ` · ${fmtDay(t.session_date)}` : ''}${one.tier ? ` · ${one.tier} conviction` : ''}`)
      : (t && t.session_date ? `Today's #1 · ${fmtDay(t.session_date)}` : "Today's #1") + (t && t.top && isNum(t.top.rank) && t.top.rank > 1 ? ` · board rank ${t.top.rank}` : '');
  }

  if (!top) {
    let why = "Today's feed could not be loaded — reload in a minute.";
    if (t) {
      why = arr(t.board).length
        ? 'The feed has a board but no #1 was set.'
        : 'Nothing passed the borrow and squeeze-danger filters this session. The squeeze zone below lists what was held back.';
    }
    setHTML(titleWrap, `<div><h1 id="hero-title"><span class="hero-ticker hero-ticker--none">${t ? 'No clean #1 today' : 'Radar unavailable'}</span></h1><p class="hero-name">${esc(why)}</p></div>`);
    if (cap) cap.textContent = '';
    setHTML(body, '');
    return;
  }

  const sym = esc(top.symbol);
  const base = S.base;
  const tierRec = one ? obj(one.tier_record) : {};
  const oneRec = one ? obj(one.record) : {};
  const oneHit = one && isNum(tierRec.hit) ? tierRec.hit : one && isNum(oneRec.hit) ? oneRec.hit : null;
  // R44: on a weak-tape stand-aside the headline is the fall rate AFTER weak-tape days (the all-days rate would contradict it)
  const tapeA = one && one.stand_aside_reason === 'tape' ? obj(obj(obj(obj(one.tape).record).confirm).A) : {};
  const tapeHit = isNum(tapeA.n_dump) && isNum(tapeA.n) && tapeA.n > 0 ? tapeA.n_dump / tapeA.n : null;
  const probN = tapeHit != null ? Math.round(tapeHit * 100) : oneHit != null ? Math.round(oneHit * 100) : isNum(top.prob_dump) ? Math.round(top.prob_dump * 100) : null;
  const capV = obj(obj(t.model).prob_cap)[top.model_used === 'm1' ? 'm1' : 'm0'];
  const atCap = oneHit == null && isNum(capV) && isNum(top.prob_dump) && top.prob_dump >= capV - 1e-4;
  const where = [top.exchange, top.country].filter(Boolean).map(esc).join(' · ');
  const oneBase = one ? obj(obj(obj(S.model).one)[one.model]).base_dump : null;
  const gate = one ? obj(one.gate) : {};
  const gRec = obj(gate.record_gated);
  const conv = one ? obj(one.conviction) : {};
  const cRec = obj(conv.record);
  const tape = one ? obj(one.tape) : {};
  let standNote = '';
  if (one && one.stand_aside && one.stand_aside_reason === 'tape' && isNum(tape.iwm_r1)) {
    // R44: the weak-tape stand-aside — risk control (its counts are on the "Weak tape" line below: the hero must stay short)
    standNote = `<b>Stand aside today — weak tape.</b> IWM closed ${esc(pct(tape.iwm_r1, 1, true))} on ${esc(fmtDay(tape.asof, { weekday: false }))} (the rule: ${esc(pct(tape.threshold, 1, true))} or worse). Risk control, not an edge: after such days the #1 rose 10%+ about twice as often. No short is suggested. `;
  } else if (one && one.stand_aside && one.stand_aside_reason === 'conviction' && isNum(conv.p_d3)) {
    const k = obj(cRec.kept), al = obj(cRec.all);
    standNote = `<b>Stand aside today.</b> The conviction model gives ${sym} a ${esc(pct(conv.p_d3, 0))} chance of a 3%+ fall (the bar is ${esc(pct(conv.threshold, 0))}).${isNum(k.d3) && isNum(al.d3) ? ` Out of sample, the days it kept fell 3%+ ${esc(pct(k.d3, 0))} of the time, all days ${esc(pct(al.d3, 0))}.` : ''} No short is suggested. `;
  } else if (one && one.stand_aside && one.stand_aside_reason === 'earnings') {
    // R48-P (the owner's order of 2026-12-13): a results-reaction day — risk control (its record is on the "Reported since the close" line)
    standNote = '<b>Stand aside today — it just reported results.</b> In the top 10, report days swung wider both ways. Risk control, not an edge: in testing such #1s still fell on average. No short is suggested. ';
  } else if (one && one.stand_aside && (!one.stand_aside_reason || one.stand_aside_reason === 'tier')) {
    standNote = `<b>Stand aside today.</b> ${sym} is <b>${esc(one.tier)} conviction</b> (the gate needs ${esc(gate.min_tier || 'medium')} or better).${isNum(gRec.hit) && isNum(tierRec.hit) ? ` In the backtest the kept days dumped ${esc(pct(gRec.hit, 0))}, days like today ${esc(pct(tierRec.hit, 0))}.` : ''} No short is suggested. `;
  } else if (one && one.stand_aside) {
    standNote = '<b>Stand aside today.</b> No short is suggested. ';    // never another rule's words for a reason not named above
  } else if (one && isNum(conv.p_d3)) {
    standNote = `Conviction model: ${esc(pct(conv.p_d3, 0))} estimated chance of a 3%+ fall (the bar is ${esc(pct(conv.threshold, 0))}) — a kept day. `;
  }
  // R35 forward test: on down nights for the Nasdaq-100 futures, a caution labelled as an observation under test
  const nqC = obj(obj(t.futures).caution);
  const nqNote = nqC.text ? `<b>Down night.</b> ${esc(nqC.text)} ` : '';
  // S9 (program 2026-12): the pick is on a Russell add list that takes effect after this session's close — a caution, never a pick change.
  // At most one caution sentence fits the bottom-anchored hero (two overflow it on phones and 1280-1366 px laptops), so on a stand-aside
  // day, a down night or a close-only morning it opens the "Russell addition" line below the hero instead
  const ruC = obj(top.russell);
  const closeOnly = top.model_used === 'm0' && t.run === 'morning';
  const ruNote = ruC.text && !nqC.text && !closeOnly ? `<b>Russell addition.</b> ${esc(ruC.text)} ` : '';
  // R37's prior-day tick (off unless switched on): which higher-ranked names it passed over because they fell yesterday
  const passed = one ? arr(obj(one.prior_day).passed_over) : [];
  const passNote = passed.length ? `Passed over ${passed.map((x) => `${esc(x.symbol)} (${esc(pct(x.r1, 1, true))} yesterday)`).join(', ')} under the prior-day rule. ` : '';
  // a stand-aside day keeps the hero short (on phones the title block grows upward into the eyebrow)
  // (on stand-aside days the down-night caution moves below the hero, to the "Down night" line)
  const lede = one && one.stand_aside && tapeHit != null
    ? `${standNote}${passNote}The ${esc(probN)}% is how often the #1 fell 5%+ open to close after weak-tape days in testing (${esc(int(tapeA.n_dump))} of ${esc(int(tapeA.n))} in the last year). History, not a promise.`
    : one && one.stand_aside && oneHit != null
    ? `${standNote}${passNote}The ${esc(probN)}% is how often the ONE fell 5%+ open to close on ${one.tier && isNum(tierRec.hit) ? `${esc(one.tier)}-conviction days` : 'its days'} in the walk-forward backtest. History, not a promise.`
    : oneHit != null
    ? `${standNote}${nqNote}${ruNote}${passNote}How often the ONE <b>fell 5%+ from open to close</b> on ${one.tier && isNum(tierRec.hit) ? `<b>${esc(one.tier)}-conviction</b> days` : 'its days'} in the walk-forward backtest (${esc(int(isNum(tierRec.days) && one.tier ? tierRec.days : oneRec.days))} days${one.tier && isNum(oneRec.hit) ? `; all days ${esc(pct(oneRec.hit, 0))}` : ''}${isNum(oneBase) ? `; a typical $100K-shortable stock ${esc(pct(oneBase, 1))}` : ''}). ${(() => { const r = one.tier && isNum(tierRec.hit) ? tierRec : oneRec; return isNum(r.pump) ? `It <b>rose 5%+</b> instead on ${esc(pct(r.pump, 0))} of those days${isNum(r.net_100000) ? ` and a short ${esc(shortPL(r.net_100000))} per trade after est. $100K costs` : ''}. ` : ''; })()}${top.model_used === 'm0' && t.run === 'morning' ? 'Scored close-only today (the pre-market check did not pass). ' : ''}History, not a promise.`
    : isNum(base)
    ? `${standNote}${one && one.stand_aside ? '' : nqNote + ruNote}${passNote}The model's odds of a <b>5%+ drop from open to close</b> this session — <b>${esc(liftTxt(top.lift))}</b> the ${esc(pct(base, 1))} base rate for an average eligible name.`
    : `${one && one.stand_aside ? standNote : ''}The model's odds of a <b>5%+ drop from open to close</b> this session. Base rate not reported in this feed.`;
  setHTML(titleWrap, `
    <div>
      <h1 id="hero-title"><button type="button" class="hero-ticker" data-open="${sym}">${sym}<span class="sr-only">, open the dossier</span></button></h1>
      <p class="hero-name">${txt(top.name)}${where ? ` <span class="mono">· ${where}</span>` : ''}</p>
    </div>
    <div class="hero-prob">
      <p class="hero-prob__num">${probN == null ? DASH : `${atCap ? '≥' : ''}${probN}<sup>%</sup>`}</p>
      <p class="hero-prob__lede">${lede}</p>
    </div>`);

  // particle field + caption + guide
  const rows = arr(top.chart).filter((r) => Array.isArray(r));
  const closes = rows.map((r) => (isNum(r[4]) ? r[4] : null));
  const valid = rows.filter((r) => isNum(r[4]));
  if (cap) {
    cap.innerHTML = valid.length >= 2
      ? `<b>${sym}</b> · ${valid.length} daily closes, ${esc(fmtDay(valid[0][0], { weekday: false }))} – ${esc(fmtDay(valid[valid.length - 1][0], { weekday: false }))}<br>Red marks the last 5 sessions.`
      : '';
  }
  const canvas = $('#field');
  if (canvas && art && valid.length >= 4) {
    const replay = document.createElement('button');
    replay.type = 'button';
    replay.className = 'replay';
    replay.textContent = 'Replay';
    replay.hidden = true;
    replay.setAttribute('aria-label', 'Replay the falling-particles animation');
    art.appendChild(replay);
    const guide = document.createElement('div');
    guide.className = 'hero-guide';
    guide.setAttribute('aria-hidden', 'true');
    guide.hidden = true;
    art.appendChild(guide);
    try {
      S.field = mountField(canvas, closes, {
        redTail: 5,
        onPhase: (ph) => { replay.hidden = ph !== 'rest'; },
        onLayout: (g) => {
          if (!g || !isNum(g.hi)) return;
          const hiRow = rows[g.hiI];
          guide.style.top = `${Math.round(g.yOf(g.hi))}px`;
          guide.innerHTML = `<span>Window high ${esc(price(g.hi))}${hiRow ? ` · ${esc(fmtDay(hiRow[0], { weekday: false }))}` : ''}</span>`;
          guide.hidden = false;
        },
      });
    } catch (e) {
      console.error('[gravity] hero field failed', e);
      S.field = null;
    }
    replay.addEventListener('click', () => { if (S.field) S.field.replay(); });
  }

  // body
  const pre = top.premarket;
  const gap = pre && isNum(pre.gap_pct) ? pct(pre.gap_pct, 0, true) : DASH;
  const preNote = pre
    ? `${esc(price(pre.price))} at ${esc(fmtTimeET(pre.asof))} ET vs ${esc(price(isNum(pre.prev_close) ? pre.prev_close : top.prev_close))} close`
    : (t.run === 'evening' ? 'Evening watchlist — no pre-market print yet' : 'No pre-market trade reported');
  const sh = obj(top.shortability);
  const shNote = sh.status === 'UNKNOWN'
    ? 'IBKR borrow file unavailable this run'
    : `${esc(borrowText(sh))}${sh.asof ? ` · IBKR ${esc(fmtStamp(sh.asof))}` : ' · IBKR'}`;
  const sqNote = isNum(top.squeeze_danger) ? `${sqWord(top.squeeze_danger)} — a crowding score, not a forecast` : 'Not enough data to score';
  const scored = t.universe && isNum(t.universe.scored) ? t.universe.scored : null;
  const modelLine = top.model_used === 'm1'
    ? (obj(S.model).morning_set === 'pm' ? 'M1 reading — adds the last pre-market trade before 8:00 ET' : obj(S.model).morning_set && S.model.morning_set !== 'official' ? 'M1 reading — adds what traded after the close and before 9:00 ET' : 'M1 reading — uses the pre-market price as the expected open')
    : top.model_used === 'm0' ? 'M0 reading — close-only features (no pre-market print)' : 'Model version not reported';

  const oneNote = one
    ? ` The ONE: the highest consensus of three dump models among the ${esc(int(one.universe))} names that can take a ${esc(sizeLabel(one.min_usd || 100000))} short without moving the price${isNum(one.consensus_rank) && one.consensus_rank > 1 ? ` — #${esc(one.consensus_rank)} by consensus, because ${esc(arr(one.held_back).slice(0, 5).join(', '))}${arr(one.held_back).length > 5 ? '…' : ''} ${arr(one.held_back).length === 1 ? 'was' : 'were'} held back (borrow, IBKR lendable, squeeze danger or halt)` : ''}. Among the ${esc(int(one.liq_universe))} $30K-ready names the three models rank it ${esc(['prob_dump', 'one_dump', 'one_d3'].map((k) => (isNum(obj(one.part_ranks)[k]) ? `#${obj(one.part_ranks)[k]}` : '—')).join(', '))} (dump odds; ≥5% drop; ≥3% drop)${one.tier ? ` — ${esc(one.tier)} conviction (total rank shortfall ${esc(int(one.deficit))}; high ≤ 2, medium ≤ 7)` : ''}. Its dump odds from the any-liquidity model: ${esc(fmtProb(top))}.`
    : '';
  const liqRanked = obj(t.model).board_ranker === 'liq';
  const ur = isNum(top.urank) ? top.urank : 1;
  const rankNote = liqRanked
    ? ` ${ur > 1 ? `#${esc(ur)} of the ${esc(int(t.model.board_universe))} names that pass the ${esc(sizeLabel(BOARD_MIN()))} volume, impact and price test, by where its open→close is expected to land among them — the ${esc(ur - 1)} ranked above it ${ur > 2 ? 'are' : 'is'} held back (borrow, IBKR lendable, squeeze danger or halt)` : `Ranked first of the ${esc(int(t.model.board_universe))} names that pass the ${esc(sizeLabel(BOARD_MIN()))} volume, impact and price test, by where its open→close is expected to land among them`}${isNum(top.score) ? `; its dump odds are higher than ${esc(top.score)}% of all ${esc(int(scored))} names scored` : ''}.`
    : null;
  const aboutNote = `${esc(modelLine)}. Features as of the close on ${esc(fmtDay(t.features_asof, { year: true }))}.${one ? oneNote : rankNote != null ? rankNote : isNum(top.score) ? (top.score >= 100 ? (t.top_tie_count > 1 ? ` Tied with ${esc(int(t.top_tie_count - 1))} other name${t.top_tie_count > 2 ? 's' : ''} for the highest odds of the ${esc(int(scored))} scored — ties are ordered by the model's raw score.` : ` The highest odds of the ${esc(int(scored))} names scored today.`) : ` Higher odds than ${esc(top.score)}% of the ${esc(int(scored))} names scored today.`) : ''}${backtestLine(top.model_used)}${!one && isNum(top.rank) && top.rank > 1 ? ` The ${top.rank - 1} higher-ranked board name${top.rank > 2 ? 's are' : ' is'} skipped because ${top.rank > 2 ? 'they are' : 'it is'} under the Rule 201 short-sale restriction today or trade under $300K a day — the rule the backtest measured.` : ''}`;
  const weighed = attributionBars(top.attribution);

  setHTML(body, `
    <dl class="hstats reveal">
      ${stat('Squeeze odds', esc(pct(top.prob_squeeze, 0)), esc(isNum(obj(obj(S.model).base_rate).squeeze) ? `P(+20% above the open) · ${fixed(top.prob_squeeze / S.model.base_rate.squeeze, 1)}× normal — dump odds and squeeze odds rise together` : 'P(+20% above the open), same session'))}
      ${stat('Pre-market gap', esc(gap), preNote)}
      ${stat('Borrow', esc(sh.status === 'NONE' ? 'None' : sh.status === 'ETB' || sh.status === 'HTB' ? sh.status : DASH), shNote)}
      ${stat('Squeeze danger', squeezeMeter(top.squeeze_danger, { large: true }), esc(sqNote))}
    </dl>
    ${heroSub(top)}
    <div class="hero-cols">
      <div class="reveal">
        <p class="eyebrow" style="margin-bottom:16px">What stands out — rule-based context, not the model's own reasoning</p>
        ${reasonsList(topReasons(top.reasons))}
        <div class="hero-actions">
          <button class="btn" type="button" data-open="${sym}">Open the full dossier</button>
          <a class="btn btn--quiet" href="#board">See all ${arr(t.board).length} on the board</a>
        </div>
      </div>
      <aside class="reveal" aria-label="${sym} at a glance">
        <div class="side-block"><p class="eyebrow">Flags</p>${flagChips(top.flags)}</div>
        ${weighed ? `<div class="side-block"><p class="eyebrow">What the model weighed</p>${weighed}<p class="note" style="margin-top:8px">Share of today's reading that disappears when each family is swapped for a typical name's values. Describes the model, not the company.</p></div>` : ''}
        <div class="side-block"><p class="eyebrow">Research ${sym} elsewhere</p>${linksRow(top)}</div>
        <div class="side-block">
          <p class="eyebrow">About this reading</p>
          <p class="note">${aboutNote}</p>
        </div>
      </aside>
    </div>`);
}

/** Base rate for a target from model.json (dump/squeeze/swing/pump), or null. */
function baseOf(k) {
  // swing: one source everywhere — the out-of-sample base of the swing report
  const sw = swingReport();
  if (k === 'swing' && isNum(sw.base_rate)) return sw.base_rate;
  const b = obj(obj(S.model).base_rate)[k];
  return isNum(b) ? b : null;
}

/** "62% of its big-move odds point down" — the downside share of the two big-move odds. */
function skewChip(skew, { lead = '' } = {}) {
  if (!isNum(skew)) return '';
  const down = skew >= 0.5;
  const title = 'skew = dump odds ÷ (dump odds + odds of a +5% open→close rise)';
  return `<span class="chip${down ? ' chip--red' : ''}" title="${esc(title)}">${esc(`${lead}${pct(skew)} of its big-move odds point down`)}</span>`;
}

function heroSub(p) {
  const bits = [];
  const sw = p.prob_swing;
  const bs = baseOf('swing');
  if (isNum(sw)) {
    bits.push(`<p class="hero-sub__line"><span class="eyebrow">5-session swing</span><b>${esc(pct(sw))}</b> odds it closes 15%+ below the next open five sessions from now${isNum(bs) ? ` · ${esc(liftTxt(sw / bs))} the ${esc(pct(bs, 1))} base rate` : ''}</p>`);
  }
  if (isNum(p.prob_pump)) {
    bits.push(`<p class="hero-sub__line"><span class="eyebrow">Pump odds</span><b>${esc(pct(p.prob_pump))}</b> odds of a 5%+ rise open→close instead${isNum(baseOf('pump')) ? ` · base ${esc(pct(baseOf('pump'), 1))}` : ''}</p>`);
  }
  const chip = skewChip(p.skew);
  const size = sizeLine(p);
  // R39 / R40 forward records (from 9 Nov 2026): the top-3 basket and the $30K-floor shadow pick, recorded beside the ONE
  const bk = arr(obj(S.today).one_basket).filter((b) => b && b.symbol);
  const sh = obj(obj(S.today).one_shadow30);
  const rec = [];
  // R48-P / P3: R45's backtest record of the split vs the ONE as traded (display only; R39's live record decides at 60 sessions), on a
  // line of its own after the lines that explain a stand-aside (the Top 3 line stays as it was)
  const spr = obj(obj(S.today).one_split_record), spS = obj(spr.split), spO = obj(spr.one);
  const two = (a, f) => (arr(a).length === 2 && arr(a).every(isNum) ? `${esc(f(a[0]))} · ${esc(f(a[1]))}` : null);
  const spTxt = (() => {
    const w = two(spS.worst_week, (x) => pct(x, 0, true)), w0 = two(spO.worst_week, (x) => pct(x, 0, true));
    const c = two(spS.cvar10w, (x) => pct(x, 0, true)), c0 = two(spO.cvar10w, (x) => pct(x, 0, true));
    const n = two(spS.n_le_10, int), n0 = two(spO.n_le_10, int);
    const m = two(spS.mean_week, (x) => pct(x, 2, true)), m0 = two(spO.mean_week, (x) => pct(x, 2, true));
    const bl = two(spS.blown, int), bl0 = two(spO.blown, int);
    if (!w || !w0 || !c || !c0 || !n || !n0 || !m || !m0 || !bl || !bl0 || arr(spr.labels).length !== 2) return '';
    return `a short's P&L on the same $100K split three ways vs all on the ONE (${esc(spr.labels[0])} · ${esc(spr.labels[1])}): worst week ${w} vs ${w0}; the worst tenth of weeks averaged ${c} vs ${c0}; sessions losing 10%+ ${n} vs ${n0}; average week ${m} vs ${m0}; weeks one session turned from a gain into a loss ${bl} vs ${bl0}, R45's registered test, failed in the newer window (fewer large losing weeks, more small ones) · not a pick change: the live record decides at ${esc(int(spr.decide_at || 60))} sessions`;
  })();
  if (bk.length > 1) rec.push(`<p class="hero-sub__line"><span class="eyebrow">Top 3</span>${bk.map((b) => `<b>${esc(b.symbol)}</b>`).join(' ')}<span>equal-weight basket, recorded daily under test as the lower-swing option · not a pick change</span></p>`);
  if (sh.symbol && sh.symbol !== p.symbol) rec.push(`<p class="hero-sub__line"><span class="eyebrow">$30K floor</span><b>${esc(sh.symbol)}</b><span>the first name shortable at ${esc(sizeLabel(BOARD_MIN()))}+ in the same order, recorded daily under test</span></p>`);
  // R35: on a stand-aside day the down-night caution sits here (the hero keeps only the headline; phones overlapped)
  const nqTxt = obj(obj(obj(S.today).futures).caution).text;
  if (p.one && p.one.stand_aside && nqTxt) rec.push(`<p class="hero-sub__line"><span class="eyebrow">Down night</span><span>${esc(nqTxt)}</span></p>`);
  // S9: the Russell lists it joins and, for the ONE, the name recorded beside it (on a stand-aside day the caution itself sits here)
  const ru = obj(p.russell);
  if (arr(ru.lists).length) {
    const nx = obj(ru.next_non_addition);
    const stand = !!(p.one && p.one.stand_aside);
    const closeOnly = p.model_used === 'm0' && obj(S.today).run === 'morning';
    const inHero = !stand && !nqTxt && !closeOnly;             // the same test as the hero's ruNote
    const leadTxt = inHero ? '' : stand ? (ru.note || ru.text) : (ru.text || ru.note);
    const lead = leadTxt ? `${esc(leadTxt)} · ` : '';
    rec.push(`<p class="hero-sub__line"><span class="eyebrow">Russell addition</span><span>${lead}on the ${esc(arr(ru.lists).join(' and '))} add list${arr(ru.lists).length > 1 ? 's' : ''}, effective after this session's close${ru.lists_dated ? ` (lists dated ${esc(fmtDay(ru.lists_dated, { weekday: false }))})` : ''}${nx.symbol ? ` · the next name in the ONE's order that is not being added, <b>${esc(nx.symbol)}</b>, is recorded beside it, not a pick change` : ''}</span></p>`);
  }
  // R44: on a weak-tape day, the record behind the stand-aside (the hero keeps only the headline)
  const tp = obj(obj(p.one).tape);
  if (tp.weak) {
    const tc = obj(obj(tp.record).confirm), td = obj(obj(tp.record).dev);
    const a = obj(tc.A), k = obj(tc.K), da = obj(td.A), dk = obj(td.K);
    if (isNum(a.n_up10) && isNum(k.n_up10)) {
      rec.push(`<p class="hero-sub__line"><span class="eyebrow">Weak tape</span><span>after IWM fell 1%+ the day before, the #1 rose 10%+ open to close on ${esc(int(a.n_up10))} of ${esc(int(a.n))} sessions in the last year (vs ${esc(int(k.n_up10))} of ${esc(int(k.n))} other days)${isNum(da.n_up10) && isNum(dk.n_up10) ? ` and ${esc(int(da.n_up10))} of ${esc(int(da.n))} the year before (vs ${esc(int(dk.n_up10))} of ${esc(int(dk.n))})` : ''}; its 5%+ fall rate was no better${isNum(a.n_dump) && isNum(k.n_dump) ? ` (${esc(int(a.n_dump))} of ${esc(int(a.n))} vs ${esc(int(k.n_dump))} of ${esc(int(k.n))})` : ''} · the name stays on the page for the record · forward test, decided after ${esc(int(obj(obj(tp.record).forward).decide_at || 25))} weak-tape sessions</span></p>`);
    }
  }
  // R41: the pick reported results since the last close (labelled; the switch that would skip such names is off)
  const er = obj(obj(p.one).earnings);
  if (er.accepted) {
    const r1 = obj(obj(er.record).top1), r10 = obj(obj(er.record).top10);
    const erL = arr(obj(er.record).labels), uf = arr(r10.up10_flagged), uo = arr(r10.up10_other);
    const upTxt = uf.length === 2 && uo.length === 2 && uf.concat(uo).every(isNum)
      ? ` (${esc(pct(uf[0], 0))} vs ${esc(pct(uo[0], 0))} ${erL.length === 2 ? esc(erL[0]) : 'the year before'}, ${esc(pct(uf[1], 0))} vs ${esc(pct(uo[1], 0))} ${erL.length === 2 ? esc(erL[1]) : 'in the last year'})`
      : '';
    rec.push(`<p class="hero-sub__line"><span class="eyebrow">Reported since the close</span><span>results 8-K accepted ${esc(fmtTimeET(er.accepted))} ET${er.carried ? (er.carried === 'later' ? ' (found after this page was built)' : er.carried === 'session' ? ' (found by an earlier read this session)' : ' (found by an earlier run of this session)') : ''}${obj(p.one).earnings_aside ? ' · today is a stand-aside under the results rule (risk control)' : ''}${isNum(r1.n) ? ` · on the record${obj(er.record).pooled ? ` (${esc(obj(er.record).pooled)})` : ''}, #1s that had just reported fell 5%+ on ${esc(int(r1.n_dump))} of ${esc(int(r1.n))} sessions (average ${esc(pct(r1.mean_oc, 1, true))}), but further down the ranking such names rose 10%+ more often than others${upTxt} — the move can go either way` : ''}</span></p>`);
  }
  // R48-P: this build's own results check was incomplete (a cut filings feed, the close-only page) and found no report: say so
  if (!er.accepted && p.one && p.one.earnings_checked === false) {
    rec.push('<p class="hero-sub__line"><span class="eyebrow">Results check</span><span>incomplete this run: the EDGAR filings feed was not read in full or the check failed, so a results report filed since the last close may be missing (the results stand-aside cannot see what is missing)</span></p>');
  }
  // R42: the classic pick — the rule of 1–12 Oct, any size — recorded beside the ONE
  const cl = obj(obj(S.today).classic);
  if (cl.symbol) {
    const cc = obj(cl.classic), cr = obj(cc.record), cres = obj(obj(cc.research).confirm);
    const same = cl.symbol === p.symbol;
    const sameTxt = same ? (cc.same_as_one && p.one ? ' · the same name as the ONE today' : " · the same name as today's #1") : '';
    // on a weak-tape day: the classic is not under the stand-aside rule (its R44 split was mixed) — say so with its record
    const ct = obj(obj(cc.research).tape), ctA = obj(obj(ct.confirm).A), ctD = obj(obj(ct.dev).A);
    const weak = !!(p.one && obj(p.one.tape).weak);
    const tapeTxt = weak && isNum(ctA.n_up10) && isNum(ctD.n_up10)
      ? ` · weak tape today: the stand-aside rule covers the ONE only — after such days the classic rose 10%+ on ${esc(int(ctA.n_up10))} of ${esc(int(ctA.n))} sessions last year (${esc(pct(ctA.up10, 0))}, vs ${esc(pct(obj(obj(ct.confirm).K).up10, 0))} on other days) but ${esc(int(ctD.n_up10))} of ${esc(int(ctD.n))} the year before (no different) — mixed`
      : '';
    // S9: the classic on a Russell add list on the session the lists take effect (a caution, never a change to it)
    const ruTxt = arr(obj(cc.russell).lists).length ? " · on a Russell add list that takes effect after this session's close: index funds buy it in the closing auction" : '';
    // R48-P: the classic reported results since the close — labelled (the results stand-aside covers the ONE only)
    const earnTxt = arr(cl.flags).includes('REPORTED SINCE THE CLOSE') && !same
      ? ' · it reported results since the close: the results stand-aside covers the ONE only (in the top 10, report days swung wider both ways)'
      : same && p.one && p.one.earnings_aside ? ' · the results stand-aside covers the ONE only: the classic record keeps the name' : '';
    rec.push(`<p class="hero-sub__line"><span class="eyebrow">Classic pick</span>${same ? `<b>${esc(cl.symbol)}</b>` : `<button type="button" class="tk" data-open="${esc(cl.symbol)}">${esc(cl.symbol)}</button>`}<span>the early-October rule (1–12 Oct): highest dump odds among all publishable names, any size${isNum(cc.capacity) ? ` — absorbs about ${esc(money(cc.capacity))}` : ''}${sameTxt}${isNum(cr.hit) ? ` · walk-forward: fell 5%+ on ${esc(pct(cr.hit, 0))} of ${esc(int(cr.days))} sessions, averaged ${esc(pct(cr.mean_oc, 1, true))}${isNum(cr.squeeze) ? `, spiked 20%+ above the open on ${esc(pct(cr.squeeze, 0))}` : ''}${isNum(cres.up10) ? `, rose 10%+ on about ${esc(pct(cres.up10, 0))}` : ''}` : ''}${tapeTxt}${earnTxt}${ruTxt}</span></p>`);
  }
  if (bk.length > 1 && spTxt) rec.push(`<p class="hero-sub__line"><span class="eyebrow">Top 3, backtest</span><span>${spTxt}</span></p>`);
  if (!chip && !bits.length && !size && !rec.length) return '';
  return `<div class="hero-sub reveal">${chip ? `<div class="hero-sub__chip">${chip}</div>` : ''}${bits.join('')}<div id="hero-size">${size}</div>${rec.join('')}</div>`;
}

/** Normalised attribution {family: 0–1} → hbars with plain labels, biggest first. */
function attributionBars(attr, { max = 6 } = {}) {
  const a = obj(attr);
  const items = Object.entries(a)
    .filter(([, v]) => isNum(v) && v > 0)
    .sort((x, y) => y[1] - x[1])
    .slice(0, max)
    .map(([k, v], i) => ({ label: ATTR_LABEL[k] || humanize(k), v, hot: i === 0, fmt: (x) => pct(x), title: ATTR_HELP[k] || '' }));
  if (!items.length) return '';
  return hbars(items, 1, { cls: 'hbars--mini' });
}

/* ── board ─────────────────────────────────────────────────────────────── */
const FILTERS = [
  {
    id: 'shortable', label: 'Shortable only', title: 'IBKR lists shares to borrow (ETB or HTB)',
    test: (p) => { const s = obj(p.shortability); return (s.status === 'ETB' || s.status === 'HTB') && !(isNum(s.available) && s.available <= 0); },
  },
  { id: 'nosq', label: 'No squeeze danger', title: 'Squeeze danger known and below 45 of 100', test: (p) => isNum(p.squeeze_danger) && p.squeeze_danger < 45 },
  { id: 'asia', label: 'Asia-linked', title: 'Issuer country or business address in Asia', test: isAsia },
  { id: 'offer24', label: 'Offering in 24h', title: 'Offering, ATM, toxic financing or unregistered sale filed in the 24 hours before publish', test: freshSupply },
  { id: 'sub1', label: 'Under $1', title: 'Last close below one dollar', test: (p) => isNum(p.price) && p.price < 1 },
  { id: 'fits', label: 'Fits my size', title: 'Capacity (volume, impact and IBKR borrow) at least the selected size', test: (p) => fitsSize(p) },
];

const SORTS = {
  rank: { label: 'Rank', get: (p) => p.rank, dir: 1 },
  prob: { label: 'Dump odds', get: (p) => p.prob_dump, dir: -1 },
  edge: { label: 'Expected vs peers', get: (p) => (isNum(p.liq_edge) ? -p.liq_edge : null), dir: 1 },
  lift: { label: 'Lift', get: (p) => p.lift, dir: -1 },
  gap: { label: 'Pre-market gap', get: (p) => (p.premarket ? p.premarket.gap_pct : null), dir: -1 },
  fee: { label: 'Borrow fee', get: (p) => obj(p.shortability).fee_rate, dir: 1 },
  sq: { label: 'Squeeze danger', get: (p) => p.squeeze_danger, dir: 1 },
  size: { label: 'Cost at my size', get: (p) => costAt(p), dir: 1 },
  symbol: { label: 'Ticker', get: (p) => p.symbol, dir: 1 },
};

function probScale(board) {
  const mx = Math.max(0, ...board.map((p) => p.prob_dump).filter(isNum));
  return Math.max(0.2, Math.ceil((mx * 1.1) / 0.1) * 0.1);
}

function sortedFiltered(board) {
  const tests = FILTERS.filter((f) => S.filters.has(f.id));
  const rows = board.filter((p) => tests.every((f) => f.test(p)));
  const { key, dir } = S.sort;
  const get = (SORTS[key] || SORTS.rank).get;
  return rows.slice().sort((a, b) => {
    const va = get(a);
    const vb = get(b);
    const ma = va == null || (typeof va === 'number' && !Number.isFinite(va));
    const mb = vb == null || (typeof vb === 'number' && !Number.isFinite(vb));
    if (ma && mb) return (a.rank || 0) - (b.rank || 0);
    if (ma) return 1;
    if (mb) return -1;
    const c = typeof va === 'string' ? va.localeCompare(vb) : va - vb;
    return c * dir || (a.rank || 0) - (b.rank || 0);
  });
}

const BOARD_BANDS = [[1, 1], [2, 10], [11, 25], [26, 50], [51, 100]];
/** Separator row for a band of board ranks: the backtest record of the universe
 * ranks its rows hold today (row-weighted blend of the walk-forward bands). */
function bandRow(band, members, rb, cost, liqSize) {
  const lab = band[0] === band[1] ? `Rank ${band[0]}` : `Ranks ${band[0]}–${band[1]}`;
  // disjoint bands only (the $30K report also carries 1–10 and 1–100 summaries)
  const bands = arr(rb.bands).filter((b, i, all) => !all.some((o, j) => j !== i && o.lo >= b.lo && o.hi <= b.hi && (o.lo !== b.lo || o.hi !== b.hi)));
  const ur = members.map((p) => p.urank).filter(isNum);
  if (!bands.length || !ur.length) return `<tr class="band-row"><td colspan="10"><span>${esc(lab)}</span></td></tr>`;
  const acc = { n: 0, hit: 0, mean: 0, sq: 0, pump: 0, nn: 0, net: 0, cost: 0 };
  ur.forEach((u) => {
    const b = bands.find((x) => u >= x.lo && u <= x.hi) || bands[bands.length - 1];
    if (!b || !isNum(b.hit)) return;
    acc.n += 1; acc.hit += b.hit; acc.mean += b.mean_oc; acc.sq += b.squeeze; acc.pump += isNum(b.pump) ? b.pump : 0;
    if (isNum(b.net) && isNum(b.cost)) { acc.nn += 1; acc.net += b.net; acc.cost += b.cost; }
  });
  if (!acc.n) return `<tr class="band-row"><td colspan="10"><span>${esc(lab)}</span></td></tr>`;
  const umin = Math.min(...ur), umax = Math.max(...ur);
  const word = liqSize ? `${sizeLabel(liqSize)}-ready rank` : 'universe rank';
  const span = umin === umax ? `${word} ${umin}` : `${word}s ${umin}–${umax}`;
  const mean = acc.mean / acc.n;
  const base = liqSize && isNum(rb.base_dump) ? rb.base_dump : isNum(S.base) ? S.base : rb.base_dump;
  let txt;
  if (liqSize && acc.nn) {
    const net = acc.net / acc.nn, c = acc.cost / acc.nn;
    txt = `${lab} (${span} today) · in the backtest names at those ranks fell 5%+ open→close ${pct(acc.hit / acc.n, 0)} of the time (average ${sizeLabel(liqSize)}-ready name ${pct(base, 1)}), averaging ${pct(mean, 1, true)} before costs; after each name's own estimated ${sizeLabel(liqSize)} round-trip cost (average ${pct(c, 1)}), a short ${shortPL(net)} per trade · ${pct(acc.pump / acc.n, 0)} rose 5%+ instead, ${pct(acc.sq / acc.n, 0)} spiked 20%+${net < 0 ? ' — the estimated cost is bigger than the average move: a watchlist, not a short signal on its own' : ''}`;
  } else {
    const weak = isNum(cost) ? -mean < cost : mean > -0.01;
    txt = `${lab} (${span} today) · in the backtest names at those ranks fell 5%+ open→close ${pct(acc.hit / acc.n, 0)} of the time (average name ${pct(base, 1)}), averaging ${pct(mean, 1, true)} before costs; ${pct(acc.pump / acc.n, 0)} rose 5%+ instead and ${pct(acc.sq / acc.n, 0)} spiked 20%+${weak ? ` — the average move is ${isNum(cost) ? `smaller than a typical ${pct(cost, 1)} round-trip cost at $10K` : 'small'}: a watchlist, not a short signal on its own` : ''}`;
  }
  return `<tr class="band-row"><td colspan="10"><span>${esc(txt)}</span></td></tr>`;
}

function boardRow(p, max) {
  const sym = esc(p.symbol);
  const pre = p.premarket;
  const gap = pre && isNum(pre.gap_pct) ? pct(pre.gap_pct, 0, true) : DASH;
  const nm = [p.name, p.country].filter(Boolean).join(' · ');
  const meta = `<div class="mcard-meta">${probBar(p.prob_dump, S.base, max)}<span>Lift ${esc(liftTxt(p.lift))}</span><span>Gap ${esc(gap)}</span>${borrowInline(p.shortability)}<span>Squeeze ${esc(isNum(p.squeeze_danger) ? p.squeeze_danger : DASH)}</span>${isNum(obj(p.size).capacity) ? `<span>${esc(sizeLabel(S.size))} cost ${esc(pct(costAt(p), 1))} · max ${esc(money(p.size.capacity))}</span>` : ''}</div>`;
  return `<tr data-sym="${sym}">
    <td class="c-rank">${isNum(p.rank) ? pad2(p.rank) : DASH}</td>
    <td class="c-name"><button type="button" class="tk" data-open="${sym}">${sym}</button><span class="nm">${txt(nm)}</span>${arr(p.flags).length ? flagChips(p.flags, 4) : ''}</td>
    <td class="c-prob"${isNum(p.liq_edge) ? ` title="${esc(`Expected to land around the ${ordinal(Math.round((0.5 - p.liq_edge) * 100))} percentile of ${sizeLabel(BOARD_MIN())}-ready stocks by open→close (lower = weaker day; the board's ranking)`)}"` : ''}><span class="pv">${esc(fmtProb(p))}</span>${probBar(p.prob_dump, S.base, max)}</td>
    <td class="c-lift">${esc(liftTxt(p.lift))}</td>
    <td class="c-fam">${familyBars(p.families)}</td>
    <td class="c-gap">${esc(gap)}</td>
    <td class="c-borrow">${borrowChip(p.shortability)}<span class="borrow__txt">${esc(borrowText(p.shortability))}</span></td>
    <td class="c-size">${sizeCell(p)}</td>
    <td class="c-sq">${squeezeMeter(p.squeeze_danger)}</td>
    <td class="c-spark">${sparkline(p.chart)}</td>
    <td class="c-meta-m">${meta}</td>
  </tr>`;
}

function renderBoard() {
  const root = $('#board-root');
  if (!root) return;
  const board = arr(S.today && S.today.board);
  const dek = $('#board-dek');
  if (dek && isNum(S.base)) {
    const tm = obj(S.today && S.today.model);
    dek.textContent = tm.board_ranker === 'liq'
      ? `The top ${board.length || 100} of the ${isNum(tm.board_universe) ? int(tm.board_universe) : 'eligible'} stocks that can each take a ${sizeLabel(BOARD_MIN())} short without moving the price (at most 5% of expected volume, at most 0.5% estimated impact, $1+); board names must also be lendable at IBKR for ${sizeLabel(BOARD_MIN())}+ when IBKR's list is available. Ranked by where each stock's open→close is expected to land among those peers; the bars show dump odds, with a tick at the ${pct(S.base, 1)} base rate for the average eligible name. Each band of ranks shows that band's walk-forward record after estimated ${sizeLabel(BOARD_MIN())} costs — precision falls with rank, so read the lower ranks as a watchlist.`
      : isNum(tm.board_min_usd)
      ? `The top ${board.length || 100} of the stocks that can each take a ${sizeLabel(tm.board_min_usd)} short without moving the price — ranked by dump odds this run because the ${sizeLabel(tm.board_min_usd)} ranker was unavailable (no backtest of this combination; band rows show labels only). The tick on each bar is the ${pct(S.base, 1)} base rate for the average eligible name.`
      : `The top ${board.length || 100}, ranked by the model's probability of an open→close drop of 5% or more this session. The tick on each bar is the ${pct(S.base, 1)} base rate for the average eligible name; each band of ranks shows what that band did in the walk-forward backtest — precision falls with rank, so read rank 70 as a watchlist, not a #1.`;
  }
  if (!S.today) { root.innerHTML = empty('The board could not be loaded.'); return; }
  const chips = FILTERS.map((f) => {
    const n = board.filter(f.test).length;
    return `<button type="button" class="fchip" data-filter="${f.id}" aria-pressed="${S.filters.has(f.id)}" title="${esc(f.title)}">${esc(f.label)}<span class="ct">${n}</span></button>`;
  }).join('');
  const opts = Object.entries(SORTS).map(([k, s]) => `<option value="${k}"${S.sort.key === k ? ' selected' : ''}>${esc(s.label)}</option>`).join('');
  root.innerHTML = `
    <div class="board-tools">
      <div class="filters" role="group" aria-label="Filter the board">${chips}</div>
      <label class="board-sort">Sort <select id="board-sort">${opts}</select></label>
      <label class="board-sort">My size <select id="board-size">${SIZE_OPTS.map((v) => `<option value="${v}"${v === S.size ? ' selected' : ''}>${sizeLabel(v)}</option>`).join('')}</select></label>
      <p class="board-count" id="board-count" aria-live="polite"></p>
    </div>
    <div class="board-scroll"><table class="board" id="board-table"><caption class="sr-only">${obj(obj(S.today).model).board_ranker === 'liq' ? "Today's board: names that can each take a $30K short, ranked by where their open→close is expected to land among such names." : "Today's board, ranked by modeled dump odds."} Select a ticker for its dossier.</caption><thead></thead><tbody></tbody></table></div>`;
  drawBoard();
  const bs = $('#board-size');
  if (bs) bs.addEventListener('change', () => {
    S.size = Number(bs.value) || 30000;
    saveSize(S.size);
    safe('board', renderBoard);
    const hs = $('#hero-size');
    if (hs && S.today && S.today.top) hs.innerHTML = sizeLine(S.today.top);
    drawLookup();
    const nb = $('#board-size');
    if (nb) nb.focus();
  });
}

function drawBoard() {
  const board = arr(S.today && S.today.board);
  const table = $('#board-table');
  if (!table) return;
  const max = probScale(board);
  const cols = [
    { cls: 'h-rank', key: 'rank', label: '#' },
    { key: 'symbol', label: 'Ticker' },
    { key: 'prob', label: 'Dump odds', scale: isNum(S.base) ? `tick = ${pct(S.base, 1)} base · 0–${pct(max)}` : `0–${pct(max)} scale` },
    { cls: 'h-lift', key: 'lift', label: 'Lift' },
    { cls: 'h-fam', label: 'Signals', scale: 'dil exh dec flow st news' },
    { key: 'gap', label: 'Pre-mkt' },
    { key: 'fee', label: 'Borrow' },
    { cls: 'h-size', key: 'size', label: `At ${sizeLabel(S.size)}`, scale: 'est. round-trip cost · max size' },
    { key: 'sq', label: 'Squeeze' },
    { cls: 'h-spark', label: '120 sessions' },
  ];
  const th = cols.map((c) => {
    const active = c.key && S.sort.key === c.key;
    const sortAttr = active ? ` aria-sort="${S.sort.dir > 0 ? 'ascending' : 'descending'}"` : '';
    const inner = c.key
      ? `<button type="button" data-sort="${c.key}">${esc(c.label)}<span class="dir" aria-hidden="true">${active ? (S.sort.dir > 0 ? '↑' : '↓') : ''}</span></button>`
      : esc(c.label);
    return `<th scope="col"${c.cls ? ` class="${c.cls}"` : ''}${sortAttr}>${inner}${c.scale ? `<span class="scale">${esc(c.scale)}</span>` : ''}</th>`;
  }).join('');
  setHTML($('thead', table), `<tr>${th}</tr>`);
  const rows = sortedFiltered(board);
  let body;
  if (!board.length) body = '<tr class="board-empty"><td colspan="10">No names made the board this session — see the squeeze zone for what was held back.</td></tr>';
  else if (!rows.length) body = '<tr class="board-empty"><td colspan="10">No names match every active filter. Clear a filter to see more.</td></tr>';
  else if (S.sort.key === 'rank' && S.sort.dir > 0 && !S.filters.size) {
    // default order: a header row per board-rank band with the out-of-sample record of
    // the UNIVERSE ranks those rows hold today (the backtest ranks every scored name)
    const nM1 = board.filter((p) => p.model_used === 'm1').length;
    const mu = nM1 * 2 > board.length ? 'm1' : 'm0';          // the model that ranked most of the board
    const tmod = obj(obj(S.today).model);
    const liqOn = tmod.board_ranker === 'liq';
    const liqRep = obj(obj(obj(S.model).liquid)[mu]);
    // a $30K-limited board ranked by dump odds (fallback) has no matching backtest: band labels only
    const noBt = isNum(tmod.board_min_usd) && !(liqOn && arr(liqRep.bands).length);
    const rb = noBt ? {} : liqOn ? liqRep : obj(obj(obj(S.model).rank_bands)[mu]).board;
    const liqSize = liqOn && arr(liqRep.bands).length ? BOARD_MIN() : null;
    const cost = obj(obj(obj(obj(S.model).sim)[mu]).realistic)['10000'];
    const html = [];
    rows.forEach((p) => {
      const band = BOARD_BANDS.find((x) => x[0] === p.rank);
      if (band) html.push(bandRow(band, rows.filter((q) => q.rank >= band[0] && q.rank <= band[1]), obj(rb), isNum(obj(cost).mean_cost) ? cost.mean_cost : null, liqSize));
      html.push(boardRow(p, max));
    });
    body = html.join('');
  } else body = rows.map((p) => boardRow(p, max)).join('');
  setHTML($('tbody', table), body);
  const cnt = $('#board-count');
  if (cnt) cnt.textContent = board.length ? `Showing ${rows.length} of ${board.length}` : '';
  const sel = $('#board-sort');
  if (sel) sel.value = S.sort.key;
}

function setSort(key, fromSelect = false) {
  if (!SORTS[key]) return;
  if (!fromSelect && S.sort.key === key) S.sort.dir *= -1;
  else S.sort = { key, dir: SORTS[key].dir };
  drawBoard();
  if (!fromSelect) {
    const b = $(`#board-table th [data-sort="${key}"]`);
    if (b) b.focus();
  }
}

/* ── catalyst wire ─────────────────────────────────────────────────────── */
function wireItem(w) {
  const sym = w.symbol ? esc(w.symbol) : DASH;
  const symHTML = w.symbol && S.recs.has(w.symbol)
    ? `<button type="button" data-open="${sym}">${sym}</button>`
    : sym;
  const when = parseTs(w.time) ? fmtStamp(w.time).replace(/ ET$/, '') : fmtDay(w.time, { weekday: false });
  return `<li>
    <span class="t"${parseTs(w.time) ? ` title="${esc(fmtStamp(w.time, { year: true }))}"` : ''}>${esc(when)}</span>
    <span class="sym">${symHTML}</span>
    <span class="k">${txt(w.kind)}</span>
    <span class="h">${extLink(w.url, w.headline || DASH)}<span class="src">${txt(w.source)}</span></span>
    ${severity(w.severity)}
  </li>`;
}

/** Newest first by real instant: feeds can mix UTC and ET offsets, so string order is not time order. */
function sortedWire(t) {
  const when = (w) => { const d = parseTs(w.time) || parseDay(w.time); return d ? d.getTime() : -Infinity; };
  return arr(t && t.catalyst_wire).filter(Boolean).map((w, i) => ({ w, i, k: when(w) }))
    .sort((a, b) => b.k - a.k || a.i - b.i).map((x) => x.w);
}

function renderWire() {
  const root = $('#wire-root');
  if (!root) return;
  const t = S.today;
  const wire = sortedWire(t);
  let html = wire.length
    ? `<ul class="wire" id="wire-list">${wire.slice(0, WIRE_SHOW).map(wireItem).join('')}</ul>${wire.length > WIRE_SHOW ? `<div class="more"><button class="btn btn--quiet" type="button" data-wire-all aria-controls="wire-list">Show all ${wire.length}</button></div>` : ''}`
    : empty(t ? 'Quiet overnight: no fresh supply filings, bearish headlines or 20%+ pre-market moves among eligible names.' : 'The wire could not be loaded.');
  const earn = arr(t && t.earnings).filter((e) => e && e.symbol);
  if (earn.length) {
    const when = (s) => (/pre/.test(s || '') ? 'Before the open' : /after/.test(s || '') ? 'After the close' : 'Time not supplied');
    html += `<div class="earn-block"><p class="eyebrow" style="margin-bottom:16px">Reporting earnings this session</p><ul class="lst earn">${earn.map((e) => {
      const sym = esc(e.symbol);
      const s = S.recs.has(e.symbol) ? `<button type="button" class="tk" data-open="${sym}">${sym}</button>` : `<span class="tk">${sym}</span>`;
      const bits = [when(e.time), isNum(e.eps_forecast) ? `EPS est. ${e.eps_forecast < 0 ? '−' : ''}$${Math.abs(e.eps_forecast).toFixed(2)}` : 'No EPS estimate', isNum(e.n_ests) ? `${e.n_ests} est.` : null, isNum(e.market_cap) ? `cap ${money(e.market_cap)}` : null, e.in_universe ? 'in the scored universe' : 'outside the universe'].filter(Boolean);
      return `<li>${s} <span class="muted">· ${esc(bits.join(' · '))}</span></li>`;
    }).join('')}</ul></div>`;
  }
  root.innerHTML = html;
}

/*__NEW_SECTIONS__*/

/* ── twins ─────────────────────────────────────────────────────────────── */
function renderTwins() {
  const root = $('#twins-root');
  if (!root) return;
  const tw = arr(S.today && S.today.twins).filter((x) => x && x.symbol);
  if (!tw.length) { root.innerHTML = empty(S.today ? 'No lookalikes cleared the similarity bar this run.' : 'Twins could not be loaded.'); return; }
  root.innerHTML = `<div class="grid-cards reveal">${tw.map((t) => {
    const sym = esc(t.symbol);
    const can = S.recs.has(t.symbol);
    const flags = arr(t.flags).length ? t.flags : arr(t.pick && t.pick.flags);
    const simN = isNum(t.similarity) ? Math.round(t.similarity * 100) : null;
    const sub = [t.name, t.country].filter(Boolean).join(' · ');
    return `<article class="card${can ? ' card--link' : ''}">
      <div class="card__top">
        <div>${can ? `<button type="button" class="card__sym stretch" data-open="${sym}">${sym}</button>` : `<p class="card__sym">${sym}</p>`}<p class="card__name">${txt(sub)}</p></div>
        <span class="eyebrow">${isNum(t.rank) ? `Board #${esc(t.rank)}` : 'Off the board'}</span>
      </div>
      <p class="card__big">${simN == null ? DASH : `${simN}<small>% alike</small>`}</p>
      ${arr(t.reasons).length ? `<ul class="why">${arr(t.reasons).map((r) => `<li>${esc(r)}</li>`).join('')}</ul>` : ''}
      ${flags.length ? flagChips(flags, 4) : ''}
      <div class="card__meta"><span>Dump odds <b>${esc(fmtProb(t))}</b></span><span>${esc(price(t.price))} · ${esc(money(t.market_cap))}</span></div>
    </article>`;
  }).join('')}</div>`;
}

/* ── squeeze zone ──────────────────────────────────────────────────────── */
const PARTS = [
  ['model', 'Model', 'Model odds of a +20% intraday spike'],
  ['fee', 'Fee', 'Borrow fee'],
  ['scarcity', 'Supply', 'Few shares available to borrow'],
  ['si', 'SI', 'Short interest as a share of float'],
  ['dtc', 'DTC', 'Days to cover'],
  ['float', 'Float', 'Tiny float'],
  ['short_vol', 'Sh. vol', 'FINRA short-sale share of volume'],
];

function partsBars(parts) {
  const p = obj(parts);
  const label = PARTS.map(([k, , help]) => `${help}: ${isNum(p[k]) ? Math.round(p[k] * 100) : 'unknown'}`).join('; ');
  return `<div class="parts" role="img" aria-label="${esc(`Squeeze danger parts (0–100). ${label}`)}">${PARTS.map(([k, short, help]) => {
    const v = p[k];
    const bar = isNum(v) ? `<i><b style="--h:${Math.round(Math.max(0, Math.min(1, v)) * 100)}%"></b></i>` : '<i class="null"></i>';
    return `<span title="${esc(help)}">${bar}${esc(short)}</span>`;
  }).join('')}</div>`;
}

function renderSqueeze() {
  const root = $('#squeeze-root');
  if (!root) return;
  const z = arr(S.today && S.today.squeeze_zone).filter((p) => p && p.symbol);
  if (!z.length) { root.innerHTML = empty(S.today ? 'Nothing was held back for squeeze danger or missing borrow this session.' : 'The squeeze zone could not be loaded.'); return; }
  root.innerHTML = `<ul class="zone reveal">${z.map((p) => {
    const sym = esc(p.symbol);
    return `<li>
      <div class="z-name"><button type="button" class="tk" data-open="${sym}">${sym}</button><span class="nm">${txt([p.name, p.country].filter(Boolean).join(' · '))}</span>${borrowInline(p.shortability)}</div>
      <div class="z-prob"><b>${esc(fmtProb(p))}</b><small>dump odds</small></div>
      <div class="z-sq">${squeezeMeter(p.squeeze_danger, { large: true })}</div>
      <p class="why">${txt(p.zone_reason)}</p>
      ${partsBars(p.squeeze_parts)}
    </li>`;
  }).join('')}</ul>`;
}

/* ── track record ──────────────────────────────────────────────────────── */
function hbars(items, max, { cls = '', base = null } = {}) {
  const m = max || Math.max(0.01, ...items.map((x) => x.v).filter(isNum));
  const tick = isNum(base) ? `<span class="base" style="left:${(Math.max(0, Math.min(1, base / m)) * 100).toFixed(1)}%"></span>` : '';
  return `<ul class="hbars${cls ? ` ${cls}` : ''}">${items.map((x) => `<li class="${x.hot ? 'hot' : ''}"${x.title ? ` title="${esc(x.title)}"` : ''}><span>${x.html || esc(x.label)}</span><span class="b" aria-hidden="true">${isNum(x.v) ? `<i style="width:${(Math.max(0, Math.min(1, x.v / m)) * 100).toFixed(1)}%"></i>` : ''}${tick}</span><span class="v">${esc(x.fmt ? x.fmt(x.v) : pct(x.v, 1))}</span></li>`).join('')}</ul>`;
}

function liveBlock(sc) {
  const live = obj(sc && sc.live);
  const days = arr(sc && sc.days);
  const head = '<h3 class="rec-sub">Live</h3><p class="note">Every published #1, graded after that session\'s close. Late (after-the-open) runs are excluded.</p>';
  if (!sc) return `<div>${head}${empty(`The scorecard could not be loaded${S.errors['scorecard.json'] ? ` (${esc(S.errors['scorecard.json'])})` : ''}.`)}</div>`;
  if (!live.n_days) return `<div>${head}${empty('<b>No graded sessions yet.</b> The first #1 is graded after its session closes; results appear here the next trading-day evening, once the day’s bars are final. Nothing is back-filled.')}</div>`;
  const first = days.length ? days[days.length - 1].session_date : null;
  return `<div>${head}
    <dl class="tiles">
      ${stat('Sessions', esc(int(live.n_days)), first ? `since ${esc(fmtDay(first, { weekday: false }))}` : '')}
      ${stat('#1 dumped', esc(pct(live.top_dump_rate)), esc(`of ${int(live.top_n)} graded${live.top_halted ? ` (+${int(live.top_halted)} halted, not tradable)` : ''} · all names ${pct(live.universe_dump_rate)}`))}
      ${stat('#1 avg o→c', esc(pct(live.top_mean_oc, 1, true)), esc(`all names ${pct(live.universe_mean_oc, 1, true)}`))}
      ${stat('#1 squeezed', esc(pct(live.top_squeeze_rate)), 'rose 20%+ from the open')}
    </dl>
    ${hbars([
      { label: 'Published #1', v: live.top_dump_rate, hot: true },
      { label: 'Board top 25', v: live.board_dump_rate, hot: true },
      { label: 'All eligible names', v: live.universe_dump_rate },
    ])}
    <p class="note" style="margin-top:8px">Share of sessions that fell 5%+ from open to close.${live.top_squeeze_rate != null ? ` The #1 spiked 20%+ above the open on ${pct(live.top_squeeze_rate)} of graded sessions.` : ''}${(() => { const o = obj(live.one); if (!o.n_days) return ''; return ` The ONE alone (the ${esc(sizeLabel(100000))}+ main-page pick, ${esc(int(o.n_days))} graded session${o.n_days === 1 ? '' : 's'} since ${esc(fmtDay(o.since, { weekday: false }))}): fell 5%+ ${esc(pct(o.dump_rate))}, averaged ${esc(pct(o.mean_oc, 1, true))}${isNum(o.net100) ? ` (a short ${esc(shortPL(o.net100))} per trade after est. $100K cost)` : ''}${obj(obj(o.tiers).high).n ? `; high-conviction days ${esc(pct(o.tiers.high.dump_rate))} of ${esc(int(o.tiers.high.n))}` : ''}${obj(o.stood_aside).n ? `. Days shown as STAND ASIDE are graded but are not trades: the ${esc(int(obj(o.picks).n))} suggested short${obj(o.picks).n === 1 ? '' : 's'} fell 5%+ ${esc(pct(obj(o.picks).dump_rate))} and 3%+ ${esc(pct(obj(o.picks).d3_rate))}${isNum(obj(o.picks).net100) ? ` (a short ${esc(shortPL(o.picks.net100))} per trade after est. $100K cost)` : ''}; the ${esc(int(o.stood_aside.n))} stand-aside day${o.stood_aside.n === 1 ? '' : 's'} fell 3%+ ${esc(pct(o.stood_aside.d3_rate))} and averaged ${esc(pct(o.stood_aside.mean_oc, 1, true))}` : ''}${(() => { const r = obj(o.r35), dn = obj(r.down_nights), ot = obj(r.other); if (!(dn.n || ot.n)) return ''; return `. Overnight-futures test (since ${esc(fmtDay(r.since, { weekday: false }))}): ${dn.n ? `after ${esc(int(dn.n))} down night${dn.n === 1 ? '' : 's'} the ONE fell 5%+ ${esc(pct(dn.dump_rate))}` : 'no down night yet'}, after ${esc(int(ot.n))} other night${ot.n === 1 ? '' : 's'} ${esc(pct(ot.dump_rate))}; decided after ${esc(int(r.decide_at))} down nights`; })()}${(() => { const b = obj(o.basket), ob = obj(b.one_same_days); if (!b.n_days) return ''; return `. Top-3 basket test (since ${esc(fmtDay(b.since, { weekday: false }))}, ${esc(int(b.n_days))} session${b.n_days === 1 ? '' : 's'}): the basket fell 3%+ ${esc(pct(b.d3_rate))} and rose 5%+ ${esc(pct(b.up5_rate))}, averaging ${esc(pct(b.mean_oc, 1, true))}${isNum(b.worst_oc) ? ` (worst day ${esc(pct(b.worst_oc, 1, true))})` : ''}, against the ONE's ${esc(pct(ob.d3_rate))}, ${esc(pct(ob.up5_rate))} and ${esc(pct(ob.mean_oc, 1, true))}${isNum(ob.worst_oc) ? ` (worst ${esc(pct(ob.worst_oc, 1, true))})` : ''} on the same days; decided after ${esc(int(b.decide_at))}`; })()}${(() => { const s = obj(o.shadow_30k), os = obj(s.one_same_days); if (!s.n_days) return ''; return `. ${esc(sizeLabel(BOARD_MIN()))}-floor shadow pick (${esc(int(s.n_days))} session${s.n_days === 1 ? '' : 's'}, the same name as the ONE on ${esc(pct(s.same_as_one_share))}): fell 3%+ ${esc(pct(s.d3_rate))}, rose 5%+ ${esc(pct(s.up5_rate))}, averaged ${esc(pct(s.mean_oc, 1, true))}${isNum(s.net30) ? ` (a short ${esc(shortPL(s.net30))} per trade after est. ${esc(sizeLabel(BOARD_MIN()))} cost)` : ''} vs the ONE's ${esc(pct(os.d3_rate))}, ${esc(pct(os.up5_rate))}, ${esc(pct(os.mean_oc, 1, true))}${isNum(os.net30) ? ` (a short ${esc(shortPL(os.net30))})` : ''}`; })()}${(() => { const tp = obj(o.tape), w = obj(tp.weak), ot = obj(tp.other); if (!(w.n || ot.n)) return ''; return `. Weak-tape rule (from ${esc(fmtDay(tp.since, { weekday: false }))}; STAND ASIDE when IWM closed ${esc(pct(isNum(tp.line) ? tp.line : -0.01, 1, true))} or worse the day before): ${w.n ? `on ${esc(int(w.n))} weak-tape day${w.n === 1 ? '' : 's'} the ONE averaged ${esc(pct(w.mean_oc, 1, true))} and rose 10%+ on ${esc(pct(w.up10_rate))}` : 'no weak-tape day yet'}, ${ot.n ? `on ${esc(int(ot.n))} other day${ot.n === 1 ? '' : 's'} ${esc(pct(ot.mean_oc, 1, true))} and ${esc(pct(ot.up10_rate))}` : 'no other graded day yet'}`; })()}${(() => { const er = obj(o.earnings), r = obj(er.reported), ot = obj(er.other); const left = isNum(er.unchecked) && er.unchecked > 0 ? ` (${esc(int(er.unchecked))} session${er.unchecked === 1 ? '' : 's'} without a complete check left out)` : ''; if (!r.n && !left) return ''; return `. Results rule (${er.rule_on ? 'STAND ASIDE' : 'labelled only'} when the ONE reported results since the last close): ${r.n ? `on ${esc(int(r.n))} such day${r.n === 1 ? '' : 's'} the ONE averaged ${esc(pct(r.mean_oc, 1, true))} and rose 10%+ on ${esc(pct(r.up10_rate))}${ot.n ? `, other days ${esc(pct(ot.mean_oc, 1, true))} and ${esc(pct(ot.up10_rate))}` : ''}` : 'no results day graded yet'}${left}${isNum(er.review_at) && r.n >= er.review_at ? ` · review due (${esc(int(er.review_at))} results days graded)` : ` · back to the owner after ${esc(int(er.review_at || 15))} results days`}`; })()}.${(() => { const c = obj(o.check); if (!isNum(c.expected_rate)) return ''; return c.status === 'too few days' ? ` The backtest expects about ${esc(pct(c.expected_rate))}; ${esc(int(c.min_days))}+ graded days are needed before the live rate means much.` : c.status === 'below backtest' ? ` Below its backtest (about ${esc(pct(c.expected_rate))}): this few dumps would happen by chance only ${esc(pct(c.p_this_few_or_fewer, 1))} of the time — the model is being re-examined.` : ` Consistent with its backtest (about ${esc(pct(c.expected_rate))}).`; })()}`; })()}${(() => { const c = obj(live.classic), e = obj(c.earlier); if (!(c.n || e.n)) return ''; return ` The classic pick (the early-October rule (1–12 Oct) — highest dump odds among all publishable names, any size): ${e.n ? `as the main pick ${esc(fmtDay(e.since, { weekday: false }))}–${esc(fmtDay(e.until, { weekday: false }))} it fell 5%+ on ${esc(int(Math.round(e.dump_rate * e.n)))} of ${esc(int(e.n))} sessions and averaged ${esc(pct(e.mean_oc, 1, true))}` : ''}${e.n && c.n ? '; ' : ''}${c.n ? `recorded beside the ONE since ${esc(fmtDay(c.since, { weekday: false }))} (${esc(int(c.n))} session${c.n === 1 ? '' : 's'}): fell 5%+ ${esc(pct(c.dump_rate))}, 3%+ ${esc(pct(c.d3_rate))}, rose 10%+ ${esc(pct(c.up10_rate))}, spiked 20%+ above the open ${esc(pct(c.squeeze_rate))}, averaged ${esc(pct(c.mean_oc, 1, true))}${isNum(c.net5) ? ` (a short ${esc(shortPL(c.net5))} per trade after est. $5K cost)` : ''}` : ''}. Its size is small: most days it absorbs only $5K–$10K.`; })()}${(() => { const b3 = obj(live.board30); if (!b3.n_days) return obj(obj(S.today).model).board_ranker === 'liq' ? ` From ${esc(fmtDay(S.today.session_date, { weekday: false }))} the board is ${esc(sizeLabel(BOARD_MIN()))}-only (liquid names, which dump less often); the rates above so far grade the earlier any-liquidity board.` : ''; const oneSince = obj(live.one).since; return ` The rates above mix ${oneSince ? 'three' : 'two'} eras: before ${esc(fmtDay(b3.since, { weekday: false }))} the any-liquidity dump-odds board${oneSince ? `; then the ${esc(sizeLabel(BOARD_MIN()))} board's own #1; from ${esc(fmtDay(oneSince, { weekday: false }))} the ONE` : `, since then the ${esc(sizeLabel(BOARD_MIN()))} board`}. ${esc(sizeLabel(BOARD_MIN()))} board alone (${esc(int(b3.n_days))} graded session${b3.n_days === 1 ? '' : 's'}): ${isNum(b3.top_dump_rate) ? `its own #1 (${esc(int(b3.top_n))} session${b3.top_n === 1 ? '' : 's'} before the ONE) dumped ${esc(pct(b3.top_dump_rate))}, averaged ${esc(pct(b3.top_mean_oc, 1, true))}${isNum(b3.top_net30) ? ` (a short ${esc(shortPL(b3.top_net30))} per trade after est. ${esc(sizeLabel(BOARD_MIN()))} cost)` : ''}; ` : ''}all board names dumped ${esc(pct(b3.board100_dump_rate))}${isNum(b3.board100_net30) ? `; a short ${esc(shortPL(b3.board100_net30))} per name after est. cost` : ''}; all eligible names ${esc(pct(b3.universe_dump_rate))}.`; })()}${live.n_unverified ? ` ${int(live.n_unverified)} session(s) excluded because the pick could not be confirmed public before the open.` : ''} ${live.n_days < 60 ? 'Small sample: these rates will move a lot as days accumulate.' : ''}</p>
  </div>`;
}

/** The ONE's walk-forward record (model.json "one"), per model tab. */
function oneTiles(tab) {
  const one = obj(obj(S.model).one);
  const rep = obj(one[tab]);
  const r = obj(rep.overall);
  if (!isNum(r.hit)) return '';
  const tl = (k) => obj(obj(rep.tiers)[k]);
  const q = one.size || 100000;
  const red = (v) => `<span class="${isNum(v) && v < 0 ? 'red' : ''}">${esc(pct(v, 1, true))}</span>`;
  return `<p class="eyebrow" style="margin:0 0 8px">The ONE — the main-page pick: shortable at ${esc(sizeLabel(q))}+, consensus of three dump models</p>
    <dl class="tiles">
      ${stat('Fell 5%+', esc(pct(r.hit)), esc(`10%+ on ${pct(r.big10)} · a typical ${sizeLabel(q)}-shortable stock ${pct(rep.base_dump, 1)} · ${int(r.days)} sessions`))}
      ${stat('High-conviction days', esc(pct(tl('high').hit)), esc(`${int(tl('high').days)} sessions (${pct(tl('high').share)} of days) · medium ${pct(tl('medium').hit)} · low ${pct(tl('low').hit)}`))}
      ${stat('Average move', esc(pct(r.mean_oc, 1, true)), esc(`median ${pct(r.median_oc, 1, true)} · rose 5%+ instead on ${pct(r.pump)} · spiked 20%+ on ${pct(r.squeeze)}`))}
      ${stat(`Short's net at ${sizeLabel(q)}`, red(r[`net_${q}`]), esc(`a short's result per trade after each pick's own est. cost · $500K ${pct(r.net_500000, 1, true)} · $1M ${pct(r.net_1000000, 1, true)}`))}
    </dl>`;
}

/** The $30K board's own walk-forward record (model.json "liquid"), per model tab. */
function liqTiles(tab) {
  const liq = obj(obj(S.model).liquid);
  const rep = obj(liq[tab]);
  const b1 = liqBand(rep, 1, 1), b10 = liqBand(rep, 1, 10), b100 = liqBand(rep, 1, 100);
  if (!b1 || !isNum(b1.hit)) return '';
  const sz = sizeLabel(isNum(liq.size) ? liq.size : 30000);
  const red = (v) => `<span class="${isNum(v) && v < 0 ? 'red' : ''}">${esc(pct(v, 1, true))}</span>`;
  return `<p class="eyebrow" style="margin:0 0 8px">The ${esc(sz)} board — what is published: every name can take ${esc(sz)} without moving the price</p>
    <dl class="tiles">
      ${stat('#1 dumped', esc(pct(b1.hit)), esc(`average ${sz}-ready name ${pct(rep.base_dump, 1)} · spiked 20%+ on ${pct(b1.squeeze)}`))}
      ${stat(`#1 net at ${sz}`, red(b1.net), esc(`short gain ${pct(-b1.mean_oc, 1, true)} minus est. cost ${pct(b1.cost, 1)} · won ${pct(b1.win)}`))}
      ${b10 ? stat(`Top 10 net at ${sz}`, red(b10.net), esc(`dumped ${pct(b10.hit)} · average move ${pct(b10.mean_oc, 1, true)}`)) : ''}
      ${b100 ? stat(`All 100 net at ${sz}`, red(b100.net), esc(`dumped ${pct(b100.hit)} · average move ${pct(b100.mean_oc, 1, true)} · per name per session`)) : ''}
    </dl>
    <p class="eyebrow" style="margin:16px 0 8px">The dump-odds model on every eligible name, any liquidity — the odds shown on each card</p>`;
}

function backtestBlock(m) {
  const head = '<h3 class="rec-sub">Backtest</h3>';
  if (!m) return `<div>${head}${empty(`No model report yet${S.errors['model.json'] ? ` (${esc(S.errors['model.json'])})` : ''}. It appears after the first training run.`)}</div>`;
  const tab = S.tab;
  const sim = obj(obj(m.sim)[tab]);
  const oos = obj(obj(m.oos)[tab]);
  const base = obj(m.base_rate).dump;
  const cost = isNum(sim.cost_assumption) ? sim.cost_assumption : null;
  const tabs = ['m0', 'm1'].filter((k) => obj(m.sim)[k] || obj(m.oos)[k]);
  const tabHTML = tabs.map((k) => `<button type="button" role="tab" id="tab-${k}" aria-controls="bt-panel" aria-selected="${k === tab}" tabindex="${k === tab ? 0 : -1}" data-tab="${k}">${k === 'm1' ? (m.morning_set === 'pm' ? 'M1 · + the last pre-market trade before 8:00 ET' : m.morning_set && m.morning_set !== 'official' ? 'M1 · + after-hours & pre-market trading (through 9:00 ET)' : 'M1 · knows the real open (live uses a pre-market proxy)') : 'M0 · close only (evening run; morning fallback)'}</button>`).join('');
  const nDays = arr(sim.daily).length;
  return `<div>${head}
    <p class="note">Walk-forward, out of sample${m.trained_through ? ` through ${esc(fmtDay(m.trained_through, { weekday: false, year: true }))}` : ''}. Short the #1 at the open, cover at the close${isNum(cost) ? `, ${esc(pct(cost, 0))} round-trip cost` : ''}. The published rule skips names under the Rule 201 short-sale restriction and names trading under $300K a day; it still assumes borrow was always available — often it isn't.${m.publication_rule ? ` <span class="sr-only">${esc(m.publication_rule.text || '')}</span>` : ''}</p>
    <div class="tabs" role="tablist" aria-label="Model version">${tabHTML}</div>
    <div id="bt-panel" role="tabpanel" aria-labelledby="tab-${tab}">
      ${oneTiles(tab)}
      ${liqTiles(tab)}
      <dl class="tiles">
        ${stat(obj(obj(S.model).liquid)[tab] ? '#1 by dump odds dumped' : 'Published #1 dumped', esc(pct(isNum(oos.pub1_hit) ? oos.pub1_hit : oos.top1_hit)), esc(`raw #1 ${pct(oos.top1_hit)} · average name ${pct(base, 1)}`))}
        ${stat('…and spiked 20%+', esc(pct(isNum(oos.pub1_squeeze_rate) ? oos.pub1_squeeze_rate : oos.top1_squeeze_rate)), 'above the open, same session — the move that stops shorts out')}
        ${realisticTiles(sim, cost)}
      </dl>
      ${swingTiles()}
      ${nDays ? '<div class="chart" id="eq-chart"></div><div class="legend"><span><i></i>#1 by dump odds (no Rule 201, ≥ $300K/day, any size), net of each pick\'s own est. cost at $10K</span><span><i class="g"></i>Raw #1 (incl. Rule 201 names), flat 1% cost</span></div>' : empty('No simulated days in this report.')}
    </div>
  </div>`;
}

/** Net of each pick's own estimated cost (capacity model) at $10K / $50K, flat-1% beside it. */
function realisticTiles(sim, cost) {
  const re = obj(sim.realistic);
  const r10 = obj(re['10000']);
  const r50 = obj(re['50000']);
  if (!isNum(r10.net_mean)) {
    return `${stat('Win rate', esc(pct(isNum(sim.pub_win_rate) ? sim.pub_win_rate : sim.win_rate)), esc(`after a flat ${pct(cost, 0)} cost`))}
      ${stat('Risking 10% a day', esc(isNum(obj(sim.compounded_pub).final_multiple) ? `${fixed(sim.compounded_pub.final_multiple, 2)}×` : DASH), 'flat-cost compounded multiple')}`;
  }
  return `${stat("Short's net per trade at $10K",`<span class="${r10.net_mean < 0 ? 'red' : ''}">${esc(pct(r10.net_mean, 1, true))}</span>`, esc(`after each pick's own est. cost (avg ${pct(r10.mean_cost, 1)}); at $50K ${pct(r50.net_mean, 1, true)} (cost ${pct(r50.mean_cost, 1)})`))}
      ${stat('Win rate at $10K', esc(pct(r10.win_rate)), esc(`compounded 10%/day ×${fixed(r10.compounded, 2)}; flat-1% version ×${isNum(obj(sim.compounded_pub).final_multiple) ? fixed(sim.compounded_pub.final_multiple, 2) : DASH}`))}`;
}

function swingTiles() {
  const sw = swingReport();
  if (!isNum(sw.top1_hit) && !isNum(sw.pub1_hit)) return '';
  const sim = obj(sw.sim_pub && Object.keys(obj(sw.sim_pub)).length ? sw.sim_pub : sw.sim);
  const bs = isNum(sw.base_rate) ? sw.base_rate : baseOf('swing');
  return `<p class="eyebrow" style="margin:8px 0 0">5-session swing · short the swing #1 at the next open, cover at the fifth close</p>
    <dl class="tiles">
      ${stat('Fell 15%+', esc(pct(isNum(sw.pub1_hit) ? sw.pub1_hit : sw.top1_hit)), esc(`average name ${pct(bs, 1)}`))}
      ${stat('Average 5-session move', esc(pct(isNum(sw.pub1_mean_c5) ? sw.pub1_mean_c5 : sw.top1_mean_c5, 1, true)), esc(`median ${pct(isNum(sw.pub1_median_c5) ? sw.pub1_median_c5 : sw.top1_median_c5, 1, true)} · all daily entries (overlapping), before costs and borrow`))}
      ${stat('Net per trade', `<span class="${isNum(sim.mean_trade_net) && sim.mean_trade_net < 0 ? 'red' : ''}">${esc(pct(sim.mean_trade_net, 1, true))}</span>`, esc(`${isNum(sim.n_trades) ? `${int(sim.n_trades)} non-overlapping trades` : 'non-overlapping trades'}, after ${pct(sim.cost_assumption, 0)} cost, before borrow · won ${pct(sim.win_rate, 0)} of them${isNum(sim.mean_trade_net) && sim.mean_trade_net < 0 ? ' — the losers are much bigger than the winners' : ''}`))}
      ${stat('Worst trade', esc(pct(isNum(sim.worst_trade) ? sim.worst_trade : sim.worst, 0, true)), esc(isNum(sim.n_trades) ? `${int(sim.n_trades)} trades` : 'short return'))}
    </dl>`;
}

function modelDetail(m) {
  if (!m) return '';
  const tab = S.tab;
  const oos = obj(m.oos);
  const o = obj(oos[tab]);
  const base = obj(m.base_rate).dump;
  const rowsDef = [
    ['AUC (0.5 = coin flip)', 'auc', (v) => fixed(v, 3)],
    ['Brier score (lower is better)', 'brier', (v) => fixed(v, 3)],
    ['#1 of the day dumped', 'top1_hit', (v) => pct(v, 1)],
    ['Top 10 dumped', 'top10_hit', (v) => pct(v, 1)],
    ['Top decile dumped', 'top_decile_hit', (v) => pct(v, 1)],
    ['#1 avg open→close', 'top1_mean_oc', (v) => pct(v, 1, true)],
    ['Top 10 avg open→close', 'top10_mean_oc', (v) => pct(v, 1, true)],
    ['Published-rule #1 dumped', 'pub1_hit', (v) => pct(v, 1)],
    ['Published-rule #1 avg open→close', 'pub1_mean_oc', (v) => pct(v, 1, true)],
    ['Raw #1 under Rule 201 next day', 'top1_ssr_rate', (v) => pct(v, 0)],
    ['Same score ranks +5% UP days (AUC)', '@pump_auc', (v) => fixed(v, 3)],
    ['Dump vs pump among big moves (0.5 = no direction)', '@dump_vs_pump_auc', (v) => fixed(v, 3)],
    ['Test sessions', 'days', int],
  ];
  const getv = (c, k) => (k[0] === '@' ? obj(obj(m.directional)[c])[k.slice(1)] : obj(oos[c])[k]);
  const cols = ['m0', 'm1'].filter((k) => oos[k]);
  const mt = cols.length ? `<div class="table-scroll"><table class="mtable"><caption class="sr-only">Out-of-sample metrics by model</caption><thead><tr><th scope="col">Metric</th>${cols.map((k) => `<th scope="col">${k.toUpperCase()}</th>`).join('')}</tr></thead><tbody>${rowsDef.map(([l, k, f]) => `<tr><th scope="row">${esc(l)}</th>${cols.map((c) => `<td>${esc(f(getv(c, k)))}</td>`).join('')}</tr>`).join('')}</tbody></table></div>` : '';
  const fam = {};
  arr(tab === 'm1' && arr(m.importance_m1).length ? m.importance_m1 : m.importance).forEach((r) => { if (r && isNum(r.importance)) fam[r.family] = (fam[r.family] || 0) + r.importance; });
  const famItems = Object.entries(fam).sort((a, b) => b[1] - a[1]).map(([k, v]) => ({ label: FAMILY_LABEL[k] || humanize(k), v, fmt: (x) => fixed(x * 1000, 1) }));
  const trainMeta = [
    isNum(m.n_rows) ? `${int(m.n_rows)} name-days` : null,
    isNum(m.n_symbols) ? `${int(m.n_symbols)} symbols` : null,
    isNum(m.n_days) ? `${int(m.n_days)} sessions` : null,
    m.trained_at ? `trained ${fmtStamp(m.trained_at, { year: true })}` : null,
  ].filter(Boolean).join(' · ');
  return `
    <div class="rec-grid rec-block reveal">
      <div>
        <h3 class="rec-sub">Calibration</h3>
        <p class="note">When the model said X%, how often did it happen? Points on the dashed line mean the odds can be taken at face value.</p>
        <div class="chart chart--fixed" id="cal-chart"></div>
      </div>
      <div>
        <h3 class="rec-sub">Top of the list vs everyone</h3>
        <p class="note">Share of test sessions that dumped, ${esc(tab.toUpperCase())}.</p>
        ${hbars([
          { label: '#1 of the day', v: o.top1_hit, hot: true },
          { label: 'Top 10', v: o.top10_hit, hot: true },
          { label: 'Top decile', v: o.top_decile_hit, hot: true },
          { label: 'Base rate (all names)', v: base },
        ])}
        <div style="margin-top:32px">${mt}</div>
      </div>
    </div>
    <div class="rec-grid rec-block reveal">
      <div>
        <h3 class="rec-sub">What it leans on</h3>
        <p class="note">Permutation importance summed by signal family (× 1,000). Bigger = the model's accuracy drops more when that family is scrambled.</p>
        ${famItems.length ? hbars(famItems) : empty('No importance table in this report.')}
      </div>
      <div>
        <h3 class="rec-sub">Caveats</h3>
        ${trainMeta ? `<p class="note">${esc(trainMeta)}</p>` : ''}
        ${arr(m.caveats).length ? `<ul class="caveats">${arr(m.caveats).map((c) => `<li>${esc(c)}</li>`).join('')}</ul>` : empty('None listed in this report.')}
        ${m.targets ? `<ul class="caveats">${Object.entries(obj(m.targets)).map(([k, v]) => `<li><b>${esc(humanize(k))}</b> = ${esc(v)}</li>`).join('')}</ul>` : ''}
      </div>
    </div>
    `;
}

function dayRow(d) {
  const o = obj(d.outcome);
  const top = obj(d.top);
  const ot = obj(o.top);
  let res = DASH;
  let cls = '';
  if (ot.missing) res = 'No data';
  else if (ot.dump === true) { res = 'Dumped'; cls = 'res-dump'; } else if (ot.squeezed === true) { res = 'Squeezed'; cls = 'res-sq'; } else if (ot.dump === false) res = 'No dump';
  const aside = top.one_stand_aside ? ' <span class="muted">(stand aside)</span>' : '';
  return `<tr><td>${esc(fmtDay(d.session_date, { weekday: true }))}</td><td>${txt(top.symbol)}${aside}</td><td>${esc(pct(top.prob_dump))}</td><td>${esc(pct(ot.oc, 1, true))}</td><td class="${cls}">${esc(res)}</td><td>${esc(pct(o.board_dump_rate))}</td><td>${esc(pct(o.universe_dump_rate))}</td></tr>`;
}

function daysBlock(sc) {
  const days = arr(sc && sc.days).filter(Boolean);
  if (!days.length) return '';
  const head = '<thead><tr><th scope="col">Session</th><th scope="col">#1</th><th scope="col">Odds</th><th scope="col">Open→close</th><th scope="col">Result</th><th scope="col">Top 25 dumped</th><th scope="col">All names</th></tr></thead>';
  return `<div class="rec-block reveal">
    <h3 class="rec-sub">Every graded session</h3>
    <p class="note" style="margin-bottom:24px">Newest first. “Dumped” = fell 5%+ from open to close. “Squeezed” = rose 20%+ from the open at some point.</p>
    <div class="table-scroll"><table class="days" id="days-table"><caption class="sr-only">Graded sessions</caption>${head}<tbody>${days.slice(0, DAYS_SHOW).map(dayRow).join('')}</tbody></table></div>
    ${days.length > DAYS_SHOW ? `<div class="more"><button class="btn btn--quiet" type="button" data-days-all aria-controls="days-table">Show all ${days.length}</button></div>` : ''}
  </div>`;
}

function renderRecord() {
  const root = $('#record-root');
  if (!root) return;
  dispose(S.disposers.record);
  const m = S.model;
  if (m && !obj(m.sim)[S.tab] && !obj(m.oos)[S.tab]) S.tab = obj(m.sim).m0 ? 'm0' : 'm1';
  root.innerHTML = `<div class="rec-grid rec-block reveal">${liveBlock(S.scorecard)}${backtestBlock(m)}</div>${modelDetail(m)}${daysBlock(S.scorecard)}`;
  mountRecordCharts();
}

function mountRecordCharts() {
  const m = S.model;
  if (!m) return;
  const sim = obj(obj(m.sim)[S.tab]);
  const eq = $('#eq-chart');
  if (eq) {
    const daily = arr(sim.daily).filter((r) => Array.isArray(r) && typeof r[0] === 'string');
    const cost = isNum(sim.cost_assumption) ? sim.cost_assumption : 0;
    let g = 0;
    let n = 0;
    const gross = [];
    const net = [];
    daily.forEach((r) => {
      if (isNum(r[1])) g += -r[1] - cost;               // raw #1, net
      if (isNum(r[4])) n += -r[4] - (isNum(r[5]) ? r[5] : cost);   // published rule, net of its own est. cost at $10K
      else if (r.length < 5 && isNum(r[1])) n += -r[1] - cost;
      gross.push(g);
      net.push(n);
    });
    S.disposers.record.push(equityChart(eq, daily.map((r) => r[0]), [
      { name: 'Raw #1, net', cls: 'l-gross', values: gross },
      { name: '#1 by dump odds (no Rule 201, ≥ $300K/day), net', cls: 'l-net', values: net },
    ], { label: `Cumulative sum of daily short returns, ${S.tab.toUpperCase()}: the dump-odds #1 (no Rule 201, at least $300K a day, any size) versus the raw #1, both net of cost` }));
  }
  const cal = $('#cal-chart');
  if (cal) {
    const c = obj(m.calibration);
    const bins = arr(c[S.tab]).length ? c[S.tab] : arr(c.m1);
    S.disposers.record.push(calibrationChart(cal, bins));
  }
}

/* ── evidence ──────────────────────────────────────────────────────────── */
function renderEvidence() {
  const root = $('#evidence-root');
  if (!root) return;
  const ev = S.evidence;
  if (!ev) { root.innerHTML = empty(`No event studies yet${S.errors['evidence.json'] ? ` (${esc(S.errors['evidence.json'])})` : ''}. They appear after the first training run.`); return; }
  const base = ev.baseline || arr(ev.studies).find((s) => s && s.id === 'baseline') || null;
  const studies = arr(ev.studies).filter((s) => s && s.id !== 'baseline');
  const all = [base, ...studies].filter(Boolean);
  if (!all.length) { root.innerHTML = empty('The evidence file has no studies.'); return; }
  const vals = all.flatMap((s) => [s.pct_dump, ...arr(s.ci_pct_dump)]).filter(isNum);
  const max = Math.max(0.1, Math.ceil((Math.max(0, ...vals) * 1.08) / 0.05) * 0.05);
  const bp = base ? base.pct_dump : null;
  root.innerHTML = `<p class="note reveal" style="margin-bottom:24px">Red tick = share that fell 5%+ open→close the next session · whisker = 95% interval · dashed = the comparison group (all names, ${esc(pct(bp, 1))}, unless the card says otherwise).</p>
    <div class="grid-cards reveal">${all.map((s) => {
      const isBase = s === base;
      const ci = arr(s.ci_pct_dump);
      const small = isNum(s.n) && s.n < 200;
      // some studies compare with their own matched group, not with all names
      const ref = isNum(s.ref_pct_dump) ? s.ref_pct_dump : bp;
      const refLab = isNum(s.ref_pct_dump) && isNum(bp) && Math.abs(s.ref_pct_dump - bp) > 0.002 ? 'comparable names' : 'all names';
      const sr = `${pct(s.pct_dump, 1)} dumped${ci.length === 2 && isNum(ci[0]) && isNum(ci[1]) ? ` (95% interval ${pct(ci[0], 1)} to ${pct(ci[1], 1)})` : ''}${isBase ? '' : `, versus ${pct(ref, 1)} for ${refLab}`}.`;
      return `<article class="card ev-card${isBase ? ' is-base' : ''}">
        <p class="eyebrow">${isBase ? 'Baseline · ' : ''}n = ${esc(int(s.n))}${isNum(s.n_symbols) ? ` · ${esc(int(s.n_symbols))} names` : ''}${small ? ' · small sample' : ''}</p>
        <h3>${txt(s.title)}</h3>
        <p class="ev-plain">${txt(s.plain)}</p>
        <div>${whisker(s.pct_dump, ci, isBase ? null : ref, max)}<div class="ev-scale" aria-hidden="true"><span>0%</span><span>${esc(pct(max))}</span></div></div>
        <p class="sr-only">${esc(sr)}</p>
        <div class="ev-nums">
          <span><b>${esc(pct(s.pct_dump, 1))}</b>dumped next session</span>
          <span><b>${esc(isBase ? '1.0×' : liftTxt(s.lift_dump))}</b>vs ${refLab}${refLab === 'comparable names' ? ` (${esc(pct(ref, 1))})` : ''}</span>
          <span><b>${esc(pct(s.median_oc, 1, true))}</b>median open→close</span>
          ${isNum(s.pct_up5) ? `<span><b>${esc(pct(s.pct_up5, 1))}</b>ran UP 5%+ instead</span>` : ''}
          ${isNum(s.pct_swing) ? `<span><b>${esc(pct(s.pct_swing, 1))}</b>fell 15%+ within 5 sessions</span>` : ''}
          ${!isBase && s.skew ? `<span><b>${esc(s.skew === 'down' ? 'Down' : s.skew === 'up' ? 'Up' : 'Both ways')}</b>which way it tilts</span>` : ''}
        </div>
      </article>`;
    }).join('')}</div>`;
}

/* ── swing report (model.json) ─────────────────────────────────────────── */
function swingReport() {
  const sw = obj(obj(S.model).swing);
  return obj(sw[S.tab] || sw.m0);
}

/* ── live tape (docs/data/live.json, ~every 15 min in session) ─────────── */
function liveFresh() {
  const L = S.live;
  const t = S.today;
  return L && t && L.session_date && L.session_date === t.session_date ? L : null;
}

function renderLive() {
  const sec = $('#live');
  const root = $('#live-root');
  if (!sec || !root) return;
  S.disposers.live.forEach((d) => { try { d(); } catch { /* ignore */ } });
  S.disposers.live = [];
  const L = liveFresh();
  sec.hidden = !L;
  if (!L) { root.innerHTML = ''; return; }
  const top = L.top;
  const rows = arr(L.board).filter((r) => r && r.symbol)
    .slice().sort((a, b) => (isNum(a.oc_now) ? a.oc_now : 9) - (isNum(b.oc_now) ? b.oc_now : 9));
  const down5 = rows.filter((r) => isNum(r.oc_now) && r.oc_now <= -0.05).length;
  const tk = (s) => (S.recs.has(s) ? `<button type="button" class="tk" data-open="${esc(s)}">${esc(s)}</button>` : esc(s));
  root.innerHTML = `
    <p class="note live-note">Snapshot ${esc(fmtStamp(L.asof))}. ${esc(L.note || 'Live and unofficial.')}</p>
    ${top ? `<dl class="tiles reveal">
      ${stat(`#1 ${esc(top.symbol)} · open → now`, `<span class="${isNum(top.oc_now) && top.oc_now < 0 ? 'red' : ''}">${esc(pct(top.oc_now, 1, true))}</span>`, esc(`${price(top.open)} open → ${price(top.last)} last`))}
      ${stat('High since the open', esc(pct(top.oh_now, 1, true)), 'the rip a short had to sit through')}
      ${stat('Low since the open', esc(pct(top.ol_now, 1, true)), 'the best cover so far')}
      ${stat('Board top 25, open → now', esc(pct(L.board_mean_oc_now, 1, true)), esc(`${down5} of ${rows.length} down 5%+ so far${arr(L.unquoted).length ? ` · ${arr(L.unquoted).length} with no regular-session quote (halted or no data): ${arr(L.unquoted).slice(0, 6).join(', ')}` : ''}`))}
      ${arr(L.board_ext).length ? stat('Ranks 26–100, open → now', esc(pct(L.board_ext_mean_oc_now, 1, true)), esc(`${arr(L.board_ext).filter((r) => isNum(r.oc_now) && r.oc_now <= -0.05).length} of ${arr(L.board_ext).length} down 5%+ · read hourly${L.board_ext_asof ? `, last ${fmtStamp(L.board_ext_asof)}` : ''}`)) : ''}
    </dl>
    <div class="chart" id="live-chart"></div>` : empty('No live quote for the #1 in this snapshot.')}
    ${rows.length ? `<div class="table-scroll" style="margin-top:32px"><table class="mtable"><caption class="sr-only">Board names, open to now</caption>
      <thead><tr><th scope="col">Ticker</th><th scope="col">Open</th><th scope="col">Last</th><th scope="col">Open→now</th><th scope="col">High vs open</th><th scope="col">Low vs open</th><th scope="col">Spread now</th></tr></thead>
      <tbody>${rows.map((r) => `<tr><th scope="row">${tk(r.symbol)}</th><td>${esc(price(r.open))}</td><td>${esc(price(r.last))}</td><td class="${isNum(r.oc_now) && r.oc_now <= -0.05 ? 'red' : ''}">${esc(pct(r.oc_now, 1, true))}</td><td>${esc(pct(isNum(r.high) && r.open ? r.high / r.open - 1 : null, 1, true))}</td><td>${esc(pct(isNum(r.low) && r.open ? r.low / r.open - 1 : null, 1, true))}</td><td>${esc(isNum(r.spread_now) ? pct(r.spread_now, 2) : DASH)}</td></tr>`).join('')}</tbody></table></div>` : ''}`;
  const el = $('#live-chart');
  if (el && top) {
    try { S.disposers.live.push(intradayChart(el, top.points, { open: top.open, label: `${top.symbol} since the open` })); } catch (e) { console.error('[gravity] live chart', e); }
  }
  revealAll(root);  // re-rendered nodes must not stay at opacity 0
}

let livePoll = 0;
function startLivePoll() {
  if (livePoll) return;
  livePoll = setInterval(async () => {
    if (document.hidden || marketPhaseNow() !== 'open') return;
    const L = await getJSON('live.json');
    if (L && (!S.live || L.asof !== S.live.asof)) {
      S.live = L;
      safe('live', renderLive);
    }
  }, LIVE_POLL_MS);
}

/* ── swing board ───────────────────────────────────────────────────────── */
function renderSwing() {
  const root = $('#swing-root');
  if (!root) return;
  const sb = arr(S.today && S.today.swing_board).filter((p) => p && p.symbol);
  if (!sb.length) { root.innerHTML = empty(S.today ? 'The swing model has not published a board yet — it appears after the next retrain.' : 'The swing board could not be loaded.'); return; }
  const bs = baseOf('swing');
  const max = Math.max(0.2, Math.ceil((Math.max(0, ...sb.map((p) => p.prob_swing).filter(isNum)) * 1.1) / 0.1) * 0.1);
  const sw = swingReport();
  const bt = isNum(sw.pub1_hit) || isNum(sw.top1_hit)
    ? `<p class="note" style="margin-bottom:24px">Backtest (out of sample): the top swing pick fell 15%+ by the fifth close on ${esc(pct(isNum(sw.pub1_hit) ? sw.pub1_hit : sw.top1_hit))} of entries${isNum(sw.pub1_mean_c5) ? `, averaging ${esc(pct(sw.pub1_mean_c5, 1, true))}` : ''}${isNum(bs) ? ` — versus ${esc(pct(bs, 1))} for the average name` : ''}. ${(() => { const sim = obj(sw.sim_pub && Object.keys(obj(sw.sim_pub)).length ? sw.sim_pub : sw.sim); return isNum(sim.mean_trade_net) ? `But as a trade it ${sim.mean_trade_net < 0 ? 'lost' : 'made'} ${esc(pct(Math.abs(sim.mean_trade_net), 1))} per trade on average after a ${esc(pct(sim.cost_assumption, 0))} cost (${esc(int(sim.n_trades))} non-overlapping trades, before borrow)${sim.mean_trade_net < 0 ? ' — the occasional squeeze outweighs the many winners' : ''}. ` : ''; })()}Multi-day shorts also pay borrow every day and ride every overnight gap.</p>` : '';
  root.innerHTML = `${bt}<div class="table-scroll reveal"><table class="mtable swing-table"><caption class="sr-only">Swing board: highest odds of a 15%+ fall over five sessions</caption>
    <thead><tr><th scope="col">#</th><th scope="col">Ticker</th><th scope="col">Swing odds${isNum(bs) ? ` <span class="muted">· base ${esc(pct(bs, 1))}</span>` : ''}</th><th scope="col">Today's skew</th><th scope="col">Today's dump odds</th><th scope="col">Borrow</th><th scope="col">Board</th></tr></thead>
    <tbody>${sb.map((p) => `<tr>
      <td>${isNum(p.rank) ? pad2(p.rank) : DASH}</td>
      <th scope="row" class="sw-name"><button type="button" class="tk" data-open="${esc(p.symbol)}">${esc(p.symbol)}</button><span class="nm">${txt([p.name, p.country].filter(Boolean).join(' · '))}</span>${arr(p.flags).length ? flagChips(p.flags, 3) : ''}</th>
      <td class="c-prob"><span class="pv">${esc(pct(p.prob_swing))}</span>${probBar(p.prob_swing, bs, max)}</td>
      <td>${esc(isNum(p.skew) ? `${pct(p.skew)} down` : DASH)}</td>
      <td>${esc(fmtProb(p))}</td>
      <td>${borrowInline(p.shortability)}</td>
      <td>${isNum(p.board_rank) ? `#${esc(p.board_rank)}` : DASH}</td>
    </tr>`).join('')}</tbody></table></div>`;
}

/* ── market regime & sector heat ───────────────────────────────────────── */
function ordinal(n) {
  const v = n % 100;
  return `${n}${v >= 11 && v <= 13 ? 'th' : ({ 1: 'st', 2: 'nd', 3: 'rd' })[n % 10] || 'th'}`;
}
function renderMarket() {
  const root = $('#market-root');
  if (!root) return;
  const m = S.today && S.today.market;
  const secs = arr(S.today && S.today.sectors);
  if (!m && !secs.length) { root.innerHTML = empty('No market block in this feed yet.'); return; }
  const mm = obj(m);
  const regime = mm.regime ? `${humanize(mm.regime)}${isNum(mm.regime_pct) ? ` · ${ordinal(Math.round(mm.regime_pct))} pct` : ''}` : DASH;
  const tiles = `<dl class="tiles reveal">
    ${stat('Dump-odds regime', esc(regime), 'today\'s average odds vs the last year of sessions')}
    ${stat('Up yesterday', esc(pct(mm.breadth_up)), esc(`median name ${pct(mm.median_r1, 1, true)} · IWM ${pct(mm.iwm_r1, 1, true)}`))}
    ${stat('Big movers', esc(`${int(mm.n_up20)} / ${int(mm.n_down20)}`), 'names up 20%+ / down 20%+ yesterday')}
    ${stat('Realised dump rate', esc(pct(mm.universe_dump_rate_20d, 1)), 'share of names that fell 5%+ open→close, last 20 sessions')}
  </dl>`;
  const maxP = Math.max(0.01, ...secs.map((s) => s.mean_prob).filter(isNum));
  const bars = secs.length ? hbars(secs.map((s, i) => ({
    label: s.sector, v: s.mean_prob, hot: i === 0, fmt: (x) => pct(x, 1),
    html: `${esc(s.sector)} <span class="muted mono">· ${int(s.n)} names${s.n_top100 ? ` · ${int(s.n_top100)} in top 100` : ''}${arr(s.top).length ? ` · ${arr(s.top).map((x) => (S.recs.has(x) ? `<button type="button" class="tk tk--sm" data-open="${esc(x)}">${esc(x)}</button>` : esc(x))).join(' ')}` : ''}</span>`,
  })), maxP * 1.1, { base: S.base }) : empty('No sector breakdown in this feed.');
  root.innerHTML = `${tiles}<div class="rec-grid rec-block reveal"><div><h3 class="rec-sub">Sector heat</h3><p class="note">Average dump odds by sector (tick = the base rate). Sectors with fewer than five names are left out.</p>${bars}</div></div>`;
}

/* ── catalyst calendar ─────────────────────────────────────────────────── */
function renderCalendar() {
  const root = $('#calendar-root');
  if (!root) return;
  const c = obj(S.today && S.today.calendar);
  const earn = arr(c.earnings);
  const locks = arr(c.lockups);
  if (!S.today || (!earn.length && !locks.length && !S.today.calendar)) { root.innerHTML = empty('No calendar in this feed yet.'); return; }
  const tk = (s) => (S.recs.has(s) ? `<button type="button" class="tk" data-open="${esc(s)}">${esc(s)}</button>` : esc(s));
  const TIME = { 'time-pre-market': 'before the open', 'pre-market': 'before the open', 'time-after-hours': 'after the close', 'after-hours': 'after the close', 'time-not-supplied': 'time n/a', 'not-supplied': 'time n/a' };
  const byDay = {};
  earn.forEach((e) => { (byDay[e.date || '?'] = byDay[e.date || '?'] || []).push(e); });
  const earnHTML = earn.length
    ? `<div class="table-scroll"><table class="mtable"><caption class="sr-only">Earnings from names in the universe, next five sessions</caption><thead><tr><th scope="col">Ticker</th><th scope="col">When</th><th scope="col">EPS est.</th><th scope="col">Dump odds</th></tr></thead><tbody>${Object.keys(byDay).sort().map((d) => `<tr class="grp"><th scope="rowgroup" colspan="4">${esc(fmtDay(d))}</th></tr>${byDay[d].map((e) => `<tr><th scope="row">${tk(e.symbol)} <span class="nm">${txt(e.name)}</span></th><td>${esc(TIME[e.time] || humanize(e.time || '') || DASH)}</td><td>${esc(e.eps_forecast || DASH)}</td><td>${esc(pct(e.prob_dump))}</td></tr>`).join('')}`).join('')}</tbody></table></div>`
    : empty('No universe names report in the next five sessions (or the calendar did not load).');
  const lockHTML = locks.length
    ? `<div class="table-scroll"><table class="mtable"><caption class="sr-only">IPO lock-up expiries around now</caption><thead><tr><th scope="col">Ticker</th><th scope="col">IPO</th><th scope="col">Lock-up ends</th><th scope="col">Days</th><th scope="col">Price vs IPO</th><th scope="col">Dump odds</th></tr></thead><tbody>${locks.map((l) => `<tr><th scope="row">${tk(l.symbol)} <span class="nm">${txt(l.name)}</span></th><td>${esc(fmtDay(l.ipo_date, { weekday: false, year: true }))} · ${esc(price(l.ipo_price))}</td><td>${esc(fmtDay(l.lockup_date, { weekday: false }))}</td><td class="${isNum(l.days_to) && l.days_to >= 0 && l.days_to <= 5 ? 'red' : ''}">${esc(isNum(l.days_to) ? (l.days_to < 0 ? `${-l.days_to} ago` : `in ${l.days_to}`) : DASH)}</td><td>${esc(pct(l.vs_ipo, 0, true))}</td><td>${esc(pct(l.prob_dump))}</td></tr>`).join('')}</tbody></table></div><p class="note" style="margin-top:8px">Lock-up dates assume the standard 180 days after pricing; the real date is in each prospectus. Insiders are free to sell after it.${lockupEvidence()}</p>`
    : empty('No IPO lock-ups expire around now among recent listings.');
  root.innerHTML = `<div class="rec-grid rec-block reveal"><div><h3 class="rec-sub">Earnings · next five sessions</h3>${earnHTML}</div><div><h3 class="rec-sub">IPO lock-up expiries</h3>${lockHTML}</div></div>`;
}

/** What the Evidence Lab actually measured around day ~180 — never more. */
function lockupEvidence() {
  const st = arr(obj(S.evidence).studies).find((x) => x && x.id === 'lockup_180');
  if (!st || !isNum(st.pct_dump) || !isNum(st.ref_pct_dump)) return '';
  return ` In this data, names in the day-170–190 window fell 5%+ open→close ${pct(st.pct_dump, 1)} of the time vs ${pct(st.ref_pct_dump, 1)} for comparable names (${liftTxt(st.lift_dump)}, n = ${int(st.n)})${isNum(st.lift_dump) && st.lift_dump < 1.2 ? ' — not a meaningful edge on its own' : ''}.`;
}

/* ── look up any ticker (docs/data/universe.json) ─────────────────────── */
const LK_FILTERS = [
  { id: 'short', label: 'Borrowable', test: (r) => r.borrow_status === 'ETB' || r.borrow_status === 'HTB' },
  { id: 'nossr', label: 'No Rule 201', test: (r) => !r.ssr },
  { id: 'sub1', label: 'Under $1', test: (r) => isNum(r.price) && r.price < 1 },
  { id: 'board', label: 'On the board', test: (r) => isNum(r.board_rank) },
  { id: 'fits500', label: 'Takes $500K', test: (r) => isNum(r.capacity) && r.capacity >= 5e5 },
];
const LK_COLS = [
  ['symbol', 'Ticker', 1], ['price', 'Price', -1], ['market_cap', 'Mkt cap', -1], ['prob', 'Dump odds', -1],
  ['prob_squeeze', 'Squeeze odds', -1], ['prob_swing', 'Swing odds', -1], ['skew', 'Skew', -1],
  ['fee_rate', 'Borrow fee', 1], ['squeeze_danger', 'Sq. danger', 1], ['capacity', 'Max size', -1],
];

async function loadUniverse() {
  if (S.uni.status !== 'idle') return;
  S.uni.status = 'loading';
  drawLookup();
  const u = await getJSON('universe.json');
  if (!u || !Array.isArray(u.rows) || !Array.isArray(u.columns)) {
    S.uni.status = 'error';
  } else {
    const cols = u.columns;
    S.uni.rows = u.rows.map((r) => Object.fromEntries(cols.map((c, i) => [c, r[i]])));
    S.uni.rows.forEach((r) => { r.prob = r.prob_dump; S.uni.bySym.set(r.symbol, r); });
    S.uni.asof = u.asof;
    S.uni.session = u.session_date;
    S.uni.status = 'ready';
  }
  drawLookup();
}

function renderLookup() {
  const root = $('#lookup-root');
  if (!root) return;
  const chips = LK_FILTERS.map((f) => `<button type="button" class="fchip" data-lkfilter="${f.id}" aria-pressed="${S.look.filters.has(f.id)}">${esc(f.label)}</button>`).join('');
  root.innerHTML = `
    <div class="board-tools">
      <label class="lk-search"><span class="sr-only">Search by ticker or company</span><input id="lk-q" type="search" placeholder="Type a ticker or company" autocomplete="off" autocapitalize="characters" spellcheck="false" value="${esc(S.look.q)}"></label>
      <div class="filters" role="group" aria-label="Filter the lookup">${chips}</div>
      <p class="board-count" id="lk-count" aria-live="polite"></p>
    </div>
    <div id="lk-card"></div>
    <div class="table-scroll"><table class="mtable lk-table" id="lk-table"><caption class="sr-only">Every scored name today. Select a ticker to open it.</caption><thead></thead><tbody></tbody></table></div>
    <div class="lk-pager" id="lk-pager"></div>`;
  const q = $('#lk-q');
  q.addEventListener('focus', loadUniverse, { once: true });
  q.addEventListener('input', () => { S.look.q = q.value; S.look.page = 0; drawLookup(); });
  q.addEventListener('keydown', (e) => {
    if (e.key !== 'Enter') return;
    const hit = S.uni.bySym.get(q.value.trim().toUpperCase());
    if (hit) showLookupCard(hit.symbol);
  });
  root.addEventListener('click', (e) => {
    const f = e.target.closest('[data-lkfilter]');
    if (f) {
      const id = f.dataset.lkfilter;
      if (S.look.filters.has(id)) S.look.filters.delete(id); else S.look.filters.add(id);
      f.setAttribute('aria-pressed', String(S.look.filters.has(id)));
      S.look.page = 0; drawLookup(); return;
    }
    const s = e.target.closest('[data-lksort]');
    if (s) {
      const k = s.dataset.lksort;
      const def = (LK_COLS.find((c) => c[0] === k) || [0, 0, -1])[2];
      S.look.dir = S.look.sort === k ? -S.look.dir : def;
      S.look.sort = k; S.look.page = 0; drawLookup(); return;
    }
    const pg = e.target.closest('[data-lkpage]');
    if (pg) { S.look.page = Math.max(0, S.look.page + Number(pg.dataset.lkpage)); drawLookup(); return; }
    const row = e.target.closest('[data-lksym]');
    if (row && !e.target.closest('[data-open]')) showLookupCard(row.dataset.lksym);
  });
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver((es) => { if (es.some((x) => x.isIntersecting)) { io.disconnect(); loadUniverse(); } }, { rootMargin: '400px' });
    io.observe(root);
  } else loadUniverse();
  drawLookup();
}

function lookupRows() {
  const q = S.look.q.trim().toLowerCase();
  const tests = LK_FILTERS.filter((f) => S.look.filters.has(f.id));
  let rows = S.uni.rows.filter((r) => tests.every((f) => f.test(r)));
  if (q) {
    rows = rows.filter((r) => String(r.symbol).toLowerCase().startsWith(q) || String(r.name || '').toLowerCase().includes(q));
    rows.sort((a, b) => (String(a.symbol).toLowerCase() === q ? -1 : 0) - (String(b.symbol).toLowerCase() === q ? -1 : 0));
  }
  const k = S.look.sort;
  const d = S.look.dir;
  if (!q) {
    rows = rows.slice().sort((a, b) => {
      const va = a[k];
      const vb = b[k];
      if (va == null && vb == null) return 0;
      if (va == null) return 1;
      if (vb == null) return -1;
      return (typeof va === 'string' ? va.localeCompare(vb) : va - vb) * d;
    });
  }
  return rows;
}

function drawLookup() {
  const table = $('#lk-table');
  const cnt = $('#lk-count');
  const pager = $('#lk-pager');
  if (!table) return;
  if (S.uni.status !== 'ready') {
    setHTML($('tbody', table), `<tr class="board-empty"><td colspan="${LK_COLS.length + 1}">${S.uni.status === 'error' ? `The full-universe file could not be loaded (${esc(S.errors['universe.json'] || 'unknown error')}).` : 'Loading every scored name…'}</td></tr>`);
    return;
  }
  const th = LK_COLS.map(([k, label]) => {
    const active = S.look.sort === k;
    return `<th scope="col"${active ? ` aria-sort="${S.look.dir > 0 ? 'ascending' : 'descending'}"` : ''}><button type="button" data-lksort="${k}">${esc(label)}<span class="dir" aria-hidden="true">${active ? (S.look.dir > 0 ? '↑' : '↓') : ''}</span></button></th>`;
  }).join('');
  setHTML($('thead', table), `<tr>${th}<th scope="col">30 sessions</th></tr>`);
  const rows = lookupRows();
  const pages = Math.max(1, Math.ceil(rows.length / LOOKUP_PAGE));
  S.look.page = Math.min(S.look.page, pages - 1);
  const slice = rows.slice(S.look.page * LOOKUP_PAGE, (S.look.page + 1) * LOOKUP_PAGE);
  setHTML($('tbody', table), slice.length ? slice.map((r) => {
    const sym = esc(r.symbol);
    const tk = S.recs.has(r.symbol) ? `<button type="button" class="tk" data-open="${sym}">${sym}</button>` : `<button type="button" class="tk tk--quiet">${sym}</button>`;
    return `<tr data-lksym="${sym}"><th scope="row">${tk}<span class="nm">${txt(r.name)}</span>${r.ssr ? '<span class="chip chip--red">SSR</span>' : ''}</th>
      <td>${esc(price(r.price))}</td><td>${esc(money(r.market_cap))}</td><td class="${r.board_rank ? 'red' : ''}">${esc(fmtProb(r))}</td>
      <td>${esc(pct(r.prob_squeeze))}</td><td>${esc(pct(r.prob_swing))}</td><td>${esc(isNum(r.skew) ? pct(r.skew) : DASH)}</td>
      <td>${esc(isNum(r.fee_rate) ? `${pctUnits(r.fee_rate, 0)}` : (r.borrow_status === 'NONE' ? 'none' : DASH))}</td><td>${esc(isNum(r.squeeze_danger) ? r.squeeze_danger : DASH)}</td>
      <td>${esc(isNum(r.capacity) ? money(r.capacity) : DASH)}</td>
      <td>${sparkCloses(r.spark)}</td></tr>`;
  }).join('') : `<tr class="board-empty"><td colspan="${LK_COLS.length + 1}">No scored name matches “${esc(S.look.q)}”. Names outside the small/micro-cap universe (or that did not trade last session) are not scored.</td></tr>`);
  if (cnt) cnt.textContent = `${int(rows.length)} of ${int(S.uni.rows.length)} names · as of ${S.uni.asof ? fmtStamp(S.uni.asof) : DASH}`;
  if (pager) {
    pager.innerHTML = pages > 1
      ? `<button type="button" class="btn btn--quiet" data-lkpage="-1"${S.look.page === 0 ? ' disabled' : ''}>Previous</button><span class="mono">Page ${S.look.page + 1} of ${pages}</span><button type="button" class="btn btn--quiet" data-lkpage="1"${S.look.page >= pages - 1 ? ' disabled' : ''}>Next</button>`
      : '';
  }
}

function showLookupCard(sym) {
  if (S.recs.has(sym)) { openDossier(sym, { opener: document.activeElement }); return; }
  const r = S.uni.bySym.get(sym);
  const el = $('#lk-card');
  if (!el || !r) return;
  const links = fallbackLinks(sym);
  el.innerHTML = `<article class="card lk-card">
    <div class="card__top"><div><p class="card__sym">${esc(sym)}</p><p class="card__name">${txt([r.name, r.sector, r.country].filter(Boolean).join(' · '))}</p></div>
      <span class="eyebrow">${isNum(r.board_rank) ? `Board #${esc(r.board_rank)}` : 'Not on today\'s boards'}</span></div>
    <dl class="tiles">
      ${stat('Dump odds', `<span class="red">${esc(fmtProb(r))}</span>`, esc(isNum(S.base) ? `base ${pct(S.base, 1)}${isNum(r.score) ? ` · higher than ${r.score}% of names` : ''}` : ''))}
      ${stat('Squeeze odds', esc(pct(r.prob_squeeze)), 'P(+20% above the open)')}
      ${stat('Swing odds', esc(pct(r.prob_swing)), '15%+ lower five sessions out')}
      ${stat('Borrow', esc(r.borrow_status || DASH), esc(isNum(r.fee_rate) ? `${pctUnits(r.fee_rate, 1)}/yr · ${compact(r.available)} sh` : 'IBKR'))}
    </dl>
    <div class="lk-card__row">${sparkCloses(r.spark, { w: 220, h: 44 })}<span class="mono">${esc(price(r.price))} · ${esc(money(r.market_cap))}</span></div>
    ${arr(r.flags).length ? flagChips(r.flags) : ''}
    <p class="note" style="margin-top:16px">A compact card: full dossiers (filings, news, borrow history, dilution) are built for the board, swing board, squeeze zone and lookalikes. ${r.ssr ? 'Rule 201 short-sale restriction likely in effect today. ' : ''}</p>
    <div class="links">${Object.entries(links).map(([k, u]) => extLink(u, k)).join('')}</div>
  </article>`;
  el.scrollIntoView({ block: 'nearest', behavior: prefersReducedMotion() ? 'auto' : 'smooth' });
}

/* ── dossier add-ons (§14.3) ───────────────────────────────────────────── */
function dilutionHTML(d) {
  if (!d) return '';
  const lo = obj(d.last_offering);
  const rows = [
    ['Shares outstanding', esc(compact(d.shares_now)), d.shares_asof ? `SEC, ${fmtDay(d.shares_asof, { weekday: false, year: true })}` : ''],
    ['Change in a year', esc(isNum(d.shares_growth_1y) ? `${fixed(d.shares_growth_1y, 1)}×` : DASH), isNum(d.shares_1y_ago) ? `from ${compact(d.shares_1y_ago)}` : ''],
    ['Cash', esc(money(d.cash)), d.cash_date ? fmtDay(d.cash_date, { weekday: false, year: true }) : ''],
    ['Quarterly burn', esc(money(d.quarterly_burn)), 'operating cash flow'],
    ['Runway', esc(isNum(d.runway_q) ? `${fixed(d.runway_q, 1)} quarters` : DASH), isNum(d.runway_q) && d.runway_q < 2 ? 'short — a raise is likely' : ''],
  ];
  if (lo.date) {
    rows.push(['Last offering', esc(`${humanize(lo.type || 'offering')} · ${lo.form || ''}`), fmtDay(lo.date, { weekday: false, year: true })]);
    if (isNum(lo.price)) rows.push(['Offering price', esc(price(lo.price)), isNum(lo.shares) ? `${compact(lo.shares)} shares` : '']);
    if (isNum(lo.gross)) rows.push(['Gross proceeds', esc(money(lo.gross))]);
  }
  if (isNum(d.atm_capacity)) rows.push(['At-the-market program', esc(`up to ${money(d.atm_capacity)}`), 'shares can be sold into the market at any time']);
  const w = obj(d.warrants);
  if (isNum(w.shares)) rows.push(['Warrants', esc(`${compact(w.shares)} sh`), isNum(w.exercise_price) ? `exercise ${price(w.exercise_price)}` : '']);
  const src = arr(d.sources).filter(safeUrl).slice(0, 3).map((u, i) => extLink(u, `Filing ${i + 1} ↗`)).join(' ');
  return kv(rows) + (src ? `<p class="note" style="margin-top:8px">${src}</p>` : '');
}

function insiderHTML(ins) {
  if (!ins) return '';
  if (ins.fpi) return '<p class="note">Foreign private issuers don\'t file Form 4, so insider sales aren\'t disclosed this way. Form 144 notices still appear in the filings list when filed.</p>';
  const tr = arr(ins.trades).slice(0, 8);
  return kv([
    ['Open-market sales', esc(int(ins.n_sales)), isNum(ins.value_sold) ? `${money(ins.value_sold)} sold` : ''],
    ['Open-market buys', esc(int(ins.n_buys)), isNum(ins.value_bought) ? `${money(ins.value_bought)} bought` : ''],
    ['Form 144 notices', esc(int(ins.n_144)), 'intent to sell restricted stock'],
  ]) + (tr.length ? `<ul class="lst" style="margin-top:16px">${tr.map((x) => `<li><span class="meta">${esc(fmtDay(x.date, { weekday: false, year: true }))} · ${txt(x.name)}${x.title ? ` · ${esc(x.title)}` : ''}</span>${esc(x.code === 'P' ? 'Bought' : 'Sold')} ${esc(compact(x.shares))} sh${isNum(x.price) ? ` at ${esc(price(x.price))}` : ''}${safeUrl(x.url) ? ` ${extLink(x.url, '↗')}` : ''}</li>`).join('')}</ul>` : '');
}

function chatterHTML(c) {
  if (!c) return '';
  const tot = (c.bull || 0) + (c.bear || 0);
  return kv([
    ['Messages a day', esc(isNum(c.msgs_per_day) ? fixed(c.msgs_per_day, c.msgs_per_day < 10 ? 1 : 0) : DASH), 'Stocktwits, from the latest 30'],
    ['Bullish / bearish tags', esc(tot ? `${c.bull || 0} / ${c.bear || 0}` : DASH), tot ? `${pct((c.bear || 0) / tot)} bearish` : 'few tagged posts'],
    ['Watchers', esc(compact(c.watchers))],
  ]) + (safeUrl(c.url) ? `<p class="note" style="margin-top:8px">${extLink(c.url, 'Open the stream ↗')} · Chatter is crowd noise; spikes often accompany pumps.</p>` : '');
}

function historyHTML(p) {
  const ph = arr(p.prob_history);
  const bh = arr(p.borrow_history);
  const bits = [];
  if (ph.length >= 2) bits.push(`<div class="hist-row"><span class="eyebrow">Dump odds, last ${ph.length} sessions</span>${miniLine(ph, { label: `${p.symbol} dump odds history` })}<span class="mono">${esc(pct(ph[0][1]))} → ${esc(pct(ph[ph.length - 1][1]))}</span></div>`);
  if (bh.length >= 2) {
    bits.push(`<div class="hist-row"><span class="eyebrow">Borrow fee</span>${miniLine(bh.map((r) => [r[0], r[1]]), { label: `${p.symbol} borrow fee history` })}<span class="mono">${esc(isNum(bh[0][1]) ? pctUnits(bh[0][1], 0) : DASH)} → ${esc(isNum(bh[bh.length - 1][1]) ? pctUnits(bh[bh.length - 1][1], 0) : DASH)}</span></div>`);
    bits.push(`<div class="hist-row"><span class="eyebrow">Shares to borrow</span>${miniLine(bh.map((r) => [r[0], r[2]]), { label: `${p.symbol} lendable shares history` })}<span class="mono">${esc(compact(bh[0][2]))} → ${esc(compact(bh[bh.length - 1][2]))}</span></div>`);
  }
  return bits.join('');
}

/* ── trade size (§ size) ───────────────────────────────────────────────── */
const SIZE_KEY = 'gravity:size:v2';
const SIZE_OPTS = [10000, 30000, 50000, 100000, 500000, 1000000];
function loadSize() {
  try { const v = Number(localStorage.getItem(SIZE_KEY)); if (SIZE_OPTS.includes(v)) return v; } catch { /* storage blocked */ }
  return 30000;
}
function saveSize(v) { try { localStorage.setItem(SIZE_KEY, String(v)); } catch { /* storage blocked */ } }
const sizeLabel = (v) => (v >= 1e6 ? `$${v / 1e6}M` : `$${Math.round(v / 1e3)}K`);
/** A short's result after costs in words: net = −move − cost, so a negative net is the SHORT's loss (never a stock's fall). */
const shortPL = (v) => (!isNum(v) ? DASH : Math.abs(v) < 0.0005 ? 'roughly broke even' : `${v < 0 ? 'lost' : 'made'} ${pct(Math.abs(v), 1)}`);

/** Estimated round-trip cost at the selected size, or null. */
function costAt(p, size = S.size) {
  const c = obj(obj(p && p.size).costs)[String(size)];
  if (isNum(c)) return c;
  const f = costFn(p);                  // older feeds lack this size: same square-root law as capacity.py
  return f ? f(size) : null;
}
function fitsSize(p, size = S.size) {
  const cap = obj(p && p.size).capacity;
  return isNum(cap) && cap >= size;
}
const LIMIT_TXT = { volume: '5% of expected volume', impact: '0.5% estimated impact', borrow: 'IBKR lendable shares' };
/** Whose historical average move a breakeven was solved against (capacity.size_block move_basis). */
const moveWho = (b) => (b === '#1' ? "the historical #1's" : b === 'the classic pick' ? "the classic pick's historical" : typeof b === 'string' && b.startsWith('the ONE') ? `${b.replace('the ONE', "the ONE's")} historical` : "a historical top-10 pick's");

function sizeCell(p) {
  const sz = obj(p.size);
  if (!isNum(sz.capacity)) return `<span class="muted">${DASH}</span>`;
  const c = costAt(p);
  const fits = fitsSize(p);
  const be = sz.breakeven;
  const tooBig = isNum(be) && S.size > be;
  return `<span class="${!fits || tooBig ? 'red' : ''}" title="${esc(`Estimated round-trip cost at ${sizeLabel(S.size)}: impact on both legs + spread`)}">${esc(pct(c, 1))}</span><small class="sz-cap">max ${esc(money(sz.capacity))}</small>`;
}

function sizeLine(p) {
  const sz = obj(p.size);
  if (!isNum(sz.capacity)) return '';
  const be = isNum(sz.breakeven) ? (sz.breakeven >= 1e4 ? money(sz.breakeven) : 'under $10K') : null;
  return `<p class="hero-sub__line"><span class="eyebrow">Size</span>Absorbs about <b>${esc(money(sz.capacity))}</b> before moving the price (limit: ${esc(LIMIT_TXT[sz.limit] || sz.limit || DASH)})${be ? ` · breakeven ≈ <b>${esc(be)}</b> — above that, estimated costs exceed ${moveWho(sz.move_basis)} average move` : ''} · ${p.one
    ? [100000, 500000, 1000000].map((q) => `${esc(sizeLabel(q))}: <b>${esc(pct(costAt(p, q), 1))}</b>${isNum(sz.capacity) && q > sz.capacity ? ' <span class="muted">(over capacity)</span>' : ''}`).join(' · ') + ' round-trip'
    : `at ${esc(sizeLabel(S.size))}: <b>${esc(pct(costAt(p), 1))}</b> round-trip`}</p>`;
}

function sizeDossier(p) {
  const sz = obj(p.size);
  if (!isNum(sz.capacity)) return '';
  const rows = SIZE_OPTS.map((q) => {
    const c = obj(sz.costs)[String(q)];
    const part = obj(sz.participation)[String(q)];
    const ok = isNum(sz.capacity) && q <= sz.capacity;
    const be = isNum(sz.breakeven) && q <= sz.breakeven;
    return `<tr${q === S.size ? ' class="hot"' : ''}><th scope="row">${esc(sizeLabel(q))}</th><td>${esc(pct(c, 1))}</td><td>${esc(isNum(part) ? pct(part, part < 0.1 ? 1 : 0) : DASH)}</td><td class="${ok ? '' : 'red'}">${ok ? 'Yes' : 'No'}</td><td class="${be ? '' : 'red'}">${isNum(sz.breakeven) ? (be ? 'Yes' : 'No') : DASH}</td></tr>`;
  }).join('');
  return kv([
    ['Max size without moving the price', esc(money(sz.capacity)), `limit: ${LIMIT_TXT[sz.limit] || sz.limit || DASH}`],
    ['Expected session $ volume', esc(money(sz.exp_dvol)), 'conservative estimate'],
    ['IBKR lendable value', esc(isNum(sz.cap_borrow) ? money(sz.cap_borrow) : DASH)],
    ['Spread used in costs', esc(isNum(sz.spread) ? pct(sz.spread, 2) : DASH),
      sz.spread_source === 'quoted' ? 'median real bid/ask quote recorded by the live tape, recent sessions'
        : (sz.spread_source === 'band cap' || sz.spread_estimated === false) ? 'estimator could not read a spread — the cap for this liquidity tier (6% under $250K/day, 3% under $1M; 1.45% under $5M, 0.9% under $20M, 0.55% above, from real mid-session quotes). Spreads in the first minutes after the open run about 3× wider; the backtest prices are the official open and close (the auction prices), which on-open / on-close orders trade at'
        : 'close-high-low (Abdi–Ranaldo) estimate over 20 sessions, kept between one tick and the liquidity-tier cap'],
    ['Breakeven size', esc(isNum(sz.breakeven) ? money(sz.breakeven) : DASH), isNum(sz.avg_move) ? `where costs reach ${moveWho(sz.move_basis)} ${pct(sz.avg_move, 1)} average move — a point estimate with wide uncertainty` : ''],
  ]) + `<div class="table-scroll" style="margin-top:16px"><table class="mtable"><caption class="sr-only">Estimated cost by position size</caption><thead><tr><th scope="col">Size</th><th scope="col">Round-trip cost</th><th scope="col">Share of volume</th><th scope="col">Within capacity</th><th scope="col">Below breakeven</th></tr></thead><tbody>${rows}</tbody></table></div><p class="note" style="margin-top:8px">Square-root impact model (Y = 0.7 × daily volatility × √(size ÷ volume)) on both legs plus one spread. Planning estimates — real costs depend on how the order is worked.</p>`;
}

/* ── size lab (docs/data/size_research.json) ───────────────────────────── */
/* ── "Spread it" planner: split a total across today's eligible picks, each
   kept within its own capacity and breakeven (water-filling). Cost per name
   follows the same square-root law as gravity/capacity.py: cost(q) = spread +
   k·√q, with k backed out of the published $10K cost. */
const PLAN_KEY = 'gravity:plan:v1';
const PLAN_TOTALS = [10000, 25000, 50000, 100000, 250000, 500000, 1000000];
const PLAN_K = [1, 3, 5, 10];
function loadPlan() {
  try { const v = JSON.parse(localStorage.getItem(PLAN_KEY) || '{}'); return { total: PLAN_TOTALS.includes(v.total) ? v.total : 50000, k: PLAN_K.includes(v.k) ? v.k : 5 }; } catch { return { total: 50000, k: 5 }; }
}
function savePlan(v) { try { localStorage.setItem(PLAN_KEY, JSON.stringify(v)); } catch { /* storage blocked */ } }
function costFn(p) {
  const sz = obj(p && p.size);
  const c10 = obj(sz.costs)['10000'];
  if (!isNum(c10) || !isNum(sz.spread)) return null;
  const spr = Math.max(sz.spread, 0.001);
  const k = Math.max(c10 - spr, 0) / Math.sqrt(10000);
  return (q) => spr + k * Math.sqrt(Math.max(q, 0));
}
function waterfill(total, caps) {
  const alloc = caps.map(() => 0);
  let rem = total;
  let open = caps.map((c, i) => i).filter((i) => caps[i] > 0);
  while (rem > 1 && open.length) {
    const share = rem / open.length;
    const next = [];
    open.forEach((i) => { const add = Math.min(caps[i] - alloc[i], share); alloc[i] += add; rem -= add; if (caps[i] - alloc[i] > 1e-6) next.push(i); });
    if (next.length === open.length) break;
    open = next;
  }
  return { alloc, rem: Math.max(rem, 0) };
}
function planBasket(board, total, k) {
  const picks = arr(board).filter((p) => p.publishable && isNum(obj(p.size).capacity)).slice(0, k);
  const lims = picks.map((p) => { const sz = obj(p.size); const be = isNum(sz.breakeven) ? sz.breakeven : Infinity; return { lim: Math.min(sz.capacity, be), why: be < sz.capacity ? 'breakeven' : 'capacity' }; });
  const caps = lims.map((x) => (x.lim >= 1000 ? x.lim : 0));
  const { alloc, rem } = waterfill(total, caps);
  const rows = picks.map((p, i) => { const f = costFn(p); const q = alloc[i]; return { p, q, cap: caps[i], why: lims[i].why, cost: q > 0 && f ? f(q) : null }; });
  const dep = rows.reduce((a, r) => a + r.q, 0);
  const wcost = dep > 0 ? rows.reduce((a, r) => a + (isNum(r.cost) ? r.cost * r.q : 0), 0) / dep : null;
  return { rows, dep, rem, wcost };
}
function renderPlanner() {
  const el = $('#planner');
  if (!el || !S.today) return;
  const pl = S.plan || (S.plan = loadPlan());
  const b = planBasket(S.today.board, pl.total, pl.k);
  const opt = (vals, cur, lab) => vals.map((v) => `<option value="${v}"${v === cur ? ' selected' : ''}>${esc(lab(v))}</option>`).join('');
  const bkAll = obj(obj(S.sizeLab).basket);
  const mu = obj(obj(S.today).top).model_used === 'm1' ? 'm1' : 'm0';
  const bk = obj(bkAll[mu] || (mu === 'm1' ? bkAll : null));
  const hist = obj(bk[`top${pl.k}`]);
  const liqBoard = obj(obj(S.today).model).board_ranker === 'liq';
  const modelName = liqBoard ? `the previous dump-odds board (any liquidity) — not today's ${sizeLabel(BOARD_MIN())} board, whose own record is in the table above`
    : mu === 'm1' ? 'the morning model' : 'the close-only model (today\'s board)';
  const histLine = isNum(obj(hist.confirm).net_per_dollar)
    ? `<p class="note">History for a similar rule with ${modelName} (top ${pl.k} eligible names each day, each capped at its capacity up to $50K, walk-forward): net after each name's estimated cost ${esc(pct(obj(hist.dev).net_per_dollar, 2, true))} per dollar deployed in development, ${esc(pct(hist.confirm.net_per_dollar, 2, true))} in confirmation; ${esc(pct(obj(hist.confirm).day_win, 0))} of confirmation days made money. History, not a promise.</p>` : '';
  const rows = b.rows.map((r, i) => `<tr${i === 0 ? ' class="hot"' : ''}><th scope="row"><a href="#/${encodeURIComponent(r.p.symbol)}" data-open="${esc(r.p.symbol)}">${esc(r.p.symbol)}</a> <span class="nm">#${esc(r.p.rank)}</span></th><td>${r.cap > 0 ? esc(money(r.q)) : `<span class="muted">${r.why === 'breakeven' ? 'cost > avg move' : 'too thin'}</span>`}</td><td>${r.cap > 0 ? `${esc(money(r.cap))} <span class="nm">${esc(r.why)}</span>` : '&lt; $1K'}</td><td>${r.q > 0 ? esc(pct(r.cost, 1)) : DASH}</td><td>${esc(fmtProb(r.p))}</td></tr>`).join('');
  el.innerHTML = `<div class="rec-block"><h3 class="rec-sub">Spread it</h3>
    <p class="note">More money without moving prices means more names, not a bigger position: each name below is capped at the smaller of its capacity and its breakeven size. Only names that pass the published rule (no short-sale restriction, ≥ $300K a day) are used.</p>
    <div class="plan-ctl"><label>Total <select id="plan-total">${opt(PLAN_TOTALS, pl.total, sizeLabel)}</select></label>
      <label>Across <select id="plan-k">${opt(PLAN_K, pl.k, (v) => (v === 1 ? 'the #1 only' : `top ${v} eligible`))}</select></label></div>
    ${b.rows.length ? `<div class="table-scroll"><table class="mtable"><thead><tr><th scope="col">Name</th><th scope="col">Size</th><th scope="col">Max</th><th scope="col">Est. cost</th><th scope="col">Dump odds</th></tr></thead><tbody>${rows}</tbody></table></div>
    <dl class="tiles">${stat('Deployed', esc(money(b.dep)), esc(`of ${sizeLabel(pl.total)}`))}${stat('Left over', esc(money(b.rem)), b.rem > 1 ? 'no room left without moving prices or passing breakeven' : 'all placed')}${stat('Avg est. cost', esc(isNum(b.wcost) ? pct(b.wcost, 1) : DASH), 'round trip, size-weighted')}</dl>` : empty('No eligible names with a capacity estimate today.')}
    ${histLine}</div>`;
  const on = (id, key) => { const x = $(id); if (x) x.addEventListener('change', () => { pl[key] = Number(x.value); savePlan(pl); renderPlanner(); }); };
  on('#plan-total', 'total'); on('#plan-k', 'k');
}

function morningBlock(mo) {
  if (!mo || !arr(mo.rows).length) return '';
  const dc = (o, f) => `${esc(f(obj(o).dev))} <span class="muted">/</span> ${esc(f(obj(o).confirm))}`;
  const sp = (v) => pct(v, 1, true);
  const rows = arr(mo.rows).map((r) => `<tr${r.key === mo.chosen ? ' class="hot"' : ''}><th scope="row">${esc(r.label)}${r.key === mo.chosen ? ` <span class="nm">${obj(obj(S.today).model).board_ranker === 'liq' ? 'live dump odds' : 'now live'}</span>` : ''}</th><td>${dc(r.hit, (v) => pct(v, 0))}</td><td>${dc(r.mean_oc, sp)}</td><td>${dc(r.squeeze, (v) => pct(v, 0))}</td><td>${dc(r.net10k, sp)}</td><td>${dc(r.net50k, sp)}</td><td>${dc(r.auc, (v) => fixed(v, 3))}</td></tr>`).join('');
  const t = obj(mo.timing);
  const tl = (k) => obj(obj(t.confirm)[k]);
  const tRows = ['open→close', 'open→10:30', 'open→12:30', '10:30→close', 'open→close | up at 10:30', '10:30→close | up at 10:30', 'open→close | down at 10:30', '10:30→close | down at 10:30']
    .filter((k) => obj(t.dev)[k] || obj(t.confirm)[k])
    .map((k) => `<tr><th scope="row">Short ${esc(k.replace(' | ', ', if '))}</th><td>${dc({ dev: obj(obj(t.dev)[k]).mean, confirm: tl(k).mean }, sp)}</td><td>${dc({ dev: obj(obj(t.dev)[k]).win, confirm: tl(k).win }, (v) => pct(v, 0))}</td><td>${dc({ dev: obj(obj(t.dev)[k]).n, confirm: tl(k).n }, (v) => int(v))}</td></tr>`).join('');
  const cov = obj(mo.coverage);
  const at = mo.round === 10 ? 'the 7:20 CT run' : 'the 9:05 ET run';
  return `<div class="rec-block reveal"><h3 class="rec-sub">The morning #1: what is actually knowable when ${esc(at)} scores it</h3>
    <p class="note">The morning model used to be trained on the official 9:30 opening gap, which an early run cannot know; live it was fed the pre-market price instead (the two agree only loosely${isNum(cov.corr_gap_ext_vs_open) ? `: correlation ${esc(fixed(cov.corr_gap_ext_vs_open, 2))}` : ''}). Every model below except the old live one is trained and tested only on what its run can see. Published #1 each day under the dump-odds rule (any liquidity — since round 11 these models supply the dump odds on each card, while the $30K board above has its own ranker), development / confirmation; net uses each pick's estimated cost (impact + spread) at that size.</p>
    <div class="table-scroll"><table class="mtable"><thead><tr><th scope="col">Morning model</th><th scope="col">#1 dumped</th><th scope="col">#1 avg open→close</th><th scope="col">Spiked +20%</th><th scope="col">Net $10K</th><th scope="col">Net $50K</th><th scope="col">AUC</th></tr></thead><tbody>${rows}</tbody></table></div></div>
    ${tRows ? `<div class="rec-block reveal"><h3 class="rec-sub">When to get in and out</h3><p class="note">Short return of the published #1 from hourly bars (positive = the price fell), development / confirmation. Before costs. Conditional rows split days by where the price stood at 10:30 versus the open.${mo.round === 10 ? ' Studied on the picks of the 9:00 ET extended-hours model (round 9).' : ''}</p>
    <div class="table-scroll"><table class="mtable"><thead><tr><th scope="col">Trade</th><th scope="col">Avg short return</th><th scope="col">Share of days it paid</th><th scope="col">Days</th></tr></thead><tbody>${tRows}</tbody></table></div></div>` : ''}`;
}

/** Round 13: how the ONE (the main-page pick) was chosen. */
function oneBlock(b) {
  if (!b || !arr(b.rows).length) return '';
  const dc = (o, f) => `${esc(f(obj(o).dev))} <span class="muted">/</span> ${esc(f(obj(o).confirm))}`;
  const sp = (v) => pct(v, 1, true);
  const pc = (v) => pct(v, 0);
  const rows = arr(b.rows).map((r) => `<tr${r.key === b.adopted ? ' class="hot"' : ''}><th scope="row">${esc(r.label)}${r.key === b.adopted ? ' <span class="nm">live</span>' : ''}</th><td>${dc(r.hit, pc)}</td><td>${dc(r.big10, pc)}</td><td>${dc(r.mean_oc, sp)}</td><td>${dc(r.net100k, sp)}</td></tr>`).join('');
  return `<div class="rec-block reveal"><h3 class="rec-sub">${esc(b.title || 'The ONE')}</h3><p class="note">${esc(b.note || '')}</p>
    <div class="table-scroll"><table class="mtable"><caption class="sr-only">Ways to pick the ONE, out of sample</caption><thead><tr><th scope="col">Method</th><th scope="col">#1 fell 5%+</th><th scope="col">#1 fell 10%+</th><th scope="col">Avg open→close</th><th scope="col">Net at $100K</th></tr></thead><tbody>${rows}</tbody></table></div>
    <ul class="notes verdict" style="margin-top:16px">${arr(b.verdict).map((v) => `<li>${esc(v)}</li>`).join('')}</ul></div>`;
}

/** Round 11: the $30K board vs the old board, both measured at $30K a name. */
function board30Block(b) {
  if (!b || !arr(b.rows).length) return '';
  const dc = (o, f) => `${esc(f(obj(o).dev))} <span class="muted">/</span> ${esc(f(obj(o).confirm))}`;
  const sp = (v) => pct(v, 1, true);
  const pc = (v) => pct(v, 0);
  const rows = arr(b.rows).map((r) => `<tr><th scope="row">${esc(r.band)}</th><td>${dc(r.old_hit, pc)}</td><td>${dc(r.old_net, sp)}</td><td>${dc(r.new_hit, pc)}</td><td>${dc(r.new_mean, sp)}</td><td>${dc(r.new_cost, (v) => pct(v, 1))}</td><td>${dc(r.new_net, sp)}</td><td>${dc(r.new_net_half, sp)}</td></tr>`).join('');
  return `<div class="rec-block reveal"><h3 class="rec-sub">${esc(b.title || 'The $30K board')}</h3><p class="note">${esc(b.note || '')}</p>
    <div class="table-scroll"><table class="mtable"><caption class="sr-only">Old board versus the $30K board, both at $30K a name</caption><thead><tr><th scope="col">Board ranks</th><th scope="col">Old board dumped</th><th scope="col">Old board net at $30K</th><th scope="col">$30K board dumped</th><th scope="col">Avg open→close</th><th scope="col">Est. cost at $30K</th><th scope="col">Net at $30K</th><th scope="col">Net if spreads are half</th></tr></thead><tbody>${rows}</tbody></table></div>
    <ul class="notes verdict" style="margin-top:16px">${arr(b.verdict).map((v) => `<li>${esc(v)}</li>`).join('')}</ul></div>`;
}

function renderSizeLab() {
  const root = $('#sizelab-root');
  if (!root) return;
  const r = S.sizeLab;
  if (!r) { root.innerHTML = empty('The size research file has not been published.'); return; }
  const dc = (o, f) => `${esc(f(obj(o).dev))} <span class="muted">/</span> ${esc(f(obj(o).confirm))}`;
  const sp = (v) => pct(v, 1, true);
  const intr = arr(r.intraday).map((t) => `<tr><th scope="row">${esc(t.tier)} <span class="nm">tested at ${esc(t.size_tested)}</span></th><td>${dc(t.names_per_day, (v) => int(v))}</td><td>${dc(t.base_dump, (v) => pct(v, 1))}</td><td>${dc(t.top1_hit, (v) => pct(v, 0))}</td><td>${dc(t.top1_mean_oc, sp)}</td><td>${dc(t.cost, (v) => pct(v, 1))}</td><td>${dc(t.net, sp)}</td><td>${dc(t.net_tight, sp)}</td></tr>`).join('');
  const md = obj(r.multi_day_20);
  const mdRows = ['$500K', '$1M'].map((t) => {
    const x = obj(md[t]);
    return `<tr><th scope="row">${esc(t)}</th><td>${dc(x.biased_net, sp)}</td><td>${dc(x.biased_tier, sp)}</td><td>${dc(x.pit_net, sp)}</td><td>${dc(x.pit_tier, sp)}</td><td>${dc(x.pit_t, (v) => fixed(v, 1))}</td><td>${dc(x.indep, (v) => int(v))}</td></tr>`;
  }).join('');
  const mp = obj(obj(r.main_pit).pit);
  const g = (k) => ({ dev: obj(mp.dev)[k], confirm: obj(mp.confirm)[k] });
  const ss = obj(S.today && S.today.size_summary);
  const today = isNum(ss.deployable) ? `<dl class="tiles reveal">
      ${stat('Deployable today', esc(money(ss.deployable)), esc(`across ${int(ss.names)} eligible name${ss.names === 1 ? '' : 's'} (no short-sale restriction, ≥ $300K/day), each within its capacity and breakeven`))}
      ${stat('#1 capacity', esc(money(ss.top_capacity)), 'before moving the price')}
      ${stat('#1 breakeven size', esc(isNum(ss.top_breakeven) ? money(ss.top_breakeven) : DASH), esc(isNum(ss.top_move) ? `costs reach ${moveWho(ss.top_move_basis)} ${pct(ss.top_move, 1)} average move` : isNum(ss.avg_move_top1) ? `costs reach the historical #1's ${pct(ss.avg_move_top1, 1)} average move` : ''))}
      ${stat('Avg move, a top-10 pick', esc(pct(-ss.avg_move_top10, 1, true)), 'open→close before costs, walk-forward backtest')}
    </dl>` : '';
  root.innerHTML = `
    ${oneBlock(r.one13)}
    ${board30Block(r.board30k)}
    ${today}
    <div id="planner" class="reveal"></div>
    ${morningBlock(r.morning)}
    <p class="sec-q reveal">${esc(r.question || '')}</p>
    <ul class="notes verdict reveal">${arr(r.verdict).map((v) => `<li>${esc(v)}</li>`).join('')}</ul>
    <div class="rec-block reveal"><h3 class="rec-sub">The daily #1 on a point-in-time universe</h3><p class="note">Development / confirmation period. Net uses each pick's own estimated cost at $10K; "tight" assumes spreads near one tick.</p>
      <div class="table-scroll"><table class="mtable"><thead><tr><th scope="col">Period</th><th scope="col">Base dump</th><th scope="col">#1 dumped</th><th scope="col">#1 avg open→close</th><th scope="col">Median</th><th scope="col">Est. cost $10K</th><th scope="col">Net $10K</th><th scope="col">Net, tight spread</th><th scope="col">AUC</th></tr></thead>
      <tbody><tr><th scope="row">Dev / confirm</th><td>${dc(g('base'), (v) => pct(v, 1))}</td><td>${dc(g('hit'), (v) => pct(v, 0))}</td><td>${dc(g('mean_oc'), sp)}</td><td>${dc(g('median_oc'), sp)}</td><td>${dc(g('cost10k'), (v) => pct(v, 1))}</td><td>${dc(g('net10k'), sp)}</td><td>${dc(g('net10k_tight'), sp)}</td><td>${dc(g('auc'), (v) => fixed(v, 3))}</td></tr></tbody></table></div></div>
    <div class="rec-block reveal"><h3 class="rec-sub">Same-day shorts by size</h3><p class="note">Point-in-time universe, production cost model. Each cell: development / confirmation.</p>
      <div class="table-scroll"><table class="mtable"><thead><tr><th scope="col">Tier</th><th scope="col">Names/day</th><th scope="col">Base dump</th><th scope="col">#1 dumped</th><th scope="col">#1 avg open→close</th><th scope="col">Est. cost</th><th scope="col">Net / trade</th><th scope="col">Net, tight spread</th></tr></thead><tbody>${intr}</tbody></table></div></div>
    <div class="rec-block reveal"><h3 class="rec-sub">20-session shorts in liquid names — today's list vs point-in-time</h3>
      <div class="table-scroll"><table class="mtable"><thead><tr><th scope="col">Tier</th><th scope="col">Net / trade, today's list</th><th scope="col">Tier avg, today's list</th><th scope="col">Net / trade, point-in-time</th><th scope="col">Tier avg, point-in-time</th><th scope="col">t-stat</th><th scope="col">Independent trades</th></tr></thead><tbody>${mdRows}</tbody></table></div>
      <p class="note" style="margin-top:8px">On today's list the tier itself drifted down — the signature of stocks that had already collapsed into small-cap range. Point-in-time, the result is mixed and within noise.</p></div>
    <details class="rec-block reveal"><summary class="rec-sub">How this was tested</summary><ul class="caveats">${arr(r.method).map((m) => `<li>${esc(m)}</li>`).join('')}</ul></details>`;
  renderPlanner();
}

/* ── method & footer ───────────────────────────────────────────────────── */
function renderMethod() {
  const top = S.today && S.today.top;
  const p = top && isNum(top.prob_dump) ? top.prob_dump : null;
  $$('[data-bind="example-prob"]').forEach((el) => { if (p != null) el.textContent = pct(p); });
  $$('[data-bind="example-n"]').forEach((el) => { if (p != null) el.textContent = String(Math.round(p * 100)); });
  $$('[data-bind="base-rate"]').forEach((el) => { el.textContent = isNum(S.base) ? String(Math.round(S.base * 100)) : DASH; });
}

/* ── unified research layer (docs/data/unified.json, optional) ─────────── */
const UNIFIED_LISTS = [
  ['top_short_candidates', 'Short candidates', 'GRAVITY’s order; only names the do-not-short layer let through'],
  ['top_momentum_longs', 'Momentum longs', 'the large-cap desk’s names, regime-adjusted — “setup” only when a desk rule fired that session; the rest are watch'],
  ['top_high_conviction', 'High conviction', 'the ONE on a high or medium day, and the desk’s high-confidence setups'],
  ['top_risk_adjusted', 'Risk-adjusted', 'score × (1 − risk), both sides'],
  ['most_dangerous_shorts', 'Most dangerous shorts', 'weak names the layer says NOT to short, and why'],
  ['top_contrarian', 'Contrarian', 'the desk’s contrarian list'],
  ['watchlist', 'Watchlist / wait', 'not a setup yet'],
];
function renderUnified() {
  const sec = $('#unified');
  const root = $('#unified-root');
  if (!sec || !root) return;
  const u = S.unified;
  if (!u || !u.lists) { sec.hidden = true; return; }
  sec.hidden = false;
  const reg = obj(u.regime);
  const asof = obj(u.as_of);
  const llm = obj(u.llm);
  const val = obj(u.validation);
  const nt = obj(u.no_trade);
  // a layer that stopped publishing must not pass for today's (2026-10-26's lists sat on this page for 17 days)
  const lag = asof.gravity_session && S.today && S.today.session_date ? daysBetween(asof.gravity_session, S.today.session_date) : null;
  const stale = isNum(lag) && lag > 4
    ? `<p class="note" style="margin-bottom:8px"><b>Stale:</b> these lists were built for ${esc(fmtDay(asof.gravity_session, { weekday: false }))} — the research layer has not published since.</p>` : '';
  const head = `${stale}<p class="note" style="margin-bottom:16px">Regime <b>${esc(String(reg.label || DASH).replace('_', ' '))}</b> (${esc(reg.confidence || DASH)} confidence): ${esc(arr(reg.reasons).slice(0, 2).join('; '))}. Sources as of ${esc(fmtDay(asof.gravity_session, { weekday: false }))} (this radar) and ${esc(fmtDay(asof.daytrader_session, { weekday: false }))} (the desk). ${llm.mode === 'live' ? `Agent layer: ${esc(int(llm.runs))} TradingAgents run(s) at ${esc(llm.depth)} depth.` : 'Agent layer: not run (no provider configured) — the scores below are quantitative only.'}${arr(val.warnings).length ? ` Data notes: ${esc(arr(val.warnings).slice(0, 2).join('; '))}.` : ''}${nt.note ? ` <b>${esc(nt.note)}</b>` : ''}</p>`;
  const row = (r) => {
    const open = S.recs && S.recs.has && S.recs.has(r.symbol);
    const name = open ? `<button type="button" class="tk" data-open="${esc(r.symbol)}">${esc(r.symbol)}</button>` : `<span class="tk">${esc(r.symbol)}</span>`;
    const flags = arr(r.risk_flags).slice(0, 3).concat(arr(r.reasons).slice(0, 1)).join(' · ');
    return `<tr><th scope="row" class="sw-name">${name}</th><td>${esc(r.side)}</td><td>${esc(String(r.verdict || DASH).replace(/_/g, ' '))}</td><td>${isNum(r.score_regime) ? esc(r.score_regime.toFixed(0)) : DASH}${isNum(r.score) && isNum(r.score_regime) && r.score !== r.score_regime ? ` <span class="muted">(${esc(r.score.toFixed(0))} raw)</span>` : ''}</td><td>${isNum(r.risk_score) ? esc(r.risk_score.toFixed(0)) : DASH}</td><td class="muted">${esc(flags || DASH)}</td></tr>`;
  };
  const tables = UNIFIED_LISTS.map(([key, title, dek]) => {
    const rows = arr(u.lists[key]);
    if (!rows.length) return '';
    return `<h3 style="margin:24px 0 4px">${esc(title)}</h3><p class="note" style="margin:0 0 8px">${esc(dek)}</p><div class="table-scroll reveal"><table class="mtable"><caption class="sr-only">${esc(title)}</caption><thead><tr><th scope="col">Ticker</th><th scope="col">Side</th><th scope="col">Verdict</th><th scope="col">Score</th><th scope="col">Risk</th><th scope="col">Why</th></tr></thead><tbody>${rows.map(row).join('')}</tbody></table></div>`;
  }).join('');
  root.innerHTML = head + (tables || empty('The unified layer published no list today (NO TRADE).'));
}

function renderFooter() {
  const t = S.today || {};
  const m = S.model || {};
  const rows = [
    ['today.json', t.generated_at ? `${fmtStamp(t.generated_at, { year: true })} (${ago(t.generated_at)})` : (S.errors['today.json'] ? `not loaded — ${S.errors['today.json']}` : DASH)],
    ['Session', t.session_date ? fmtDay(t.session_date, { year: true }) : DASH],
    ['Features as of', t.features_asof ? `close ${fmtDay(t.features_asof, { year: true })}` : DASH],
    ['Model', [obj(t.model).version ? String(obj(t.model).version).toUpperCase() : null, obj(t.model).trained_through ? `trained through ${fmtDay(obj(t.model).trained_through, { weekday: false, year: true })}` : null, isNum(obj(t.model).m1_names) ? `M1 used for ${obj(t.model).m1_names} names` : null].filter(Boolean).join(' · ') || DASH],
    ['model.json', m.trained_at ? fmtStamp(m.trained_at, { year: true }) : (S.errors['model.json'] ? 'not loaded' : DASH)],
    ['scorecard.json', S.scorecard && S.scorecard.asof ? fmtStamp(S.scorecard.asof, { year: true }) : (S.errors['scorecard.json'] ? 'not loaded' : DASH)],
    ['evidence.json', S.evidence && S.evidence.generated_at ? fmtStamp(S.evidence.generated_at, { year: true }) : (S.errors['evidence.json'] ? 'not loaded' : DASH)],
    ['Universe', t.universe ? `${int(t.universe.listed)} listed · ${int(t.universe.eligible)} eligible · ${int(t.universe.scored)} scored` : DASH],
  ];
  if (S.live && S.live.asof) rows.push(['live.json', `${fmtStamp(S.live.asof, { year: true })}${liveFresh() ? '' : ' (previous session)'}`]);
  if (S.uni.asof) rows.push(['universe.json', fmtStamp(S.uni.asof, { year: true })]);
  if (S.sample) rows.push(['Mode', 'SAMPLE DATA — placeholder numbers']);
  setHTML('#foot-times', rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join('')
    + `<dt>Access</dt><dd>Private — the passphrase is asked every time GRAVITY is opened, and again after a minute away · <button type="button" class="btn btn--quiet" data-lock-now>Lock now</button> · on a phone, Share → Add to Home Screen installs GRAVITY as an app</dd>`);
  const lb = document.querySelector('[data-lock-now]');
  if (lb) lb.addEventListener('click', () => { lockNow(); });
  if (t.disclaimer) { const d = $('#foot-disclaimer'); if (d) d.textContent = t.disclaimer; }
}

/* ── dossier ───────────────────────────────────────────────────────────── */
const METRICS = [
  ['r1', 'Last session', (v) => pct(v, 1, true), 'close to close'],
  ['r3', 'Last 3 sessions', (v) => pct(v, 0, true)],
  ['r5', 'Last 5 sessions', (v) => pct(v, 0, true)],
  ['r20', 'Last 20 sessions', (v) => pct(v, 0, true)],
  ['rvol1', 'Volume vs normal', (v) => (isNum(v) ? `${fixed(v, 1)}×` : DASH), 'vs 20-day avg'],
  ['rsi14', 'RSI (14)', (v) => fixed(v, 0), '80+ is stretched'],
  ['dist_ma20', 'vs 20-day average', (v) => pct(v, 0, true)],
  ['dist_ma50', 'vs 50-day average', (v) => pct(v, 0, true)],
  ['dd_52w', 'From 52-week high', (v) => pct(v, 0, true)],
  ['vol20', 'Typical daily swing', (v) => pct(v, 1), '20-day volatility'],
  ['dvol20', 'Dollars traded a day', money, '20-day avg'],
  ['float', 'Float', compact, 'shares'],
  ['shares_out', 'Shares outstanding', compact],
  ['si_pct_float', 'Short interest', (v) => pct(v, 1), '% of float'],
  ['days_to_cover', 'Days to cover', (v) => fixed(v, 1)],
  ['short_ratio_5d', 'Short share of volume', (v) => pct(v, 0), 'FINRA, 5 days'],
  ['rs_count_2y', 'Reverse splits', int, 'last 2 years'],
  ['n_offer_90', 'Offerings filed', int, 'last 90 days'],
  ['n_reg_90', 'Registrations filed', int, 'last 90 days'],
];

function kv(rows) {
  return `<dl class="kv">${rows.map(([k, v, small]) => `<div><dt>${esc(k)}</dt><dd>${v}${small ? ` <small>${esc(small)}</small>` : ''}</dd></div>`).join('')}</dl>`;
}

function dzSec(title, html) {
  return `<section class="dz-sec"><h3>${esc(title)}</h3>${html}</section>`;
}

function dossierHTML(rec) {
  const p = rec.pick;
  const t = S.today || {};
  const sym = esc(p.symbol);
  const base = S.base;
  let where = 'Dossier';
  if (rec.where === 'board') where = `Board #${isNum(p.rank) ? p.rank : DASH}`;
  else if (rec.where === 'one') where = `The ONE${p.one && p.one.tier ? ` · ${p.one.tier} conviction` : ''}${isNum(p.rank) ? ` · also board #${p.rank}` : ''}`;
  else if (rec.where === 'classic') where = `The classic pick · any size${p.classic && isNum(p.classic.rank) ? ` · rank ${p.classic.rank} by dump odds` : ''}${isNum(p.rank) ? ` · also board #${p.rank}` : ''}`;
  else if (rec.where === 'zone') where = 'Squeeze zone — held off the board';
  else if (rec.where === 'twin') where = `Lookalike of ${twinsAnchor() || 'the #1'}`;
  else if (rec.where === 'swing') where = `Swing board #${isNum(p.rank) ? p.rank : DASH}`;
  if (rec.twin && rec.where !== 'twin') where += ` · lookalike of ${twinsAnchor() || 'the #1'}`;
  if (rec.classic && rec.where !== 'classic') where += ' · also the classic pick';
  if (p.one && p.one.stand_aside) where += ` · STAND ASIDE (${p.one.stand_aside_reason === 'tape' ? 'weak tape' : p.one.stand_aside_reason === 'earnings' ? 'just reported results' : esc(p.one.stand_aside_reason || 'gate')})`;
  const sub = [p.name, p.exchange, p.country, p.industry || p.sector].filter(Boolean).map(esc).join(' · ');

  const pre = p.premarket;
  const gap = pre && isNum(pre.gap_pct) ? pct(pre.gap_pct, 0, true) : DASH;
  const keys = `<dl class="dz-keys">
    <div><dt class="eyebrow">Dump odds</dt><dd class="${isNum(p.prob_dump) ? 'red' : ''}">${esc(fmtProb(p))}<small>${esc(isNum(base) ? `base ${pct(base, 1)} · ${liftTxt(p.lift)}` : 'base rate not reported')}</small></dd></div>
    <div><dt class="eyebrow">Swing odds</dt><dd>${esc(pct(p.prob_swing))}<small>15%+ lower five sessions out</small></dd></div>
    <div><dt class="eyebrow">Pre-market</dt><dd>${esc(gap)}<small>${esc(pre ? `${price(pre.price)} at ${fmtTimeET(pre.asof)} ET` : 'no print reported')}</small></dd></div>
    <div><dt class="eyebrow">Squeeze danger</dt><dd>${squeezeMeter(p.squeeze_danger)}<small>${esc(sqWord(p.squeeze_danger))}</small></dd></div>
  </dl>`;

  const chartRows = arr(p.chart).filter((r) => Array.isArray(r) && isNum(r[4]));
  const lb = chartRows.length ? chartRows[chartRows.length - 1] : null;
  const chart = dzSec(`Price${chartRows.length ? ` — ${chartRows.length} sessions to ${fmtDay(lb[0], { weekday: false })}` : ''}`,
    `<div class="lwc" id="dz-chart" role="img" aria-label="${esc(`${p.symbol} daily candles and volume${lb ? ` to ${fmtDay(lb[0], { weekday: false, year: true })}` : ''}`)}"></div><p class="note" style="margin-top:8px">Split-adjusted daily bars. Hollow = closed up, red = closed down; volume along the bottom.</p>`);

  const parts = [];
  if (p._noModel) parts.push(`<p class="dz-note">No model reading for ${sym} in this feed${S.sample ? ' (sample mode never scores a real company)' : ''}. Price, borrow, filings and news are shown where available.</p>`);
  if (rec.where === 'zone' && p.zone_reason) parts.push(`<p class="dz-warn"><b>Why it's off the board</b>${esc(p.zone_reason)}</p>`);
  if (arr(p.reasons).length) parts.push(dzSec('Why it is on the radar', reasonsList(p.reasons)));
  const weighed = attributionBars(p.attribution);
  if (weighed) parts.push(dzSec('What the model weighed', `${weighed}<p class="note" style="margin-top:8px">Share of this reading that disappears when each family of inputs is swapped for a typical name's values. It describes the model, not the company.</p>`));
  const hist = historyHTML(p);
  if (hist) parts.push(dzSec('Over time', `${hist}<p class="note" style="margin-top:8px">Recorded by GRAVITY each session since it started; nothing back-filled.</p>`));
  if (p.dilution) parts.push(dzSec('Dilution & cash', dilutionHTML(p.dilution)));
  if (p.insider) parts.push(dzSec('Insider activity · 90 days', insiderHTML(p.insider)));
  if (p.chatter) parts.push(dzSec('Chatter', chatterHTML(p.chatter)));
  parts.push(dzSec('Flags', flagChips(p.flags)));
  if (p.families) {
    parts.push(dzSec('Signal families', `<ul class="famrows">${FAMILIES.map((k) => {
      const v = obj(p.families)[k];
      const has = isNum(v);
      return `<li class="${has ? '' : 'null'}" title="${esc(FAMILY_HELP[k] || '')}"><span>${esc(FAMILY_LABEL[k])}</span><span class="b" aria-hidden="true">${has ? `<i style="width:${Math.max(0, Math.min(100, v))}%"></i>` : ''}</span><span class="v">${has ? Math.round(v) : DASH}</span></li>`;
    }).join('')}</ul><p class="note" style="margin-top:8px">0–100 within today's universe. ${FAMILIES.map((k) => `${esc(FAMILY_LABEL[k])}: ${esc(FAMILY_HELP[k])}.`).join(' ')}</p>`));
  }
  if (p.metrics) {
    const m = obj(p.metrics);
    const rows = METRICS.filter(([k]) => k in m).map(([k, label, f, hint]) => [label, esc(f(m[k])), hint]);
    const si = obj(m.short_interest);
    if (isNum(si.interest)) rows.push(['Shares sold short', esc(compact(si.interest)), si.settlement_date ? `settled ${fmtDay(si.settlement_date, { weekday: false })}` : '']);
    parts.push(dzSec('The numbers, in plain English', kv(rows)));
  }
  const sh = obj(p.shortability);
  parts.push(dzSec('Borrow & squeeze', kv([
    ['Borrow status', esc(STATUS_LABEL[sh.status] || DASH), 'IBKR'],
    ['Borrow fee', esc(isNum(sh.fee_rate) ? `${pctUnits(sh.fee_rate, 1)}/yr` : DASH), isNum(sh.fee_rate) ? `≈ ${pctUnits(sh.fee_rate / 12, 1)} a month` : ''],
    ['Shares available', esc(compact(sh.available))],
    ['As of', esc(sh.asof ? fmtStamp(sh.asof) : DASH)],
    ['Squeeze danger', esc(isNum(p.squeeze_danger) ? `${p.squeeze_danger} / 100` : DASH), sqWord(p.squeeze_danger)],
    ['Odds of a +20% spike', esc(pct(p.prob_squeeze)), 'open→high, model'],
  ]) + (p.squeeze_parts ? `<p class="eyebrow" style="margin:24px 0 8px">What drives the squeeze score</p><div style="max-width:480px">${partsBars(p.squeeze_parts)}</div>` : '')));
  if (p.size) parts.push(dzSec('Size & cost', sizeDossier(p)));
  parts.push(dzSec('SEC filings', filingTable(p.filings)));
  parts.push(dzSec('Headlines', newsList(p.news)));

  const st = obj(p.street);
  const a = st.analyst;
  const dn = st.danelfin;
  let street = '';
  if (a) {
    street += kv([
      ['Consensus', txt(a.mean_rating)],
      ['Analysts', esc(int(a.n_analysts))],
      ['Price target', esc(price(a.price_target))],
    ]);
    if (arr(a.changes).length) street += `<ul class="lst" style="margin-top:16px">${arr(a.changes).slice(0, 6).map((c) => `<li><span class="meta">${esc(fmtDay(c.date, { weekday: false, year: true }))} · ${txt(c.firm)}</span>${txt(c.action)}${c.from || c.to ? ` <span class="muted">${esc([c.from, c.to].filter(Boolean).join(' → '))}</span>` : ''}</li>`).join('')}</ul>`;
    if (safeUrl(a.source_url)) street += `<p class="note" style="margin-top:8px">${extLink(a.source_url, 'Source ↗')}</p>`;
  } else {
    street += '<p class="note">No analyst coverage in this feed.</p>';
  }
  if (dn) {
    street += `<p class="eyebrow" style="margin:24px 0 8px">Danelfin (your API key)${dn.date ? ` · ${esc(fmtDay(dn.date, { weekday: false }))}` : ''}</p>${kv([
      ['AI score', esc(isNum(dn.ai_score) ? `${dn.ai_score} / 10` : DASH)],
      ['Technical', esc(isNum(dn.technical) ? dn.technical : DASH)],
      ['Fundamental', esc(isNum(dn.fundamental) ? dn.fundamental : DASH)],
      ['Sentiment', esc(isNum(dn.sentiment) ? dn.sentiment : DASH)],
      ['Low risk', esc(isNum(dn.low_risk) ? dn.low_risk : DASH)],
    ])}`;
  } else {
    street += '<p class="note" style="margin-top:8px">Danelfin, Zacks and Bloomberg ratings are proprietary: open them with the links below.</p>';
  }
  parts.push(dzSec('Street', street));
  parts.push(dzSec('Research elsewhere', linksRow(p)));
  if (!p._noModel) {
    parts.push(dzSec('About this reading', kv([
      ['Model', esc(p.model_used === 'm1' ? 'M1 · uses pre-market' : p.model_used === 'm0' ? 'M0 · close only' : DASH)],
      ['Odds of a 15%+ drop', esc(pct(p.prob_bigdump, 1)), 'open→close'],
      ['Higher odds than', esc(isNum(p.score) ? (p.score >= 100 ? 'every other name' : `${p.score}% of names`) : DASH), 'scored today'],
      ['Odds of a +5% rise instead', esc(pct(p.prob_pump, 1)), 'open→close'],
      ['Skew', esc(isNum(p.skew) ? `${pct(p.skew)} down` : DASH), 'share of this session\'s ±5% odds pointing down'],
      ['Expected open→close', esc(pct(p.exp_oc, 1, true)), 'weak on its own — see the Record'],
      ['Features as of', esc(fmtDay(t.features_asof, { weekday: false, year: true }))],
    ])));
  }

  return `
    <header class="dz-head">
      <div>
        <p class="eyebrow">${esc(where)}${t.session_date ? ` · ${esc(fmtDay(t.session_date))}` : ''}</p>
        <h2 class="dz-ticker" id="dossier-title">${sym}</h2>
        <p class="dz-name">${sub || DASH}</p>
      </div>
      <button class="dz-close" type="button" data-close>Close <kbd>Esc</kbd></button>
    </header>
    <div class="dz-body">
      ${keys}
      ${chart}
      ${parts.join('')}
      <p class="note" style="margin-top:32px">Research, not advice. Probabilities describe how similar setups behaved; this session can go either way.</p>
    </div>`;
}

const dz = { chart: null, disposers: [], opener: null, sym: null, token: 0 };
let lwcPromise = null;

function loadLWC() {
  if (window.LightweightCharts) return Promise.resolve(window.LightweightCharts);
  if (!lwcPromise) {
    lwcPromise = new Promise((resolve, reject) => {
      const s = document.createElement('script');
      s.src = LWC_URL;
      s.async = true;
      s.crossOrigin = 'anonymous';
      s.integrity = LWC_SRI;
      s.referrerPolicy = 'no-referrer';
      s.onload = () => (window.LightweightCharts ? resolve(window.LightweightCharts) : reject(new Error('chart library missing')));
      s.onerror = () => { lwcPromise = null; s.remove(); reject(new Error('chart library failed to load')); };
      document.head.appendChild(s);
    });
  }
  return lwcPromise;
}

function candleChart(el, LWC, rows, rec) {
  el.innerHTML = '';
  const last = rows[rows.length - 1][4];
  const prec = last >= 1 ? 2 : last >= 0.1 ? 3 : 4;
  const line = 'rgba(214, 222, 235, 0.14)';
  const chart = LWC.createChart(el, {
    autoSize: true,
    layout: { background: { type: 'solid', color: 'transparent' }, textColor: '#858e99', fontFamily: 'JetBrains Mono, ui-monospace, Menlo, monospace', fontSize: 11 },
    grid: { vertLines: { color: 'rgba(214, 222, 235, 0.04)' }, horzLines: { color: 'rgba(214, 222, 235, 0.06)' } },
    rightPriceScale: { borderColor: line },
    timeScale: { borderColor: line, rightOffset: 2, fixLeftEdge: true, fixRightEdge: true },
    crosshair: {
      mode: 0,
      vertLine: { color: 'rgba(214, 222, 235, 0.3)', labelBackgroundColor: '#1d2228' },
      horzLine: { color: 'rgba(214, 222, 235, 0.3)', labelBackgroundColor: '#1d2228' },
    },
    handleScroll: { vertTouchDrag: false },
    handleScale: { axisPressedMouseMove: { time: true, price: false } },
  });
  const candles = chart.addCandlestickSeries({
    upColor: 'rgba(0, 0, 0, 0)', borderUpColor: '#b4bcc6', wickUpColor: '#b4bcc6',
    downColor: '#ff2e4d', borderDownColor: '#ff2e4d', wickDownColor: '#ff2e4d',
    priceLineColor: 'rgba(214, 222, 235, 0.35)',
    priceFormat: { type: 'price', precision: prec, minMove: 10 ** -prec },
  });
  candles.priceScale().applyOptions({ scaleMargins: { top: 0.08, bottom: 0.26 } });
  candles.setData(rows.map((r) => ({ time: r[0], open: r[1], high: r[2], low: r[3], close: r[4] })));
  const vol = chart.addHistogramSeries({ priceFormat: { type: 'volume' }, priceScaleId: 'vol', lastValueVisible: false, priceLineVisible: false });
  chart.priceScale('vol').applyOptions({ scaleMargins: { top: 0.8, bottom: 0 } });
  vol.setData(rows.map((r) => (isNum(r[5])
    ? { time: r[0], value: r[5], color: r[4] >= r[1] ? 'rgba(180, 188, 198, 0.28)' : 'rgba(255, 46, 77, 0.4)' }
    : { time: r[0] })));
  const ref = null;
  if (ref && ref.short_ref_date) {
    let idx = -1;
    for (let i = 0; i < rows.length; i++) if (rows[i][0] <= ref.short_ref_date) idx = i;
    if (idx >= 0) candles.setMarkers([{ time: rows[idx][0], position: 'aboveBar', color: '#ff2e4d', shape: 'arrowDown', text: 'Short ref' }]);
    if (isNum(ref.short_ref_price)) {
      candles.createPriceLine({ price: ref.short_ref_price, color: 'rgba(255, 46, 77, 0.6)', lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: 'ref' });
    }
  }
  chart.timeScale().fitContent();
  return chart;
}

async function mountDossierChart(rec) {
  const el = $('#dz-chart');
  if (!el) return;
  const rows = arr(rec.pick.chart).filter((r) => Array.isArray(r) && typeof r[0] === 'string' && [1, 2, 3, 4].every((i) => isNum(r[i])));
  if (rows.length < 2) {
    el.classList.add('lwc-fallback');
    el.removeAttribute('role');
    el.innerHTML = empty('No price history in this feed.');
    return;
  }
  const token = ++dz.token;
  const fallback = () => {
    el.classList.add('lwc-fallback', 'chart');
    const ref = rec.ref;
    dz.disposers.push(priceChart(el, rows, {
      marker: ref && ref.short_ref_date ? { date: ref.short_ref_date, label: 'Short ref' } : null,
      ref: ref && isNum(ref.short_ref_price) ? { price: ref.short_ref_price } : null,
      height: 300,
      label: `${rec.pick.symbol} daily closes`,
    }));
  };
  try {
    const LWC = await loadLWC();
    if (token !== dz.token || !el.isConnected) return;
    dz.chart = candleChart(el, LWC, rows, rec);
  } catch (e) {
    if (token !== dz.token || !el.isConnected) return;
    fallback();
  }
}

function teardownDossier() {
  dz.token++;
  if (dz.chart) {
    try { dz.chart.remove(); } catch { /* gone */ }
    dz.chart = null;
  }
  dispose(dz.disposers);
}

function openDossier(sym, { push = true, opener = null } = {}) {
  const dlg = $('#dossier');
  const rec = S.recs.get(sym);
  if (!dlg || !rec) return false;
  if (dz.sym === sym && dlg.open) return true;
  teardownDossier();
  if (!dlg.open) dz.opener = opener || document.activeElement;
  dz.sym = sym;
  dlg.innerHTML = dossierHTML(rec);
  if (!dlg.open) {
    if (typeof dlg.showModal === 'function') dlg.showModal();
    else dlg.setAttribute('open', '');
    document.documentElement.classList.add('dz-lock');
  }
  const body = $('.dz-body', dlg);
  if (body) body.scrollTop = 0;
  const close = $('[data-close]', dlg);
  if (close) close.focus();
  if (push && location.hash !== `#/${encodeURIComponent(sym)}`) {
    try { history.pushState({ dz: sym }, '', `#/${encodeURIComponent(sym)}`); } catch { /* sandboxed */ }
  }
  mountDossierChart(rec);
  return true;
}

function finalizeClose() {
  const dlg = $('#dossier');
  teardownDossier();
  dz.sym = null;
  if (dlg && dlg.open) {
    if (typeof dlg.close === 'function') dlg.close();
    else dlg.removeAttribute('open');
  }
  document.documentElement.classList.remove('dz-lock');
  const o = dz.opener;
  dz.opener = null;
  if (o && o.isConnected && typeof o.focus === 'function') o.focus({ preventScroll: true });
}

/** Leave the #/SYM entry: step back over the entry we pushed, else just strip the hash. */
function leaveDossierUrl() {
  if (history.state && history.state.dz) {
    history.back();
  } else if (location.hash.startsWith('#/')) {
    try { history.replaceState(null, '', location.pathname + location.search); } catch { /* sandboxed */ }
  }
}

/** Close button / backdrop. Esc closes natively; every path ends in onDialogClose(). */
function closeDossier() {
  const dlg = $('#dossier');
  if (dlg && dlg.open && typeof dlg.close === 'function') dlg.close();
  onDialogClose(); // don't wait for the async "close" event (it can be deferred in hidden tabs)
}

function onDialogClose() {
  if (!dz.sym) return; // already finalized (e.g. closed by route())
  finalizeClose();
  leaveDossierUrl();
}

function route() {
  const m = /^#\/([^/?#]+)$/.exec(location.hash);
  let sym = null;
  if (m) {
    try { sym = decodeURIComponent(m[1]).toUpperCase(); } catch { sym = null; }
  }
  if (sym && S.recs.has(sym)) {
    openDossier(sym, { push: false });
    return;
  }
  if (dz.sym) finalizeClose();
  if (m) {
    try { history.replaceState(null, '', location.pathname + location.search); } catch { /* sandboxed */ }
  }
}

function trapFocus(e) {
  if (e.key !== 'Tab') return;
  const dlg = e.currentTarget;
  const f = $$('a[href], button:not([disabled]), input:not([disabled]), select, textarea, [tabindex]:not([tabindex="-1"])', dlg)
    .filter((n) => n.offsetParent !== null || n === document.activeElement);
  if (!f.length) return;
  const first = f[0];
  const last = f[f.length - 1];
  if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); } else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
}

/* ── global wiring ─────────────────────────────────────────────────────── */
function wireGlobal() {
  document.addEventListener('click', (e) => {
    const t = e.target;
    if (!(t instanceof Element)) return;
    const open = t.closest('[data-open]');
    if (open) { e.preventDefault(); openDossier(open.getAttribute('data-open'), { opener: open }); return; }
    if (t.closest('[data-close]')) { closeDossier(); return; }
    const sortB = t.closest('[data-sort]');
    if (sortB) { setSort(sortB.getAttribute('data-sort')); return; }
    const fb = t.closest('[data-filter]');
    if (fb) {
      const id = fb.getAttribute('data-filter');
      if (S.filters.has(id)) S.filters.delete(id); else S.filters.add(id);
      fb.setAttribute('aria-pressed', String(S.filters.has(id)));
      drawBoard();
      return;
    }
    const row = t.closest('#board-table tbody tr[data-sym]');
    if (row && !t.closest('a, button, input, select')) { openDossier(row.getAttribute('data-sym'), { opener: $('.tk', row) }); return; }
    const tab = t.closest('[data-tab]');
    if (tab) { S.tab = tab.getAttribute('data-tab'); renderRecord(); revealAll($('#record-root')); const nt = $(`[data-tab="${S.tab}"]`); if (nt) nt.focus(); return; }
    if (t.closest('[data-wire-all]')) {
      setHTML('#wire-list', sortedWire(S.today).map(wireItem).join(''));
      t.closest('.more').remove();
      return;
    }
    if (t.closest('[data-days-all]')) {
      const days = arr(S.scorecard && S.scorecard.days).filter(Boolean);
      setHTML('#days-table tbody', days.map(dayRow).join(''));
      t.closest('.more').remove();
      return;
    }
    if (t.closest('[data-reload]')) { location.reload(); return; }
    if (t.closest('#feeds-btn')) { toggleFeeds(); return; }
    const pop = $('#feeds-pop');
    if (pop && !pop.hidden && !t.closest('#feeds-pop')) toggleFeeds(false);
  });

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      const pop = $('#feeds-pop');
      if (pop && !pop.hidden) { toggleFeeds(false); const b = $('#feeds-btn'); if (b) b.focus(); }
    }
    const tab = e.target instanceof Element && e.target.closest('[role="tab"]');
    if (tab && (e.key === 'ArrowRight' || e.key === 'ArrowLeft')) {
      const tabs = $$('[role="tab"]', tab.parentElement);
      const i = tabs.indexOf(tab);
      const next = tabs[(i + (e.key === 'ArrowRight' ? 1 : tabs.length - 1)) % tabs.length];
      if (next && next !== tab) { e.preventDefault(); next.click(); }
    }
  });

  document.addEventListener('change', (e) => {
    if (e.target && e.target.id === 'board-sort') setSort(e.target.value, true);
  });

  const dlg = $('#dossier');
  if (dlg) {
    dlg.addEventListener('keydown', trapFocus);
    dlg.addEventListener('click', (e) => {
      if (e.target !== dlg) return;
      const r = dlg.getBoundingClientRect();
      const inside = e.clientX >= r.left && e.clientX <= r.right && e.clientY >= r.top && e.clientY <= r.bottom;
      if (!inside) closeDossier();
    });
    dlg.addEventListener('close', onDialogClose);
    // Esc closes natively right after "cancel"; finish synchronously instead of waiting for "close".
    dlg.addEventListener('cancel', () => { queueMicrotask(() => { if (!dlg.open) onDialogClose(); }); });
  }

  window.addEventListener('popstate', route);
  window.addEventListener('hashchange', route);
  document.addEventListener('visibilitychange', () => { if (!document.hidden) tickBar(); });
}

/* ── reveal on scroll ──────────────────────────────────────────────────── */
let revealIO = null;
function revealAll(root = document) {
  $$('.reveal:not(.is-in)', root).forEach((el) => el.classList.add('is-in'));
}
function observeReveal(root = document) {
  const els = $$('.reveal:not(.is-in)', root);
  if (!('IntersectionObserver' in window) || prefersReducedMotion()) { els.forEach((el) => el.classList.add('is-in')); return; }
  if (!revealIO) {
    revealIO = new IntersectionObserver((entries) => {
      entries.forEach((en) => {
        if (en.isIntersecting) { en.target.classList.add('is-in'); revealIO.unobserve(en.target); }
      });
    }, { rootMargin: '0px 0px -6% 0px', threshold: 0.01 });
  }
  els.forEach((el) => revealIO.observe(el));
}

/* ── freshness ─────────────────────────────────────────────────────────── */
function watchFreshness() {
  setInterval(tickBar, 30e3);
  setInterval(async () => {
    if (document.hidden || S.newer || !isNum(S.seq)) return;
    try {
      // only a republished radar (today.json) counts — the 15-minute live tape and other files move the global index
      const moved = isNum(S.todaySeq) ? await newerFile('today.json', S.todaySeq) : await newerThan(S.seq);
      if (moved) { S.newer = true; renderBanners(); }
    } catch { /* offline — try again later */ }
  }, 5 * 60e3);
}

/* ── boot ──────────────────────────────────────────────────────────────── */
async function init() {
  await unlockSite();                               // nothing is fetched in clear; the passphrase unwraps the key
  document.documentElement.classList.remove('is-locked');
  wireGlobal();
  S.size = loadSize();
  const [today, model, evidence, scorecard, live, sizeLab] = await Promise.all(
    ['today.json', 'model.json', 'evidence.json', 'scorecard.json', 'live.json', 'size_research.json'].map(getJSON),
  );
  delete S.errors['live.json'];  // optional feed: absent outside the session
  const unified = await getJSON('unified.json');   // optional: the unified research layer, when it has published
  delete S.errors['unified.json'];
  S.unified = unified && typeof unified === 'object' ? unified : null;
  S.seq = currentSeq();
  S.todaySeq = fileSeq('today.json');           // the radar's own publish: live-tape publishes do not move it
  S.sizeLab = sizeLab && typeof sizeLab === 'object' ? sizeLab : null;
  S.live = live && typeof live === 'object' ? live : null;
  S.today = today && typeof today === 'object' ? today : null;
  S.model = model && typeof model === 'object' ? model : null;
  S.evidence = evidence && typeof evidence === 'object' ? evidence : null;
  S.scorecard = scorecard && typeof scorecard === 'object' ? scorecard : null;
  S.sample = [S.today, S.model, S.evidence, S.scorecard].some((f) => f && f.sample === true);
  const b1 = S.today && S.today.model ? S.today.model.base_rate_dump : null;
  const b2 = S.model && S.model.base_rate ? S.model.base_rate.dump : null;
  S.base = isNum(b1) ? b1 : isNum(b2) ? b2 : null;
  document.documentElement.classList.toggle('is-sample', S.sample);
  S.booted = true;

  safe('index', indexRecords);
  safe('bar', renderBar);
  safe('banners', renderBanners);
  safe('hero', renderHero);
  safe('board', renderBoard);
  safe('live', renderLive);
  safe('wire', renderWire);
  safe('swing', renderSwing);
  safe('twins', renderTwins);
  safe('squeeze', renderSqueeze);
  safe('sizelab', renderSizeLab);
  safe('market', renderMarket);
  safe('calendar', renderCalendar);
  safe('lookup', renderLookup);
  safe('record', renderRecord);
  safe('evidence', renderEvidence);
  safe('method', renderMethod);
  safe('unified', renderUnified);
  safe('footer', renderFooter);
  observeReveal();
  route();
  watchFreshness();
  startLivePoll();
  document.documentElement.classList.add('is-ready');
}

if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init, { once: true });
else init();
