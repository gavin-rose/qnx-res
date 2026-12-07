// Grip Lab page. State comes from resvd's /api/events stream (10 Hz): the "grip reservoir"
// instance's metrics are published by resv-grip --demo; commands go to POST /api/inbox.
'use strict';

const GRIPS = ['Lateral prehension', 'Thumb adduction', 'Thumb-little opposition', 'Thumb-index opposition', 'Thumb-index extension',
  'Thumb-little extension', 'Index-middle extension', 'Little finger extension', 'Index extension', 'Thumb extension',
  'Wrist extension', 'Wrist flexion', 'Forearm supination', 'Forearm pronation', 'Hand open', 'Hand close', 'Rest'];
const $ = (id) => document.getElementById(id);
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const fmt = (v, d = 1) => (v === null || v === undefined || !isFinite(v)) ? '–' : Number(v).toFixed(d);

// from scripts/grips_needed.py
const MIN_GRIPS = 20, DECISIONS_PER_GRIP = 98;
const gripsHint = (n) => {
  const played = Math.floor((n || 0) / DECISIONS_PER_GRIP);
  return played >= MIN_GRIPS
    ? ` ${played} grips played since then, enough for the scores to be meaningful.`
    : ` Scores count from here: play at least ${MIN_GRIPS} grips (${played} so far) before reading them, since one hard grip can swing a short run.`;
};

const HOLD = 99;              // decision code: the decoder held still (teach & reject mode)
let inst = null;              // latest stats of the grip instance
let activeId = -1;            // instance whose inputs feed the muscle trace (classic or open set)
let activeMetrics = null;     // its metrics (resvd records the priority it served each step at there)
let samples = [], nextSeq = 0; // reservoir input rows [u0..u3, y0..y3, t0..t3, mark]
let log = [], lastSeq = -1, lastN = 0;
let lastMsg = 0, toastTimer = 0;

// ------------------------------------------------------------------ grips
$('grips').innerHTML = GRIPS.map((n, i) => `<button data-cmd="grip:${i}" data-g="${i}" title="${n}">${n}</button>`).join('');
// one-line elements carry their full text as a tooltip, for when they truncate
const setText = (el, t) => { el.textContent = t; if (el.classList.contains('one')) el.title = t; };

// ------------------------------------------------------------------ commands
function toast(text) {
  const t = $('toast');
  t.textContent = text;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, 2600);
}

document.addEventListener('click', async (ev) => {
  const b = ev.target.closest('[data-cmd]');
  if (!b) return;
  if (!inst) { toast('The demo is not running on the target yet.'); return; }
  const cmd = b.dataset.cmd;
  const what = cmd.startsWith('grip:') ? GRIPS[Number(cmd.slice(5))] : cmd.startsWith('teach:') ? `teach ${GRIPS[Number(cmd.slice(6))]}` : b.textContent.trim();
  try {
    const r = await fetch(`/api/inbox?id=${inst.id}&cmd=${cmd}`, { method: 'POST' });
    toast(r.ok ? (inst.metrics.busy ? `Queued: ${what}` : `Sent: ${what}`) : `Not accepted (${r.status}): ${what}`);
  } catch (e) {
    toast('resvd did not answer. Is QEMU running?');
  }
});

// ------------------------------------------------------------------ stream
function connect() {
  const es = new EventSource('/api/events');
  es.onopen = () => setConn('on', 'live');
  es.onerror = () => setConn('', 'reconnecting');
  es.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    lastMsg = Date.now();
    const sys = msg.system;
    if (sys) $('target').textContent = `${sys.sysname} ${sys.release} · ${sys.machine} · ${sys.cpus} CPU · resvd CPU ${fmt(sys.cpu_pct, 0)}%`;
    const s = msg.instances.find((x) => x.name === 'grip reservoir' && x.attached) || null;
    if (s) {
      // the muscle trace comes from the instance doing the decoding (classic or open set)
      const aid = s.metrics.active_id ?? s.id;
      const a = msg.instances.find((x) => x.id === aid) || s;
      if (aid !== activeId) { activeId = aid; samples = []; nextSeq = 0; }
      activeMetrics = a.metrics;
      let q = a.seq;
      for (const row of a.samples) { if (q++ >= nextSeq) samples.push(row); }
      nextSeq = Math.max(nextSeq, q);
      if (samples.length > 1200) samples.splice(0, samples.length - 1200);
      delete s.samples; delete s.state;
      ingestDecisions(s.metrics);
    }
    inst = s;
    render();
  };
}

function setConn(cls, text) {
  const c = $('conn');
  c.className = 'conn ' + cls;
  c.lastElementChild.textContent = text;
}

// h0..h7: newest first, truth*10000 + lda*100 + reservoir; seq counts decisions
function ingestDecisions(m) {
  const seq = m.seq ?? -1, n = m.n ?? 0;
  if (n < lastN) log = [];                           // counters were reset (day change, calibration, revert)
  lastN = n;
  if (seq < lastSeq) { log = []; lastSeq = -1; }
  const fresh = Math.min(8, seq - lastSeq);
  for (let i = fresh - 1; i >= 0; i--) {
    const h = m['h' + i];
    if (h === undefined || h < 0) continue;
    log.push({ truth: Math.floor(h / 10000), lda: Math.floor(h / 100) % 100, esn: h % 100 });
  }
  lastSeq = Math.max(lastSeq, seq);
  if (log.length > 600) log.splice(0, log.length - 600);
}

setInterval(() => {
  if (lastMsg && Date.now() - lastMsg > 2500) {
    setConn('stale', `no update for ${Math.round((Date.now() - lastMsg) / 1000)} s`);
  }
}, 1000);

// ------------------------------------------------------------------ render
function render() {
  const m = inst ? inst.metrics : null;
  const busy = m ? (m.busy ?? 0) : 0;
  const training = inst && /training/.test(inst.status);
  const bar = $('bar').firstElementChild;
  let now, sub = '', prog = 0;
  if (!inst) now = 'Waiting for the demo on the target…';
  else if (training) { now = 'Training both decoders on day 1'; prog = m.train_progress ?? 0; sub = 'Only on first boot; the trained model is saved in resvd and reused.'; }
  else if (busy === 1) { now = `Playing: ${GRIPS[m.playing] ?? '–'}`; sub = `Recording of repetition ${m.rep ?? '–'} on day ${m.day}, in real time`; prog = m.progress ?? 0; }
  else if (busy === 2) {
    const step = Math.min(17, Math.floor((m.progress ?? 0) * 17) + 1);
    now = `Calibrating: ${GRIPS[m.playing] ?? '…'}`;
    sub = `Repetition 1 of each grip on day ${m.day}, step ${step} of 17, replayed at 8× speed`;
    prog = m.progress ?? 0;
  } else if (busy === 3) { now = 'Refitting both decoders…'; prog = 1; sub = 'Reservoir: pooled closed-form refit inside resvd. LDA: pooled refit in the client.'; }
  else if (busy === 4) { now = `Teaching: ${GRIPS[m.playing] ?? '…'}`; prog = m.progress ?? 0; sub = `One 4 s hold (repetition 1 on day ${m.day}), reservoir started from a fresh state`; }
  else { now = 'Ready'; sub = 'Fire a grip, or play a random sequence.'; prog = 0; }
  if (m && m.queued > 0) sub += ` · ${m.queued} queued`;
  setText($('now'), now);
  setText($('now-sub'), sub);
  bar.style.width = `${Math.round(100 * prog)}%`;

  const cal = m && m.cal;
  const open = !!(m && m.mode);
  const known = (g) => !m || Math.floor((m.known ?? 0x1ffff) / 2 ** g) % 2 === 1;
  const untaught = (g) => !!m && Math.floor((m.untaught ?? 0) / 2 ** g) % 2 === 1;
  $('modeC').classList.toggle('on', !!m && !open);
  $('modeO').classList.toggle('on', open);
  $('teach').hidden = !open;
  $('leg-hold').hidden = !open;
  document.querySelectorAll('#grips button').forEach((b) => b.classList.toggle('untaught', open && !known(Number(b.dataset.g))));
  const tg = $('teach-grips');
  const teachable = GRIPS.map((n, i) => i).filter((i) => untaught(i));
  const sig = teachable.map((i) => `${i}${known(i) ? 'k' : ''}`).join(',') + (cal ? 'c' : '');
  if (tg.dataset.sig !== sig) {
    tg.dataset.sig = sig;
    tg.innerHTML = teachable.map((i) => `<button data-cmd="teach:${i}" ${!cal || known(i) ? 'disabled' : ''} title="${GRIPS[i]}">${known(i) ? 'Taught: ' : 'Teach '}${GRIPS[i]}</button>`).join('');
  }
  setText($('teach-hint'), !cal ? 'Press Calibrate first: teaching adds to the recalibrated decoders' :
    `One 4 s hold of the grip, then a closed-form refit of both decoders${m.taught ? ` · ${m.taught} taught` : ''}`);
  const chip = $('calchip');
  setText(chip, !m ? '–' : cal ? `Recalibrated on day ${m.day}` : 'Day-1 models, not recalibrated');
  chip.className = 'chip ' + (!m ? '' : cal ? 'ok' : 'warn');
  $('day2').classList.toggle('on', m && m.day === 2);
  $('day3').classList.toggle('on', m && m.day === 3);
  $('revert').disabled = !cal;
  $('explain').textContent = !m ? '' : open
    ? (cal
      ? `Both decoders know the grips without a dashed border. Fire a grip that is not taught: a good decoder holds still instead of picking a wrong grip. Then teach it from one hold and fire it again. Scores count known grips only; firing on untaught grips is counted below them.`
      : `This pair of decoders was trained on day 1 without the dashed grips. Press Calibrate first (known grips only), then fire an untaught grip, teach it, and fire it again.`)
    : cal
    ? `Both decoders were recalibrated with one repetition of each grip from day ${m.day}` +
      (m.ref_esn_ms ? ` (reservoir refit ${fmt(m.ref_esn_ms / 1000, 2)} s inside resvd, LDA ${fmt(m.ref_lda_ms / 1000, 2)} s).` : '.') +
      gripsHint(m.n)
    : `Both decoders still use their day-1 models, and the electrodes have shifted since, so both make errors. Without recalibration LDA is often a little ahead; press Calibrate, then play at least ${MIN_GRIPS} grips to see the reservoir's advantage (study: 81.3% vs 78.3%).`;
  if (m) $('pid').textContent = m.participant;

  document.querySelectorAll('#grips button').forEach((b) => b.classList.toggle('playing', busy === 1 && Number(b.dataset.g) === m.playing));

  const last = log.length ? log[log.length - 1] : null;
  const unk = (k) => open && m && m.un ? `Fired on untaught grips: ${fmt(100 * m[k] / m.un, 0)}% of ${m.un} decisions` : open ? 'Fired on untaught grips: none played yet' : '';
  $('dec-lda').querySelector('[data-k=unk]').hidden = !open;
  $('dec-esn').querySelector('[data-k=unk]').hidden = !open;
  setText($('dec-lda').querySelector('[data-k=unk]'), unk('un_lda'));
  setText($('dec-esn').querySelector('[data-k=unk]'), unk('un_esn'));
  const isKnown = last ? known(last.truth) : true;
  decoder('dec-lda', m, last ? last.lda : null, last ? last.truth : null, m ? m.lda_hits : 0, m ? m.lat_lda_us : null,
    m && m.prio ? `in the client, priority ${m.prio}` : 'in the client', isKnown);
  // resvd reports the priority its thread actually ran the step at; QNX lends it the sender's
  const am = activeMetrics || m;
  const srv = am && am.srv_prio, cli = am && am.cli_prio;
  decoder('dec-esn', m, last ? last.esn : null, last ? last.truth : null, m ? m.esn_hits : 0, m ? m.lat_esn_us : null,
    !srv ? 'in resvd, over QNX messages' : srv === cli
      ? `in resvd, at the sender's priority ${srv}`
      : `in resvd at priority ${srv} (sender ${cli})`, isKnown);
  drawEmg();
  drawTimeline();
}

function decoder(id, m, pred, truth, hits, lat, what, isKnown = true) {
  const el = $(id), q = (k) => el.querySelector(`[data-k=${k}]`);
  const n = m ? (m.n ?? 0) : 0;
  const has = (n > 0 || (m && m.un > 0)) && pred !== null;
  const hold = pred === HOLD;
  // an untaught grip is handled well when the decoder holds still
  const good = isKnown ? pred === truth : hold;
  setText(q('name'), !has ? '–' : hold ? 'Holding still' : GRIPS[pred]);
  setText(q('mark'), !has ? 'Waiting for a grip' : isKnown
    ? (pred === truth ? '✓ Correct' : hold ? `Held still · intended ${GRIPS[truth]}` : `✗ Wrong · intended ${GRIPS[truth]}`)
    : (hold ? `✓ Held still · ${GRIPS[truth]} is not taught` : `✗ Fired · ${GRIPS[truth]} is not taught`));
  const dec = q('decision');
  dec.classList.toggle('ok', has && good);
  dec.classList.toggle('bad', has && !good && !(isKnown && hold));
  dec.classList.toggle('hold', has && isKnown && hold);
  q('pct').textContent = n ? `${fmt(100 * hits / n, 1)}%` : '–';
  setText(q('of'), n ? `${hits} / ${n} correct` : 'no decisions yet');
  q('meter').style.width = n ? `${100 * hits / n}%` : '0';
  setText(q('lat'), lat ? `${lat >= 1000 ? fmt(lat / 1000, 1) + ' ms' : fmt(lat, 0) + ' µs'} per decision · ${what}` : '');
}

// ------------------------------------------------------------------ canvases
function fit(cv) {
  const dpr = window.devicePixelRatio || 1;
  if (!cv.dataset.h) cv.dataset.h = cv.getAttribute('height');
  const w = cv.clientWidth, h = Number(cv.dataset.h);
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); cv.style.height = h + 'px';
  }
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return [ctx, w, h];
}

function drawEmg() {
  const [ctx, w, h] = fit($('emg'));
  const rows = samples.slice(-500);
  const band = h / 4, cols = ['--c1', '--c2', '--c3', '--c4'].map(css);
  ctx.font = '500 10.5px "IBM Plex Mono", ui-monospace, monospace';
  ctx.textBaseline = 'top';
  for (let k = 0; k < 4; k++) {
    ctx.fillStyle = css('--muted');
    ctx.fillText(`ch ${k + 1}`, 0, k * band + 2);
    if (k) { ctx.strokeStyle = css('--line'); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(0, k * band); ctx.lineTo(w, k * band); ctx.stroke(); }
  }
  if (rows.length < 2) return;
  const x0 = 34;
  for (let k = 0; k < 4; k++) {
    const env = [];
    let e = rows[0][k];
    for (const r of rows) { e += 0.12 * (r[k] - e); env.push(e); }
    let lo = Math.min(...env), hi = Math.max(...env);
    if (hi - lo < 0.6) { const c = (hi + lo) / 2; lo = c - 0.3; hi = c + 0.3; }
    ctx.strokeStyle = cols[k];
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    env.forEach((v, i) => {
      const x = x0 + (i / 499) * (w - x0), y = k * band + band - ((v - lo) / (hi - lo)) * (band - 10) - 5;
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    });
    ctx.stroke();
  }
}

function drawTimeline() {
  const [ctx, w, h] = fit($('timeline'));
  const lab = 78, cw = 5, n = Math.max(10, Math.floor((w - lab) / cw));
  const recent = log.slice(-n);
  ctx.font = '12px "IBM Plex Sans", system-ui, sans-serif';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = css('--ink-2');
  ctx.fillText('Intended', 0, 18);
  ctx.fillText('LDA', 0, 62);
  ctx.fillText('Reservoir', 0, 106);
  if (!recent.length) {
    ctx.fillStyle = css('--muted');
    ctx.fillText('Fire a grip to see decisions here.', lab, 62);
    return;
  }
  // intended grip: one band per grip, named
  let start = 0;
  const seg = (a, b, shade) => {
    ctx.fillStyle = shade ? 'rgba(150, 182, 214, 0.16)' : 'rgba(150, 182, 214, 0.08)';
    ctx.fillRect(lab + a * cw, 6, (b - a) * cw - 1, 24);
    if ((b - a) * cw > 40) {
      ctx.save(); ctx.beginPath(); ctx.rect(lab + a * cw, 6, (b - a) * cw - 2, 24); ctx.clip();
      ctx.fillStyle = css('--ink'); ctx.fillText(GRIPS[recent[a].truth], lab + a * cw + 5, 18); ctx.restore();
    }
  };
  let shade = false;
  for (let i = 1; i <= recent.length; i++) {
    if (i === recent.length || recent[i].truth !== recent[i - 1].truth) { seg(start, i, shade); shade = !shade; start = i; }
  }
  const m = inst ? inst.metrics : null;
  const known = (g) => !m || !m.mode || Math.floor((m.known ?? 0x1ffff) / 2 ** g) % 2 === 1;
  [['lda', 46], ['esn', 90]].forEach(([k, y]) => {
    recent.forEach((d, i) => {
      const kn = known(d.truth);
      ctx.fillStyle = kn ? (d[k] === d.truth ? css('--ok') : d[k] === HOLD ? '#8a9db1' : css('--bad'))
        : (d[k] === HOLD ? css('--ok') : css('--bad'));
      ctx.fillRect(lab + i * cw, y, cw - 1, 32);
    });
  });
}

window.addEventListener('resize', render);
connect();
render();
