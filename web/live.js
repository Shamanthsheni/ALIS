/* Live-case view: upload a case file, show what the corpus says about it.
 *
 * Presentation rules this file enforces, because they are the point of the
 * tool rather than decoration:
 *   - no rate without its denominator;
 *   - no point without the page it came from;
 *   - caveats shown with the number, not hidden behind a tooltip;
 *   - where something was not measured, say so instead of implying evidence.
 */
const $$l = (s, r = document) => r.querySelector(s);
const esc_ = (s) => String(s ?? '').replace(/[&<>"]/g,
  (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

let chosen = [];

/* ---------------------------------------------------------------- tabs */
document.querySelectorAll('.tab').forEach((t) => {
  t.onclick = () => {
    document.querySelectorAll('.tab').forEach((x) => x.classList.toggle('on', x === t));
    const live = t.dataset.view === 'live';
    $$l('#view-live').hidden = !live;
    $$l('#view-decided').hidden = live;
  };
});

/* ------------------------------------------------------------ file pick */
function showPicked() {
  $$l('#picked').innerHTML = chosen.map((f) =>
    `<div class="fitem">${esc_(f.name)} &middot; ${(f.size / 1024).toFixed(0)} KB</div>`).join('');
  $$l('#run').disabled = chosen.length === 0;
  $$l('#droptext').textContent = chosen.length
    ? `${chosen.length} file${chosen.length > 1 ? 's' : ''} selected — click to change`
    : 'Choose files, or drag them here';
}

$$l('#pick').onchange = (e) => { chosen = [...e.target.files]; showPicked(); };

const drop = $$l('#drop');
['dragenter', 'dragover'].forEach((ev) => drop.addEventListener(ev, (e) => {
  e.preventDefault(); drop.classList.add('over');
}));
['dragleave', 'drop'].forEach((ev) => drop.addEventListener(ev, (e) => {
  e.preventDefault(); drop.classList.remove('over');
}));
drop.addEventListener('drop', (e) => {
  chosen = [...(e.dataTransfer?.files || [])]; showPicked();
});

/* -------------------------------------------------------------- running */
function busy(msg) {
  $$l('#livehead').innerHTML = `<div class="note">${esc_(msg)}</div>`;
  $$l('#liveout').innerHTML = '';
}

async function post(url, body) {
  const r = await fetch(url, body ? { method: 'POST', body } : { method: 'POST' });
  if (!r.ok) {
    let d = ''; try { d = (await r.json()).detail || ''; } catch { /* ignore */ }
    throw new Error(d || `request failed (${r.status})`);
  }
  return r.json();
}

$$l('#run').onclick = async () => {
  if (!chosen.length) return;
  busy('Reading the documents. Scanned pages are rasterised and read by OCR, which takes a few seconds per page…');
  const fd = new FormData();
  chosen.forEach((f) => fd.append('files', f));
  try { render(await post('/api/analyse/casefile?k=40', fd)); }
  catch (e) { fail(e); }
};

$$l('#demo').onclick = async () => {
  busy('Loading the specimen case file…');
  try { render(await post('/api/analyse/specimen?k=40')); } catch (e) { fail(e); }
};

$$l('#demoscan').onclick = async () => {
  busy('Loading the scanned specimen. This page has no text layer, so it is being read by OCR…');
  try { render(await post('/api/analyse/specimen?k=40&scanned=true')); }
  catch (e) { fail(e); }
};

function fail(e) {
  $$l('#livehead').innerHTML =
    `<div class="note bad">Could not analyse this case file: ${esc_(e.message || e)}</div>`;
}

/* ------------------------------------------------------------ rendering */
function renderStratum(d) {
  const merits = d.stratum === 'merits';
  const title = merits
    ? 'Contested matter — no settlement evident'
    : 'Settlement route available';
  const body = merits
    ? 'Of 548 labelled corpus cases contested on merits, <b>47.8%</b> were quashed. '
      + 'The pooled figure of 78.5% is not the right comparison, because three '
      + 'quarters of it is settlement cases.'
    : 'This record mentions settlement, compromise or repayment. Of 1,766 labelled '
      + 'corpus cases of that kind, <b>88.1%</b> were quashed, against 47.8% of '
      + 'contested ones. This is usually the stronger route.';
  return `<div class="stratum ${merits ? 'merits' : 'settlement'}">
    <b>${esc_(title)}</b><br>${body}</div>`;
}

function renderFile(f) {
  if (!f || !f.documents) return '';
  const rows = f.documents.map((x) => {
    const bits = [`${x.pages} page${x.pages === 1 ? '' : 's'}`,
      `${x.sentences} sentences`];
    if (x.ocr_pages?.length) bits.push(`OCR on p.${x.ocr_pages.join(', ')}`);
    if (x.unreadable_pages?.length) bits.push(`unreadable p.${x.unreadable_pages.join(', ')}`);
    return `<div class="fitem"><b>${esc_(x.kind)}</b> — ${esc_(x.filename)}
      &middot; ${bits.map(esc_).join(' &middot; ')}</div>`;
  }).join('');
  return `<h3>Documents read</h3>${rows}`;
}

function renderRate(b) {
  if (!b) return '<h3>How comparable cases went</h3><p class="hint">No comparable cases were retrieved, so no rate is given.</p>';
  let h = '<h3>How comparable cases went</h3>';
  if (b.allow_rate === null) {
    h += `<div class="warnbox">None of the ${b.n_retrieved} closest cases has an
      established outcome, so no rate can be given. Reported as unknown, not as zero.</div>`;
    return h;
  }
  const courts = Object.entries(b.by_court || {})
    .map(([c, v]) => `${esc_(c)} ${v.allowed}/${v.allowed + v.dismissed}`).join(' &middot; ');
  h += `<div class="rate">
      <span class="big">${Math.round(b.allow_rate * 100)}%</span>
      <span class="of">quashed<br>${b.allowed} of ${b.n_labelled} comparable cases
        with a known outcome${b.n_labelled < b.n_retrieved
    ? `, from ${b.n_retrieved} retrieved` : ''}</span>
    </div>`;
  if (courts) h += `<p class="hint">By court: ${courts}</p>`;
  if (b.caveats?.length) {
    h += `<div class="warnbox">${b.caveats.map((c) => `&#9888; ${esc_(c)}`).join('<br>')}</div>`;
  }
  return h;
}

function argCard(a, cls) {
  return `<div class="arg ${cls}">
    <span class="basis">${esc_(a.basis)}</span>
    <div class="ap">${esc_(a.proposition)}</div>
    <span class="ac">${esc_(a.citation)}</span>
    ${a.quote ? `<div class="aq">${esc_(a.quote)}</div>` : ''}
    ${a.detail ? `<div class="ad">${esc_(a.detail)}</div>` : ''}
  </div>`;
}

function renderArgs(d) {
  const def = d.defence_arguments || [], pro = d.prosecution_arguments || [];
  if (!def.length && !pro.length) return '';
  return `<h3>What each side will argue</h3>
    <div class="cols">
      <div><p class="hint"><b>For the accused</b> — supporting quashing</p>
        ${def.map((a) => argCard(a, 'def')).join('') || '<p class="hint">No point met the evidence threshold.</p>'}</div>
      <div><p class="hint"><b>For the prosecution</b> — against quashing</p>
        ${pro.map((a) => argCard(a, 'pros')).join('') || '<p class="hint">No point met the evidence threshold.</p>'}</div>
    </div>`;
}

function renderGaps(g) {
  if (!g?.length) return '';
  return `<h3>Common in comparable cases, absent here</h3>
    <p class="hint">Features present in a quarter or more of the retrieved comparables that this record does not show. Not a defect list — a checklist of what to confirm.</p>
    ${g.map((x) => `<div class="gap"><b>${esc_(x.label)}</b>
      <div class="ad">Seen in ${Math.round(x.seen_in_pct * 100)}% of ${x.n_comparables} comparables. ${esc_(x.why)}</div></div>`).join('')}`;
}

function renderMarkers(m) {
  if (!m?.length) return '';
  return `<h3>Read from your record</h3>
    ${m.map((x) => `<div class="gap">
      <b>${esc_(x.label)}</b> <span class="basis">${esc_(x.citation)}</span>
      <div class="aq">${esc_(x.quote)}</div>
      <div class="ad">${x.delta === null
    ? 'Association with outcome not measured in this stratum.'
    : `Comparable cases with this feature: ${Math.round(x.allow_rate_present * 100)}% quashed `
      + `(n=${x.n_present})${x.circular ? ' — reflects how such orders are written, not offered as predictive' : ''}`
      + `${x.scoreable ? '' : x.circular ? '' : ', not established in this stratum'}`}</div>
    </div>`).join('')}`;
}

function renderComparables(list) {
  if (!list?.length) {
    $$l('#livesim').innerHTML = '<p class="hint">No comparable cases retrieved.</p>';
    return;
  }
  const label = { allowed: 'quashed', dismissed: 'refused', unclear: 'outcome not established' };
  $$l('#livesim').innerHTML = list.slice(0, 12).map((n) => `
    <div class="sc" style="cursor:default">
      <span class="st">${esc_(n.title)}</span>
      <span class="sm">${esc_(n.court)} ${n.year || ''} &middot;
        ${esc_(label[n.outcome] || n.outcome)}
        ${n.outcome !== 'unclear' ? `(${n.outcome_source === 'court_recorded' ? 'court record' : 'read from judgment'})` : ''}
        &middot; closer than ${(n.similarity_percentile ?? 0).toFixed(1)}% of case pairs</span>
    </div>`).join('');
}

function render(d) {
  if (d.error) { fail(new Error(d.error)); return; }
  $$l('#livehead').innerHTML = renderStratum(d);
  $$l('#liveout').innerHTML = [
    renderRate(d.base_rate),
    renderArgs(d),
    renderGaps(d.record_gaps),
    renderMarkers(d.markers),
    renderFile(d.file),
    d.notes?.length
      ? `<div class="gs">${d.notes.map((n) => esc_(n)).join('<br><br>')}</div>` : '',
  ].join('');
  renderComparables(d.comparables);
}

showPicked();
