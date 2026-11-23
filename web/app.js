const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];
let CASES = [], cur = null;

async function boot() {
  const meta = await (await fetch('/api/health')).json();
  $('.sub').textContent =
    `${meta.cases_indexed} indexed petitions · ${meta.backend === 'EchoBackend'
      ? 'no language model configured — points are derived from measured corpus data'
      : 'language model: ' + meta.backend + ' (every citation verified before display)'}`;
  CASES = (await (await fetch('/api/cases?limit=500')).json()).cases;
  renderList();
  $('#q').oninput = e => renderList(e.target.value);
  $('#go').onclick = analyse;
  if (CASES.length) select(CASES[0].id);
}

function renderList(q = '') {
  const ql = q.toLowerCase();
  const items = CASES.filter(c => !ql ||
    c.title.toLowerCase().includes(ql) || c.court.toLowerCase().includes(ql));
  $('#list').innerHTML = items.slice(0, 200).map(c => `
    <button class="ci${cur && c.id === cur.id ? ' on' : ''}" data-id="${c.id}">
      <span class="ct">${c.title}</span>
      <span class="cm">${c.court} · ${c.sentences} sentences · recital ${Math.round(c.recital * 100)}%</span>
    </button>`).join('');
  $$('#list .ci').forEach(b => b.onclick = () => select(b.dataset.id));
}

async function select(id) {
  cur = await (await fetch('/api/cases/' + id)).json();
  renderList($('#q').value);
  renderCase();
  renderSimilar(cur.neighbours || []);
  $('#out').innerHTML = '';
  $('#panel').scrollTop = 0;
}

function renderCase() {
  const c = cur, f = c.cut;
  $('#meta').innerHTML = `<h2>${c.title}</h2>
    <div class="row">
      <span class="pill">${c.court}</span>
      <span class="pill">${c.disposal}</span>
      <span class="pill ${c.recital > 0.5 ? 'ok' : 'warn'}">recital ${Math.round(c.recital * 100)}%</span>
      <span class="pill">boundary at sentence ${f}</span>
    </div>`;
  $('#text').innerHTML = c.sents.map((s, i) =>
    `<p class="s ${i < f ? 'fa' : 're'}" id="s${i}"><b>${i}</b>${esc(s)}</p>`).join('');
  const nodes = $$('#text .s');
  if (nodes[f]) nodes[f].insertAdjacentHTML('beforebegin',
    '<div class="cutline"><span>court’s reasoning begins — withheld from analysis</span></div>');
}

// Outcome label, with where the label came from. Delhi publishes no
// disposition field, so `disposal` is blank for ~half the corpus; the label
// is what the user needs to see, and its provenance alongside it.
const OUTCOME_TEXT = {
  allowed: 'quashed',
  dismissed: 'refused',
  unclear: 'outcome not established',
};

function outcomeLabel(n) {
  const base = OUTCOME_TEXT[n.outcome] || 'outcome not established';
  if (n.outcome === 'unclear') return base;
  return n.outcome_source === 'court_recorded'
    ? `${base} (court record)`
    : `${base} (read from judgment)`;
}

function renderSimilar(neigh) {
  // Raw cosine is NOT shown: pairwise similarity in this corpus averages
  // 0.942, so "98% similar" would badly overstate the match. The percentile
  // against the corpus's own distribution is the honest figure.
  $('#sim').innerHTML = neigh.map(n => `
    <button class="sc" data-id="${n.case_id}">
      <span class="st">${esc(n.title)}</span>
      <span class="sm">${esc(n.court)} ${n.year ? n.year : ''} · ${esc(outcomeLabel(n))}
        · closer than ${(n.similarity_percentile ?? 0).toFixed(1)}% of case pairs</span>
    </button>`).join('');
  $$('#sim .sc').forEach(b => b.onclick = () => select(b.dataset.id));
}

async function analyse() {
  $('#go').disabled = true;
  $('#out').innerHTML = '<div class="note">Analysing the facts span…</div>';
  try {
    const r = await (await fetch('/api/analyse/case/' + cur.id, { method: 'POST' })).json();
    renderFindings(r);
  } catch (e) {
    $('#out').innerHTML = `<div class="note bad">Analysis failed: ${esc(e.message || e)}</div>`;
  }
  $('#go').disabled = false;
}

// How comparable cases went. Shown with its denominators, never as a bare
// percentage: a rate over 10 comparables is not the same claim as one over
// 200, and labels read from judgment text are not the same as court records.
function renderBaseRate(b) {
  if (!b) return '';
  let h = '<h3>How comparable cases went</h3>';
  if (b.allow_rate === null) {
    h += `<div class="gs">None of the ${b.n_retrieved} closest cases carries an
      established outcome, so no rate can be given. This is reported as unknown,
      not as zero.</div>`;
    return h;
  }
  const pct = Math.round(b.allow_rate * 100);
  const courts = Object.entries(b.by_court)
    .map(([c, d]) => `${esc(c)} ${d.allowed}/${d.allowed + d.dismissed}`).join(' · ');
  h += `<div class="gs ${b.reliable ? '' : 'bad'}">
    <b>${b.allowed} of ${b.n_labelled} quashed (${pct}%)</b>
    — out of ${b.n_retrieved} closest fact patterns${b.n_labelled < b.n_retrieved
      ? `, ${b.n_retrieved - b.n_labelled} of which have no established outcome` : ''}.
    <br>${courts}
    <br>Labels: ${b.court_recorded_labels} from court records,
    ${b.rule_derived_labels} read from the judgment text.
    ${(b.caveats || []).map(c => `<br>⚠ ${esc(c)}`).join('')}</div>`;
  return h;
}

function renderFindings(r) {
  let html = '<h3>Statutory ingredients</h3>';
  for (const f of r.findings || []) {
    const g = f.grounding, ok = g.verdict === 'verified';
    const cls = ['present', 'supported'].includes(f.value) ? 'yes'
              : ['absent', 'against'].includes(f.value) ? 'no' : 'unk';
    html += `<div class="ing ${cls}">
      <div class="ih"><span class="lab">${esc(f.label)}</span><span class="val">${esc(f.value)}</span></div>
      ${f.why ? `<div class="why">${esc(f.why)}</div>` : ''}
      ${ok
        ? `<div class="ev" data-i="${g.sentence_index}"><span class="tag">sentence ${g.sentence_index} — verified against the record</span>${esc(g.sentence_text)}</div>`
        : `<div class="ev nf"><span class="tag bad">${esc(g.reason)}</span></div>`}
    </div>`;
  }
  html += renderBaseRate(r.base_rate);
  const pct = Math.round((r.grounded_fraction ?? 0) * 100);
  html += `<div class="gs"><b>Grounding: ${pct}%</b> of positive findings carry a verified source sentence.
    Every citation is checked against the text before it is displayed; a finding whose citation
    fails verification is demoted to <i>unclear</i> rather than shown.
    ${(r.notes || []).map(n => `<br>${esc(n)}`).join('')}</div>`;
  $('#out').innerHTML = html;
  $$('#out .ev[data-i]').forEach(e => e.onclick = () => {
    const n = $('#s' + e.dataset.i);
    if (!n) return;
    $$('#text .s').forEach(x => x.classList.remove('hl'));
    n.classList.add('hl');
    n.scrollIntoView({ behavior: 'smooth', block: 'center' });
  });
}

const esc = s => String(s ?? '').replace(/[&<>"]/g, c =>
  ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

boot();
