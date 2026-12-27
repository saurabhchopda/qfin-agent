import {api, pages} from './api.js';
import {el, button, label, panel, table} from './table.js';
import {renderComparison} from './report.js';

const $ = id => document.getElementById(id);
const form = document.querySelector('form');
let issuers = [], metrics = [], selected = [], controller, generation = 0;
const question = $('question');
const date = $('as-of');
const submit = form.querySelector('[type=submit]');
const fail = e => { $('problem').textContent = e.name === 'AbortError' ? '' : e.message; };

function chips() {
  $('selected').replaceChildren(...selected.map(key => button(key+' ×', () => {
    selected = selected.filter(i => i !== key);
    chips();
  })));
  $('add').replaceChildren(new Option('+ Company',''));
  for (const item of issuers) {
    if (!selected.includes(item.issuer_id)) $('add').add(new Option(item.issuer_id,item.issuer_id));
  }
  $('add').disabled = selected.length >= 5;
}

$('add').onchange = () => {
  if ($('add').value) selected.push($('add').value);
  chips();
};
question.oninput = () => { selected = []; chips(); };
$('cancel').onclick = () => controller?.abort();

function show(record) {
  const key = record.comparison_id;
  const req = record.request;
  question.value = req.question;
  date.value = new Intl.DateTimeFormat('en-CA', {timeZone:'America/New_York',year:'numeric',
    month:'2-digit',day:'2-digit'}).format(new Date(req.as_of));
  $('commentary').checked = req.commentary;
  selected = record.intent.issuers.slice();
  chips();
  const retry = option => {
    if (!option) { question.focus(); return; }
    if (metrics.some(m => m.metric_id === option)) {
      question.value = 'Compare ' + label(option).toLowerCase();
      return run({metrics:[option]});
    }
    if (issuers.some(e => e.issuer_id === option)) {
      if (!selected.includes(option)) selected.push(option);
      chips();
      if (selected.length >= 2) run();
      return;
    }
    question.value = question.value.replace(/(?:last|past|latest)\s+\w+\s+quarters?/i, '');
    run({window:{kind:option,quarters:['ttm','latest_quarter'].includes(option) ? 4 : 8}});
  };
  renderComparison($('result'),record,Object.fromEntries(metrics.map(m => [m.metric_id,m.formula])),retry);
  $('actions').replaceChildren();
  for (const ext of ['html','md']) {
    const link = el('a','download',ext === 'html' ? 'Export HTML' : 'Markdown');
    link.href = '/v1/comparisons/' + key + '/report.' + ext;
    link.download = key + '.' + ext;
    $('actions').append(link);
  }
}

async function run(fields = {}) {
  if (submit.disabled || !form.reportValidity()) return;
  const handle = new AbortController();
  controller = handle;
  submit.disabled = true;
  $('cancel').hidden = false;
  $('problem').textContent = '';
  $('status').textContent = 'Comparing…';
  const timer = setTimeout(() => {
    $('status').textContent = 'Comparing ' + (selected.length || 'selected') + ' companies…';
  },1000);
  try {
    const data = await api('comparisons',{method:'POST',headers:{'Content-Type':'application/json'},
      signal:handle.signal,body:JSON.stringify({question:question.value, as_of:date.value,
        issuers:selected, commentary:$('commentary').checked,...fields})});
    history.pushState(null,'','#/c/'+data.record.comparison_id);
    show(data.record);
  } catch (e) {
    fail(e);
  } finally {
    clearTimeout(timer);
    $('status').textContent = '';
    submit.disabled = false;
    $('cancel').hidden = true;
  }
}
form.onsubmit = event => { event.preventDefault(); run(); };

async function library(root) {
  const rows = (await Promise.all([pages('comparisons'),pages('runs')])).flat()
    .sort((a,b) => b.as_of.localeCompare(a.as_of));
  const filter = el('input');
  filter.placeholder = 'Filter by company or question';
  filter.className = 'filter';
  filter.type = 'search';
  filter.setAttribute('aria-label',filter.placeholder);
  const results = el('div');
  root.append(filter,results);
  function update() {
    results.replaceChildren();
    for (const r of rows) {
      if (!JSON.stringify(r).toLowerCase().includes(filter.value.trim().toLowerCase())) continue;
      const item = el('p','card');
      const link = el('a','',r.headline || r.question);
      link.href = r.comparison_id ? '#/c/' + r.comparison_id : '/archive#' + r.run_id;
      item.append(link,el('p','note',r.as_of + ' · ' + r.status),el('div','',r.question));
      results.append(item);
    }
    if (!results.childElementCount) results.append(el('p','note','No matching research.'));
  }
  filter.oninput = update;
  update();
}

function companies(root) {
  root.append(el('p','note','Add a company locally with qfin-agent ingest --cik NUMBER.'));
  for (const e of issuers) {
    const section = panel(e.issuer_id+' · '+e.name);
    const content = el('div');
    section.append(el('p','note','Latest quarter '+(e.latest_quarter || 'unavailable')+' · Fiscal year end '+
      (e.fiscal_year_end.replace(/^(\d\d)(\d\d)$/, '$1-$2') || 'unknown')+' · '+e.filing_count+' filings · '+e.passage_count+' passages'),content);
    section.ontoggle = async () => {
      if (!section.open || content.childElementCount) return;
      try {
        const coverage = await api('issuers/'+e.cik+'/coverage');
        content.append(table(['Metric','Availability','Reason'],coverage.cells.map(c =>
          [label(c.metric_id),label(c.status),c.gap?.detail || '—']),'Coverage'));
        const details = panel('Quality findings');
        for (const finding of coverage.findings) details.append(el('p','note',label(finding.code)+' · '+finding.detail));
        content.append(details);
      } catch (e) { fail(e); }
    };
    root.append(section);
  }
}

async function route() {
  const token = ++generation;
  controller?.abort();
  $('problem').textContent = '';
  const [,view,id] = location.hash.split('/');
  const screen = ['companies','library','metrics'].includes(view) ? view : 'compare';
  document.querySelectorAll('nav a').forEach(link => {
    if (link.hash === '#/'+screen) link.setAttribute('aria-current','page');
    else link.removeAttribute('aria-current');
  });
  $('compare').hidden = screen !== 'compare';
  $('browse').hidden = screen === 'compare';
  const root = el('div');
  $('browse').replaceChildren(root);
  root.append(el('h1','',label(screen)));
  if (screen === 'library') await library(root);
  else if (screen === 'companies') companies(root);
  else if (screen === 'metrics') {
    const cards = el('div','cards');
    for (const m of metrics) {
      const card = el('article','card');
      card.append(el('h3','',m.label),el('p','',m.formula),el('p','note',m.limitations.join(' ')));
      cards.append(card);
    }
    root.append(cards);
  } else if (view === 'c' && id) {
    const result = await api('comparisons/'+encodeURIComponent(id));
    if (token === generation) show(result.record);
  } else {
    $('actions').replaceChildren();
    $('result').replaceChildren();
  }
}

async function start() {
  [issuers,metrics] = await Promise.all([api('issuers'),api('metrics')]);
  const days = issuers.map(e=>e.latest_filing).filter(Boolean).sort();
  $('through').textContent = days.length ? 'Filings through '+days.at(-1) : '';
  question.value = 'Compare Microsoft, Alphabet and Meta over the last eight comparable quarters. Which company improved operating margin the most while increasing capital expenditure?';
  date.value = '2026-12-27';
  selected = ['MSFT','GOOGL','META'];
  chips();
  window.addEventListener('hashchange',() => route().catch(fail));
  await route();
}
start().catch(fail);
