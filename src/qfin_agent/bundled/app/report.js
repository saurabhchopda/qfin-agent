import {el, button, label, format, table, valueButton, metricTable, panel} from './table.js';
import {createTrace, filingLink} from './trace.js';
import {quarterChart, bridgeChart} from './charts.js';

function rankTable(record, rank, trace) {
  const changes = record.intent.conditions.filter(c => c.metric_id !== rank.metric_id);
  const rows = rank.rows.map(row => {
    const cells = record.cells.filter(c => c.issuer_id === row.issuer_id);
    const objective = cells.find(c => c.cell_id === row.cell_id);
    const measure = key => cells.find(c => c.metric_id === rank.metric_id && c.basis === key);
    const extra = changes.map(test => valueButton(cells.filter(c => c.metric_id === test.metric_id &&
      c.basis === (record.intent.window.kind === 'latest_quarter' ? 'yoy' : 'change')).at(-1), trace));
    const history = rank.rows.some(r => record.cells.find(c => c.cell_id === r.cell_id)?.basis === 'change');
    const levels = history ? ['ttm_prior','ttm'].map(k => valueButton(measure(k), trace)) : [];
    const firm = el('span','firm',row.issuer_id);
    firm.prepend(el('span','position',row.position || '–'));
    return [firm,...levels,valueButton(objective,trace), ...extra, row.reason];
  });
  const basis = record.cells.find(c => c.cell_id === rank.rows.find(r => r.cell_id)?.cell_id)?.basis;
  const levels = basis === 'change' ? ['Prior 4Q','Latest 4Q'] : [];
  return table(['Company', ...levels, label(basis || rank.metric_id),
    ...changes.map(c => label(c.metric_id) + ' change'), 'Eligibility'],rows,rank.definition);
}

function periodTable(record, trace, metric) {
  const series = panel('Quarterly data and year-over-year changes');
  const rows = [];
  for (const w of record.windows) {
    const cells = record.cells.filter(c => c.issuer_id === w.issuer_id && c.metric_id === metric);
    w.quarter_ends.forEach((end,i) => {
      const find = basis => cells.find(c => c.basis === basis && c.end === end);
      rows.push([w.issuer_id, end, String(w.weeks[i]), valueButton(find('quarter'),trace),
        valueButton(find('yoy'),trace)]);
    });
  }
  series.append(table(['Company','End','Weeks','Quarter','Year over year'],rows,label(metric)));
  return series;
}

function quarterly(record, trace) {
  const section = el('section', 'visual');
  const select = el('select');
  select.setAttribute('aria-label','Quarterly measure');
  for (const metric of record.intent.metrics) select.add(new Option(label(metric), metric));
  select.value = record.intent.objective || record.intent.metrics[0];
  const body = el('div');
  function plot() {
    const chart = quarterChart(record,select.value);
    body.replaceChildren(chart || el('p','note','No comparable quarterly series.'),
      el('p','note','Quarter position relative to the latest aligned period.'),periodTable(record,trace,select.value));
  }
  select.onchange = plot;
  plot();
  section.append(el('h3','','Quarterly trend'),select,body);
  return section;
}

function bridgePanel(record, trace) {
  const section = el('section','visual');
  const select = el('select');
  select.setAttribute('aria-label','Margin bridge');
  record.bridges.forEach((bridge,i) => select.add(new Option(bridge.subject +
    (bridge.kind === 'over_time' ? ' · over time' : ' vs ' + bridge.baseline), String(i))));
  const body = el('div');
  function plot() {
    const bridge = record.bridges[select.selectedIndex];
    const names = {cost_of_revenue:'Gross margin effect', general_administrative:'G&A', selling_general_administrative:'SG&A',
      selling_marketing:'Sales & marketing', research_development:'R&D'};
    const rows = bridge.rows.map(row => ({...row,title:names[row.line] || label(row.line)}));
    rows.push({title:'Other operating lines', contribution_bps:bridge.other_bps, node_id:bridge.other_node_id});
    const show = (key,title,value) => {
      const node = record.nodes[key];
      if (!node) return format(value,'bps',true);
      return button(format(value,'bps',true),() => trace({...node, metric_id:title,
        issuer_id:bridge.subject}), 'value');
    };
    const details = panel('Contribution details');
    details.append(table(['Operating line','Contribution'], rows.map(r =>
      [r.title,show(r.node_id,r.title,r.contribution_bps)]),'Operating margin contributions'));
    const total = el('p','note','Margin difference ');
    total.append(show(bridge.total_node_id,'Operating margin difference',bridge.total_bps));
    body.replaceChildren(bridgeChart(rows),total,details);
    if (!bridge.complete) body.append(el('p','note','Partial bridge. Other operating lines are not separately mapped.'));
  }
  select.onchange = plot;
  plot();
  section.append(el('h3','','Operating margin bridge'), select, body);
  return section;
}

export function renderComparison(root, record, formulas = {}, retry = null) {
  root.replaceChildren();
  const trace = createTrace(root, record, formulas);
  const result = record.conclusion;
  const heading = el('section', 'result-head');
  const status = el('div','kicker',label(record.status) + ' / ' + label(result.strength || result.kind));
  heading.append(status,el('h2','',result.headline));
  if (result.detail && result.detail !== record.intent.reading) heading.append(el('p','',result.detail));
  const reading = el('p','reading','Read as · ' + record.intent.reading);
  if (retry) reading.append(button('Change',() => retry(null),'text-action'));
  root.append(reading, heading);
  if (['clarify','abstain'].includes(record.status)) {
    const actions = el('div','actions');
    for (const option of record.intent.options) {
      if (retry) actions.append(button(label(option), () => retry(option),'outline'));
      else actions.append(el('span','',label(option)));
    }
    root.append(actions);
  }
  for (const rank of record.rankings) {
    const title = result.headline.includes(rank.definition) ? label(rank.metric_id)+' ranking' : rank.definition;
    root.append(el('h3','',title), rankTable(record,rank,trace));
  }
  if (record.windows.length) {
    const windows = el('div','calendars');
    for (const w of record.windows) {
      const start = record.cells.find(c => c.issuer_id === w.issuer_id &&
        c.basis === 'quarter' && c.end === w.quarter_ends[0])?.start;
      const text = el('div','note');
      text.append(el('b','',w.issuer_id+' '), (start || w.quarter_ends[0]) + ' – ' + w.quarter_ends.at(-1),
        el('div','','Weeks · ' + w.weeks.join(' / ')));
      if (w.newer_quarter_excluded) text.append('Excluded newer quarter ' + w.newer_quarter_excluded);
      windows.append(text);
    }
    root.append(windows);
  }
  if (record.cells.length) {
    const measures = panel('Financial measures',!record.rankings.length || Boolean(record.intent.theme));
    measures.append(metricTable(record,trace));
    const plots = el('div','plots');
    plots.append(quarterly(record,trace));
    if (record.bridges.length) plots.append(bridgePanel(record,trace));
    root.append(measures,plots);
  }
  const challenges = el('section','challenge');
  if (record.challenges.length) challenges.append(el('h3','','What challenges this conclusion'));
  for (const item of record.challenges) {
    const p = el('p');
    p.append(el('strong','',label(item.test)+' · '),item.finding);
    challenges.append(p);
  }
  root.append(challenges);
  const commentary = record.claims.filter(c => c.kind === 'commentary' && c.status !== 'withdrawn');
  if (commentary.length) root.append(el('h3','','Management commentary'));
  for (const claim of commentary) {
    const section = el('blockquote');
    section.append(el('b','',claim.status === 'related' ? 'Related text · scope unverified' : 'Reconciled commentary'),
      el('p','',claim.text));
    for (const id of claim.passage_ids) {
      const p = record.passages[id];
      section.append(p.issuer_id+' · '+(p.form.startsWith('10-K') ? 'Year' : 'Quarter')+' ended '+p.period_end+' · ',filingLink(p));
    }
    root.append(section);
  }
  const notes = [...record.failures.map(f => f.issuer_id + ' · ' + f.detail),...record.limitations];
  const gaps = record.cells.filter(c => c.gap);
  if (notes.length || gaps.length) {
    const limits = panel('Gaps and limitations',true);
    for (const note of notes) limits.append(el('p','',note));
    for (const gap of new Set(gaps.map(c => c.issuer_id+' · '+label(c.metric_id)+' · '+c.gap.detail))) {
      limits.append(el('p','note',gap));
    }
    root.append(limits);
  }
  const sources = panel('SEC filings');
  const unique = new Map(Object.values(record.facts).concat(Object.values(record.passages)).map(f => [f.accession,f]));
  for (const f of unique.values()) {
    const p = el('p','note',f.issuer_id + ' · ');
    p.append(filingLink(f),' · First usable ' + f.available_at);
    sources.append(p);
  }
  if (unique.size) root.append(sources);
  const checks = panel('How it was checked');
  for (const check of record.checks) checks.append(el('p','',label(check.check)+' · '+label(check.status)+' · '+check.detail));
  for (const event of record.events) checks.append(el('p','note',label(event.role)+' / '+event.action+' · '+event.detail));
  checks.append(el('pre','',JSON.stringify(record.versions,null,2)));
  root.append(checks,el('p','note',record.comparison_id+' · '+record.mode+' · As of '+record.request.as_of));
}
