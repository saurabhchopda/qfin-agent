// Construct DOM nodes only. Filing prose and questions are always plain text.
export function el(tag, cls = '', text = '') {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  node.textContent = text;
  return node;
}

export function button(label, run, cls = '') {
  const node = el('button', cls, label);
  node.type = 'button';
  node.addEventListener('click', run);
  return node;
}

export function label(id) {
  if (id === 'rnd_intensity') return 'R&D intensity';
  return (id.charAt(0).toUpperCase() + id.slice(1)).replaceAll('_', ' ');
}

// Intl accepts decimal strings. Formatting must agree with the Python display policy.
export function format(value, unit, signed = false) {
  const digits = ['USD', 'bps'].includes(unit) ? 1 : 2;
  const options = {
    minimumFractionDigits: digits, maximumFractionDigits: digits,
    signDisplay: signed ? 'exceptZero' : 'auto', roundingMode: 'halfExpand'
  };
  if (unit === 'fraction') options.style = 'percent';
  if (unit === 'USD') Object.assign(options, {style: 'currency', currency: 'USD', notation: 'compact'});
  return new Intl.NumberFormat('en-US', options).format(value) + ({bps: ' bps', times: '×'}[unit] || '');
}

export function table(headers, rows, title) {
  const wrap = el('div', 'table-wrap');
  wrap.tabIndex = 0;
  wrap.setAttribute('role', 'region');
  wrap.setAttribute('aria-label', title);
  const result = el('table');
  const head = result.createTHead().insertRow();
  for (const name of headers) {
    const th = el('th', '', name);
    th.scope = 'col';
    head.append(th);
  }
  const body = result.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    row.forEach((item, index) => {
      const td = el(index ? 'td' : 'th');
      if (index === 0) td.scope = 'row';
      td.append(item);
      tr.append(td);
    });
  }
  wrap.append(result);
  return wrap;
}

export function valueButton(cell, trace) {
  if (!cell) return 'Outside window';
  if (cell.gap) {
    const reason = cell.gap.detail;
    const gap = button(cell.gap.code === 'NOT_REPORTED' ? 'Not reported' : 'Not comparable',
      () => trace(cell), 'gap');
    gap.title = reason;
    gap.setAttribute('aria-description', reason);
    const wrap = el('span', 'gap-hint');
    wrap.append(gap, el('span', 'reason', reason));
    return wrap;
  }
  const signed = ['change','endpoint','yoy'].includes(cell.basis);
  const field = button(format(cell.value, cell.unit, signed), () => trace(cell), 'value');
  field.title = [cell.issuer_id, label(cell.metric_id), cell.end, ...cell.flags.filter(f => !f.startsWith('per_week_growth:')).map(label)].join(' · ');
  return field;
}

export function metricTable(record, trace) {
  const quarter = record.intent.window.kind === 'latest_quarter';
  const rows = [];
  for (const key of record.intent.metrics) {
    for (const w of record.windows) {
      const cells = record.cells.filter(c => c.metric_id === key && c.issuer_id === w.issuer_id);
      if (!cells.length) continue;
      const take = basis => cells.filter(c => c.basis === basis).at(-1);
      const headline = quarter ? take('quarter') : take('ttm') || take('instant');
      const columns = quarter ? [headline, take('yoy')] : [take('ttm_prior'), headline, take('change')];
      const fields = columns.map(c => valueButton(c, trace));
      const change = columns.at(-1);
      const weekly = change?.flags.find(f => f.startsWith('per_week_growth:'));
      if (weekly) {
        const node = record.nodes[weekly.split(':')[1]];
        const cell = el('div');
        cell.append(fields.pop(), el('small','note','Growth per week'),
          button(format(node.value, node.unit, true), () => trace({...node, metric_id:node.label,
            issuer_id:w.issuer_id}), 'value weekly'));
        fields.push(cell);
      }
      rows.push([w.issuer_id, label(key), ...fields, w.quarter_ends.at(-1)]);
    }
  }
  const periods = quarter ? ['Latest quarter', 'Year over year'] : ['Prior 4Q', 'Latest 4Q', 'Change'];
  return table(['Company', 'Measure', ...periods, 'Period end'], rows, 'Financial measures');
}

export function panel(title, open = false) {
  const section = el('details', 'panel');
  section.open = open;
  section.append(el('summary', '', title));
  return section;
}
