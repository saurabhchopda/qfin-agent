import {el, button, label, format} from './table.js';

export function filingLink(card) {
  const link = el('a', 'source', card.form + ' · ' + card.accession);
  if (/^https:\/\/www\.sec\.gov\/Archives\/edgar\/data\/[\w./-]+$/.test(card.url)) {
    link.href = card.url;
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    link.title = 'Open filing on SEC';
  }
  return link;
}

export function createTrace(root, record, formulas) {
  const dialog = el('dialog', 'trace');
  dialog.setAttribute('aria-label', 'Calculation and filing details');
  root.append(dialog);
  let opener;
  dialog.addEventListener('close', () => opener?.focus());
  return cell => {
    opener = document.activeElement;
    dialog.replaceChildren(button('Close ×', () => dialog.close(), 'close'),
      el('div', 'kicker', cell.issuer_id + ' / Evidence'),
      el('h2', '', label(cell.metric_id)),
      el('p', 'dates', (cell.start ? cell.start + ' to ' : '') + cell.end));
    const w = record.windows.find(item => item.issuer_id === cell.issuer_id);
    if (w) dialog.append(el('p','note','Quarter lengths in weeks · ' + w.weeks.join(' / ')));
    if (cell.gap) {
      dialog.append(el('h3','',label(cell.gap.code.toLowerCase())),el('p','',cell.gap.detail));
    } else {
      const node = record.nodes[cell.node_id];
      dialog.append(el('strong','figure',format(node.value,node.unit)), el('h3','','Formula'),
        el('p','',formulas[cell.metric_id] || node.label));
      if (cell.flags?.length) dialog.append(el('p','note',cell.flags.map(f => f.startsWith('per_week_growth:') ? 'Growth per week' : label(f)).join(' · ')));
      dialog.append(el('h3','','Calculation steps'));
      const seen = new Set();
      const step = (key, parent) => {
        if (seen.has(key)) return;
        seen.add(key);
        const n = record.nodes[key];
        const group = el('div','step');
        group.append(el('b','',n.label),el('div','digits',n.value + ' ' + n.unit),
          el('small','',(n.start ? n.start + ' to ' : '') + n.end));
        if (n.fact_id) {
          const fact = record.facts[n.fact_id];
          group.append(el('div','',fact.tag),filingLink(fact),el('small','','Filed ' + fact.filed_on),
            el('small','','First usable ' + fact.available_at));
        } else {
          group.append(el('div','op',label(n.op)));
          for (const input of n.inputs) step(input,group);
        }
        parent.append(group);
      };
      step(cell.node_id, dialog);
      for (const flag of cell.flags || []) {
        if (flag.startsWith('per_week_growth:')) step(flag.split(':')[1], dialog);
      }
    }
    dialog.showModal();
    dialog.scrollTop = 0;
  };
}
