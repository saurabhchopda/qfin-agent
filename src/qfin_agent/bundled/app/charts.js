import {format} from './table.js';

function svgNode(name, attrs, text = '') {
  const node = document.createElementNS('http://www.w3.org/2000/svg', name);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  node.textContent = text;
  return node;
}

function chart(title, height) {
  return svgNode('svg', {role: 'img', 'aria-label': title, viewBox: '0 0 480 ' + height});
}

// Only projection into screen coordinates uses floating point. Labels use the original cells.
export function quarterChart(record, metric) {
  const groups = record.windows.map(w => ({
    issuer: w.issuer_id,
    points: w.quarter_ends.map(end => record.cells.find(c => c.issuer_id === w.issuer_id &&
      c.metric_id === metric && c.basis === 'quarter' && c.end === end && c.status === 'available'))
  }));
  const values = groups.flatMap(g => g.points.filter(Boolean)).sort((a,b) => Number(a.value) - Number(b.value));
  if (!values.length) return null;
  const svg = chart('Quarterly results by company. Values and dates follow in the quarterly table.', 212);
  const low = Number(values[0].value), high = Number(values.at(-1).value);
  const count = Math.max(...groups.map(g => g.points.length));
  const x = i => 68 + i * 340 / Math.max(1,count-1);
  const y = c => low === high ? 100 : 174 - (Number(c.value)-low)*148/(high-low);
  for (const item of new Set([values[0],values.at(-1)])) {
    svg.append(svgNode('line',{x1:64,x2:412,y1:y(item),y2:y(item),class:'gridline'}),
      svgNode('text',{x:58,y:y(item)+4,'text-anchor':'end'},format(item.value,item.unit)));
  }
  for (let i=0; i<count; i++) {
    svg.append(svgNode('text',{x:x(i),y:201,'text-anchor':'middle'},i-count+1));
  }
  const labels = [];
  groups.forEach(({issuer,points}, index) => {
    const color = 'var(--series' + index + ')';
    let prev;
    points.forEach((point,i) => {
      if (point) {
        if (prev) svg.append(svgNode('line',{x1:x(i-1),x2:x(i),y1:y(prev),y2:y(point),stroke:color,'stroke-width':2.5}));
        const marker = svgNode('circle',{cx:x(i),cy:y(point),r:4,fill:color});
        marker.append(svgNode('title',{},[issuer,point.end,format(point.value,point.unit)].join(' · ')));
        svg.append(marker);
      }
      prev = point;
    });
    const last = points.filter(Boolean).at(-1);
    if (last) labels.push({issuer,color,top:y(last)});
  });
  let floor = 6;
  labels.sort((a,b) => a.top-b.top).forEach(({issuer,color,top},i) => {
    floor = Math.min(183 - (labels.length-1-i)*17,Math.max(floor+17,top));
    svg.append(svgNode('text',{x:418,y:floor+4,fill:color,'font-weight':'bold'},issuer));
  });
  return svg;
}

export function bridgeChart(rows) {
  const height = 42 + rows.length * 30;
  const svg = chart('Cost contributions in basis points. Data follow in the table.', height);
  const bound = Math.max(1,...rows.map(r => Math.abs(Number(r.contribution_bps))));
  rows.forEach((row,i) => {
    const span = Number(row.contribution_bps)*100/bound;
    const y = i*30 + 14;
    svg.append(svgNode('text',{x:3,y:y+11},row.title),
      svgNode('rect',{x:280+Math.min(0,span),y,width:Math.abs(span),height:14,rx:2,
        fill: span < 0 ? 'var(--loss)' : 'var(--gain)'}),
      svgNode('text',{x:477,y:y+11,'text-anchor':'end'},format(row.contribution_bps,'bps',true)));
  });
  svg.append(svgNode('line',{x1:280,x2:280,y1:6,y2:height-22,class:'axis'}),
    svgNode('text',{x:280,y:height-4,'text-anchor':'middle'},'0'));
  return svg;
}
