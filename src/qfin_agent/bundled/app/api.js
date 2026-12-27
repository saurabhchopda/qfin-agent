export async function api(path, options = {}) {
  const response = await fetch('/v1/' + path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.message + ' · Trace ' + data.trace_id);
  return data;
}

export async function pages(path) {
  const rows = [];
  let marker = '';
  do {
    const page = await api(path + '?limit=100' + (marker ? '&before=' + encodeURIComponent(marker) : ''));
    rows.push(...page);
    const last = page.at(-1);
    marker = page.length === 100 ? last.comparison_id || last.run_id : '';
  } while (marker);
  return rows;
}
