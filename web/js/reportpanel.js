'use strict';
// The run's local storm reports (arhtmodelviewer/reports.py): every LSR as the NWS office would issue it (newest
// first, by kind), the selected one's product text, and the Public Information Statements (peak measured gusts,
// rainfall totals, a summary of the reports).  Opened from the toolbar's "Reports" button or by clicking a report's
// dot on the map.  Also: ReportDots, the map's SPC-coloured report symbols.  Local addition.
const ReportPanel = (() => {
  const $ = id => document.getElementById(id);
  const KIND = { tornado: 'Tornado', hail: 'Hail', wind: 'Wind', flood: 'Flood' };
  let list = [], pns = [], current = null, mode = 'lsr', timer = null;
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

  function build() {
    if ($('rpOverlay')) return;
    const d = document.createElement('div');
    d.id = 'rpOverlay'; d.className = 'modal hidden'; d.setAttribute('role', 'dialog');
    d.innerHTML = `<div class="modal-box wp-box">
      <div class="modal-head"><b>Storm reports</b><span id="rpTitle" class="meta"></span><span class="grow"></span>
        <select id="rpKind" title="Which reports to list"><option value="">All reports</option>
          <option value="tornado">Tornado</option><option value="hail">Hail</option><option value="wind">Wind</option>
          <option value="flood">Flood / rain</option></select>
        <button id="rpPnsBtn" title="The Public Information Statements: peak measured gusts and rainfall totals">PNS</button>
        <button id="rpCopy" title="Copy this product's text">Copy</button>
        <button id="rpClose" class="icon" title="Close (Esc)" aria-label="Close">✕</button></div>
      <div class="wp-body"><div id="rpList" class="wp-list"></div>
        <pre id="rpText" class="wp-text">Pick a report on the left.</pre></div>
      <div class="modal-foot"><span class="hint">Reports come in from spotters, amateur radio, emergency managers, law
        enforcement, the public and ASOS/AWOS stations a few minutes after each event, where people are to see it.
        M = measured, E = estimated. Saved in the run's folder (output\\runs\\&lt;run&gt;\\reports), and in GR2Analyst
        as the lsr.txt placefile.</span></div></div>`;
    document.body.appendChild(d);
    $('rpClose').onclick = close;
    $('rpKind').onchange = render;
    $('rpPnsBtn').onclick = () => { mode = 'pns'; render(); showPns(); };
    $('rpCopy').onclick = async () => {
      try { await navigator.clipboard.writeText($('rpText').textContent); $('rpCopy').textContent = 'Copied!'; }
      catch (e) { $('rpCopy').textContent = 'Select and Ctrl+C'; }
      setTimeout(() => { $('rpCopy').textContent = 'Copy'; }, 1500);
    };
    d.addEventListener('mousedown', e => { if (e.target === d) close(); });
    document.addEventListener('keydown', e => { if (e.code === 'Escape' && !d.classList.contains('hidden')) close(); });
  }

  async function load() {
    try { list = await (await fetch('/api/reports')).json(); } catch (e) { list = []; }
    try { pns = await (await fetch('/api/reports/pns')).json(); } catch (e) { pns = []; }
    render();
    if (mode === 'pns') showPns(true);
  }

  function counts() {
    const c = { tornado: 0, hail: 0, wind: 0, flood: 0 };
    list.forEach(r => { c[r.group] = (c[r.group] || 0) + 1; });
    return Object.entries(c).filter(([, n]) => n).map(([k, n]) => `${n} ${KIND[k].toLowerCase()}`).join(', ');
  }

  function render() {
    const kind = $('rpKind').value;
    const shown = list.filter(r => !kind || r.group === kind).sort((a, b) => b.t_arr - a.t_arr);
    $('rpTitle').textContent = list.length ? `${list.length} this run: ${counts()}` : 'none yet';
    $('rpList').innerHTML = shown.map(r => `<div class="wp-item${r.id === current && mode === 'lsr' ? ' sel' : ''}" data-id="${r.id}">
        <span class="rp-sym">${ReportDots.svg(r)}</span>
        <div><b>${esc(r.event)}</b> ${r.magtxt ? `<span class="rp-mag">${esc(r.magtxt)}</span>` : ''}<br>
        <span class="meta">${esc(r.city)} ${esc(r.st)} · ${esc(r.source.toLowerCase())} · ${esc(ReportDots.when(r))}</span></div></div>`).join('')
      || `<div class="hint">${list.length ? 'None of that kind.' : 'No storm reports this run yet. They come in a few minutes after the storms hit towns.'}</div>`;
    $('rpList').querySelectorAll('.wp-item').forEach(el => el.onclick = () => show(+el.dataset.id));
    $('rpPnsBtn').classList.toggle('active', mode === 'pns');
  }

  async function show(id) {
    mode = 'lsr'; current = id;
    render();
    $('rpText').textContent = 'Reading…';
    try {
      const r = await fetch('/api/reports/text?id=' + id);
      $('rpText').textContent = r.ok ? await r.text() : 'No text for this report.';
    } catch (e) { $('rpText').textContent = 'Could not read it: ' + e.message; }
  }

  function showPns(quiet) {
    const last = pns[pns.length - 1];
    const pick = pns.map(p => `<option value="${p.n}">#${p.n}${p.final ? ' (final)' : ''}</option>`).join('');
    const head = `<div class="rp-pnsbar">${pns.length ? `<select id="rpPnsPick">${pick}</select>` : ''}
      <button id="rpPnsNow" title="Write a preliminary PNS now, from what has been measured so far">Issue preliminary PNS now</button>
      <span class="hint">One goes out by itself an hour of model time after the last report, and a final one when the run stops.</span></div>`;
    const keep = quiet && $('rpPnsPick') ? +$('rpPnsPick').value : null;
    $('rpText').innerHTML = head + `<div id="rpPnsText">${last ? '' : 'No Public Information Statement yet.'}</div>`;
    const put = n => { const p = pns.find(q => q.n === n); $('rpPnsText').textContent = p ? p.text : ''; };
    if (last) { const n = keep && pns.some(p => p.n === keep) ? keep : last.n; $('rpPnsPick').value = n; put(n); $('rpPnsPick').onchange = () => put(+$('rpPnsPick').value); }
    $('rpPnsNow').onclick = async () => {
      $('rpPnsNow').disabled = true;
      try {
        const r = await fetch('/api/reports/pns', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
        if (!r.ok) throw new Error(await r.text());
        pns = (await r.json()).pns; showPns();
      } catch (e) { alert('PNS: ' + e.message); $('rpPnsNow').disabled = false; }
    };
  }

  async function open(id) {
    build();
    $('rpOverlay').classList.remove('hidden');
    await load();
    if (id != null) show(id);
    else if (mode === 'lsr' && current == null && list.length) show(list.slice().sort((a, b) => b.t_arr - a.t_arr)[0].id);
    clearInterval(timer);
    timer = setInterval(() => { if (!$('rpOverlay').classList.contains('hidden')) load(); }, 10000);
  }

  function close() { const d = $('rpOverlay'); if (d) d.classList.add('hidden'); clearInterval(timer); }

  return { open, close };
})();

// the reports on the map: SPC's colours (tornado red, hail green, wind blue; measured gusts squares, 2"+ hail and
// 75 mph+ winds black; flash flood and heavy rain diamonds), as the lsr.txt placefile draws them
const ReportDots = (() => {
  function style(r) {
    if (r.code === 'TOR') return ['circle', '#ff0000', '#000'];
    if (r.code === 'HAIL') return r.mag >= 2 ? ['triangle', '#000', '#00e600'] : ['circle', '#00c800', '#000'];
    if (r.code === 'WGST' || r.code === 'NWGST') return r.mag >= 75 ? ['square', '#000', '#3c8cff'] : ['square', '#1e64ff', '#000'];
    if (r.code === 'WDMG') return r.mag >= 75 ? ['square', '#000', '#3c8cff'] : ['circle', '#1e64ff', '#000'];
    if (r.code === 'FFLD') return ['diamond', '#009678', '#000'];
    return ['diamond', '#78e678', '#000'];
  }
  function path(g, shape, x, y, s) {
    g.beginPath();
    if (shape === 'circle') g.arc(x, y, s, 0, 7);
    else if (shape === 'square') g.rect(x - s * 0.9, y - s * 0.9, s * 1.8, s * 1.8);
    else if (shape === 'diamond') { g.moveTo(x, y - s * 1.15); g.lineTo(x + s * 1.15, y); g.lineTo(x, y + s * 1.15); g.lineTo(x - s * 1.15, y); g.closePath(); }
    else { g.moveTo(x, y - s * 1.2); g.lineTo(x + s * 1.1, y + s * 0.8); g.lineTo(x - s * 1.1, y + s * 0.8); g.closePath(); }
  }
  function draw(g, m, list) {
    g.save();
    for (const r of list) {
      const [x, y] = m.toScreen(r.x, r.y);
      const [shape, fill, edge] = style(r);
      path(g, shape, x, y, 5.5);
      g.fillStyle = fill; g.fill(); g.lineWidth = 1.6; g.strokeStyle = edge; g.stroke();
    }
    g.restore();
  }
  function hit(x, y, list) {
    const [sx, sy] = map.toScreen(x, y);
    let best = null, bd = 9;
    for (const r of list) {
      const [cx, cy] = map.toScreen(r.x, r.y);
      const d = Math.hypot(cx - sx, cy - sy);
      if (d < bd) { bd = d; best = r; }
    }
    return best;
  }
  function svg(r) {
    const [shape, fill, edge] = style(r);
    const s = shape === 'circle' ? '<circle cx="8" cy="8" r="5.5"/>' : shape === 'square' ? '<rect x="3" y="3" width="10" height="10"/>'
      : shape === 'diamond' ? '<path d="M8 1.5 14.5 8 8 14.5 1.5 8Z"/>' : '<path d="M8 2 14 13 2 13Z"/>';
    return `<svg width="16" height="16" viewBox="0 0 16 16"><g fill="${fill}" stroke="${edge}" stroke-width="1.5">${s}</g></svg>`;
  }
  function when(r) {
    const d = new Date((S.run && S.run.start_ms ? S.run.start_ms : 0) + r.t * 1000);
    return S.run && S.run.start_ms ? d.toISOString().slice(11, 16) + 'Z' : `+${Math.round(r.t / 60)} min`;
  }
  return { draw, hit, svg, when };
})();
window.ReportPanel = ReportPanel;
window.ReportDots = ReportDots;
