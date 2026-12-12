'use strict';
// The run's warnings, read as WarnGen products (arhtmodelviewer/warntext.py): a window with every SPS, SVR and TOR
// of the run (active first, newest first) and the selected product's full text.  Opened from the toolbar's
// "Warnings" button, or by clicking inside a warning polygon on the map (app.js onMapClick).  Local addition.
const WarnPanel = (() => {
  const $ = id => document.getElementById(id);
  const COLOR = { SPS: '#ffe4b5', SVR: '#ffff00', SVRC: '#ffff00', SVRD: '#ffff00', TOR: '#ff0000', TORR: '#ff00ff',
    TORP: '#ff00ff', TORE: '#ff00ff', FFW: '#c00000', FFWC: '#c00000', FFWE: '#c00000', FLW: '#00ff00',
    FA: '#00ff7f' };
  const NAME = { SPS: 'Special Weather Statement', SVR: 'Severe Thunderstorm Warning',
    SVRC: 'Severe T-storm Warning (considerable)', SVRD: 'Severe T-storm Warning (destructive)',
    TOR: 'Tornado Warning', TORR: 'Tornado Warning (observed)', TORP: 'Tornado Warning (PDS)',
    TORE: 'Tornado Emergency', FFW: 'Flash Flood Warning', FFWC: 'Flash Flood Warning (considerable)',
    FFWE: 'Flash Flood Emergency', FLW: 'Flood Warning', FA: 'Flood Advisory' };
  let list = [], current = null, timer = null;
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

  function build() {
    if ($('wpOverlay')) return;
    const d = document.createElement('div');
    d.id = 'wpOverlay'; d.className = 'modal hidden'; d.setAttribute('role', 'dialog');
    d.innerHTML = `<div class="modal-box wp-box">
      <div class="modal-head"><b>Warnings</b><span id="wpTitle" class="meta"></span><span class="grow"></span>
        <label class="chk" title="Show the products that have expired or been replaced too"><input id="wpAll" type="checkbox"> expired too</label>
        <button id="wpCopy" title="Copy this product's text">Copy</button>
        <button id="wpClose" class="icon" title="Close (Esc)" aria-label="Close">✕</button></div>
      <div class="wp-body"><div id="wpList" class="wp-list"></div>
        <pre id="wpText" class="wp-text">Pick a product on the left.</pre></div>
      <div class="modal-foot"><span class="hint">Each product is also saved as text in the run's folder
        (output\\runs\\&lt;run&gt;\\warnings) and shows in full when you hover its polygon in GR2Analyst.</span></div></div>`;
    document.body.appendChild(d);
    $('wpClose').onclick = close;
    $('wpAll').onchange = render;
    $('wpCopy').onclick = async () => {
      try { await navigator.clipboard.writeText($('wpText').textContent); $('wpCopy').textContent = 'Copied!'; }
      catch (e) { $('wpCopy').textContent = 'Select and Ctrl+C'; }
      setTimeout(() => { $('wpCopy').textContent = 'Copy'; }, 1500);
    };
    d.addEventListener('mousedown', e => { if (e.target === d) close(); });
    document.addEventListener('keydown', e => { if (e.code === 'Escape' && !d.classList.contains('hidden')) close(); });
  }

  async function load() {
    try { list = await (await fetch('/api/warnings')).json(); } catch (e) { list = []; }
    render();
  }

  function render() {
    const all = $('wpAll').checked;
    const shown = list.filter(w => all || w.active)
      .sort((a, b) => (b.active - a.active) || (b.t0 - a.t0));
    $('wpTitle').textContent = `${list.filter(w => w.active).length} in effect, ${list.length} this run`;
    $('wpList').innerHTML = shown.map(w => `<div class="wp-item${w.id === current ? ' sel' : ''}${w.active ? '' : ' old'}" data-id="${w.id}">
        <span class="wp-swatch" style="background:${COLOR[w.code] || '#ccc'}"></span>
        <div><b>${esc(NAME[w.code] || w.code)}</b> <span class="meta">${w.office ? esc(w.office) + ' #' + (w.etn || w.id) : '#' + w.id}</span><br>
        <span class="meta">${w.storm != null ? 'storm ' + w.storm : 'flooding'} · ${esc(w.hazard)}${w.active ? '' : ' · ended'}</span></div></div>`).join('')
      || `<div class="hint">${all ? 'No warnings this run yet.' : 'No warnings in effect. Tick "expired too" to see the earlier ones.'}</div>`;
    $('wpList').querySelectorAll('.wp-item').forEach(el => el.onclick = () => show(+el.dataset.id));
  }

  async function show(id) {
    current = id;
    render();
    $('wpText').textContent = 'Reading…';
    try {
      const r = await fetch('/api/warnings/text?id=' + id);
      $('wpText').textContent = r.ok ? await r.text() : 'No text for this product (issued before the text was added?).';
    } catch (e) { $('wpText').textContent = 'Could not read it: ' + e.message; }
  }

  async function open(id) {
    build();
    $('wpOverlay').classList.remove('hidden');
    await load();
    if (id != null) {
      if (!list.some(w => w.id === id && w.active)) { $('wpAll').checked = true; render(); }
      show(id);
    } else if (current == null && list.length) {
      const first = list.filter(w => w.active).sort((a, b) => b.t0 - a.t0)[0];
      if (first) show(first.id);
    }
    clearInterval(timer);
    timer = setInterval(() => { if (!$('wpOverlay').classList.contains('hidden')) load(); }, 10000);
  }

  function close() { const d = $('wpOverlay'); if (d) d.classList.add('hidden'); clearInterval(timer); }

  // the highest product whose polygon holds the map point (x, y km), among the ones drawn
  function hit(x, y, warnList) {
    const rank = { SPS: 0, SVR: 1, TOR: 2 };
    let best = null;
    for (const w of (warnList || []).filter(w => w.active)) {
      const p = w.poly;
      let inside = false;
      for (let i = 0, j = p.length - 1; i < p.length; j = i++) {
        if ((p[i][1] > y) !== (p[j][1] > y) && x < (p[j][0] - p[i][0]) * (y - p[i][1]) / (p[j][1] - p[i][1]) + p[i][0])
          inside = !inside;
      }
      if (inside && (!best || rank[w.kind] > rank[best.kind])) best = w;
    }
    return best;
  }

  return { open, close, hit };
})();
