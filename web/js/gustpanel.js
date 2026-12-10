'use strict';
// The run's gust list (arhtmodelviewer/metars.py, GUST_LOG_KT): every 10-minute peak gust of 30 kt or more measured
// at a METAR station (real or placed), newest first, in knots and mph.  Also saved in the run's folder as gusts.csv
// and gusts.txt.  Opened from the toolbar's "Gusts" button; click a row for that station's METAR card.  Local addition.
const GustPanel = (() => {
  const $ = id => document.getElementById(id);
  let list = [], timer = null, sortBy = 'time';
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const level = kt => kt >= 65 ? 'gp-sig' : kt >= 50 ? 'gp-svr' : kt >= 40 ? 'gp-strong' : '';

  function build() {
    if ($('gpOverlay')) return;
    const d = document.createElement('div');
    d.id = 'gpOverlay'; d.className = 'modal hidden'; d.setAttribute('role', 'dialog');
    d.innerHTML = `<div class="modal-box gp-box">
      <div class="modal-head"><b>Measured gusts</b><span id="gpTitle" class="meta"></span><span class="grow"></span>
        <label class="chk" title="Only severe gusts: 50 kt (58 mph) or more"><input id="gpSevere" type="checkbox"> 50 kt+ only</label>
        <label class="chk">Sort <select id="gpSort"><option value="time">newest first</option><option value="kt">strongest first</option></select></label>
        <button id="gpClose" class="icon" title="Close (Esc)" aria-label="Close">✕</button></div>
      <div class="gp-body"><table class="gp-table"><thead><tr><th>Time</th><th>Station</th><th>Gust</th><th>From</th><th>Wind</th><th>Weather</th><th>Location</th></tr></thead>
        <tbody id="gpRows"></tbody></table></div>
      <div class="modal-foot"><span class="hint">The highest gust each station measured in each 10-minute observation, when it reached 30 kt (35 mph).
        Saved as gusts.csv and gusts.txt in the run's folder (output\\runs\\&lt;run&gt;). Click a row for the station's METAR.</span></div></div>`;
    document.body.appendChild(d);
    $('gpClose').onclick = close;
    $('gpSevere').onchange = render;
    $('gpSort').onchange = () => { sortBy = $('gpSort').value; render(); };
    d.addEventListener('mousedown', e => { if (e.target === d) close(); });
    document.addEventListener('keydown', e => { if (e.code === 'Escape' && !d.classList.contains('hidden')) close(); });
  }

  async function load() {
    try { list = await (await fetch('/api/gusts')).json(); } catch (e) { list = []; }
    render();
  }

  function render() {
    const sev = $('gpSevere').checked;
    const shown = list.filter(g => !sev || g.kt >= 50)
      .sort((a, b) => sortBy === 'kt' ? (b.kt - a.kt || b.t - a.t) : (b.t - a.t || b.kt - a.kt));
    const top = list.reduce((m, g) => (!m || g.kt > m.kt ? g : m), null);
    $('gpTitle').textContent = `${list.length} report${list.length === 1 ? '' : 's'}` +
      (top ? ` · peak ${top.kt} kt (${top.mph} mph) at ${top.icao}` : '');
    $('gpRows').innerHTML = shown.map(g => `<tr class="${level(g.kt)}" data-icao="${esc(g.icao)}">
        <td>${esc(g.time.slice(11))}</td>
        <td><b>${esc(g.icao)}</b>${g.placed ? ' <span class="meta">placed</span>' : ''}</td>
        <td><b>${g.kt} kt</b> <span class="meta">(${g.mph} mph)</span></td>
        <td>${String(g.dir).padStart(3, '0')}°</td>
        <td>${g.wind_kt} kt</td>
        <td>${esc(g.wx || (g.ts ? 'VCTS' : ''))}</td>
        <td class="meta">${esc(g.name)}</td></tr>`).join('')
      || `<tr><td colspan="7" class="hint">${sev ? 'No 50 kt+ gusts yet.' : 'No gusts of 30 kt or more measured this run yet.'}</td></tr>`;
    $('gpRows').querySelectorAll('tr[data-icao]').forEach(el => el.onclick = () => {
      if (window.Metar) { if (!$('showMetars').checked) { $('showMetars').checked = true; $('showMetars').onchange(); } Metar.card(el.dataset.icao); }
    });
  }

  async function open() {
    build();
    $('gpOverlay').classList.remove('hidden');
    await load();
    clearInterval(timer);
    timer = setInterval(() => { if (!$('gpOverlay').classList.contains('hidden')) load(); }, 10000);
  }

  function close() { const d = $('gpOverlay'); if (d) d.classList.add('hidden'); clearInterval(timer); }

  return { open, close };
})();
window.GustPanel = GustPanel;
