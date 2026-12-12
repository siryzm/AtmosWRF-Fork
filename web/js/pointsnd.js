'use strict';
// Point soundings (arhtmodelviewer/pointsnd.py): the model's own column anywhere on the map, now -- the storm
// grid's air inside a patch (inflow, cold pool, under the anvil), the environment outside.  The "Point sounding"
// tool (map bar): click the map.  The window shows a Skew-T (temperature, dewpoint, the mixed-layer parcel, winds),
// the hodograph and the parameters; Pin keeps a point (lettered on the map) and updates it as the run goes on;
// "vs" overlays another pinned point and lists its numbers beside these; Save writes the column as a SHARPpy /
// SPC text file.  Local addition, 2026-12-12.
const PointSnd = (() => {
  const $ = id => document.getElementById(id);
  const KT = 0.514444;
  const LETTERS = 'ABCDEFGH';
  const pins = [];                 // {letter, x, y, data, t}
  let cur = null;                  // {x, y, data, letter|null}  what the window shows
  let vs = '';                     // the letter of the pinned point overlaid ('' none)
  let busy = false, lastT = null;

  // ------------------------------------------------------------ fetching
  async function fetchAt(x, y) {
    const r = await fetch(`/api/point_sounding?x=${x.toFixed(3)}&y=${y.toFixed(3)}`);
    const d = await r.json();
    if (!r.ok || d.error) throw new Error(d.error || r.statusText);
    return d;
  }

  async function open(x, y, letter) {
    build();
    const win = $('psWin');
    win.classList.remove('hidden');
    $('psTitle').textContent = 'Reading the model…';
    try {
      const p = letter ? pins.find(q => q.letter === letter) : null;
      const data = p && p.data ? p.data : await fetchAt(x, y);
      cur = { x, y, data, letter: letter || null };
      if (p) p.data = data;
      render();
      map.redraw();
    } catch (e) {
      $('psTitle').textContent = 'No sounding: ' + e.message;
    }
  }

  // every new model step: the open point and the pinned ones read again
  async function onPoll(st) {
    if (busy || !st || st.t === undefined || st.t === lastT) return;
    if (!pins.length && (!cur || $('psWin').classList.contains('hidden'))) { lastT = st.t; return; }
    lastT = st.t;
    busy = true;
    try {
      for (const p of pins) { try { p.data = await fetchAt(p.x, p.y); } catch (e) { /* next step */ } }
      if (cur && !$('psWin').classList.contains('hidden')) {
        const p = cur.letter ? pins.find(q => q.letter === cur.letter) : null;
        if (p) cur.data = p.data;
        else { try { cur.data = await fetchAt(cur.x, cur.y); } catch (e) { /* keep */ } }
        render();
      }
    } finally { busy = false; }
  }

  function reset() {               // a new run: nothing carries over
    pins.length = 0; cur = null; vs = ''; lastT = null;
    if ($('psWin')) $('psWin').classList.add('hidden');
  }

  // ------------------------------------------------------------ the window
  function build() {
    if ($('psWin')) return;
    const d = document.createElement('div');
    d.id = 'psWin'; d.className = 'cyc-card ps-card hidden';
    d.innerHTML = `<div class="cyc-head" id="psHead"><span class="cyc-badge" style="background:#9be38b">SOUNDING</span>
        <span id="psTitle" class="ps-title"></span>
        <button id="psPin" class="ps-btn" title="Pin this point: it stays on the map (lettered) and updates every model step">Pin</button>
        <select id="psVs" title="Overlay a pinned point's sounding (dashed) and list its numbers beside these"></select>
        <button id="psSave" class="ps-btn" title="Save the column as a SHARPpy / SPC text file">Save</button>
        <button id="psX" class="cyc-x" title="Close">✕</button></div>
      <div id="psSub" class="ps-sub"></div>
      <div class="ps-body"><canvas id="psSkew" class="ps-skew"></canvas>
        <div class="ps-side"><canvas id="psHodo" class="ps-hodo"></canvas><div id="psPins" class="ps-pins"></div></div></div>
      <div id="psDiag" class="ps-diag"></div>`;
    const mc = $('metarCard');                       // beside the METAR card, over the map
    (mc ? mc.parentNode : document.body).appendChild(d);
    $('psX').onclick = () => { d.classList.add('hidden'); map.redraw(); };
    $('psPin').onclick = pinToggle;
    $('psSave').onclick = save;
    $('psVs').onchange = () => { vs = $('psVs').value; render(); };
    // drag the window by its title bar
    const head = $('psHead');
    head.addEventListener('mousedown', e => {
      if (e.target.closest('button, select')) return;
      const r = d.getBoundingClientRect(), par = d.offsetParent ? d.offsetParent.getBoundingClientRect() : { left: 0, top: 0 };
      const ox = e.clientX - r.left, oy = e.clientY - r.top;
      const mv = ev => { d.style.left = (ev.clientX - ox - par.left) + 'px'; d.style.top = (ev.clientY - oy - par.top) + 'px'; d.style.right = 'auto'; };
      const up = () => { removeEventListener('mousemove', mv); removeEventListener('mouseup', up); };
      addEventListener('mousemove', mv); addEventListener('mouseup', up);
      e.preventDefault();
    });
  }

  function pinToggle() {
    if (!cur) return;
    if (cur.letter) {                                  // unpin
      const k = pins.findIndex(q => q.letter === cur.letter);
      if (k >= 0) pins.splice(k, 1);
      if (vs === cur.letter) vs = '';
      cur.letter = null;
    } else {
      const letter = [...LETTERS].find(L => !pins.some(q => q.letter === L));
      if (!letter) { alert('Up to 8 pinned points: unpin one first.'); return; }
      pins.push({ letter, x: cur.x, y: cur.y, data: cur.data });
      cur.letter = letter;
    }
    render(); map.redraw();
  }

  function save() {
    if (!cur) return;
    const i = cur.data.info;
    const name = `sounding_${i.utc.replace(/[-: Z]/g, '')}_${i.lat.toFixed(2)}_${i.lon.toFixed(2)}.txt`;
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([cur.data.sharppy], { type: 'text/plain' }));
    a.download = name; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }

  function render() {
    if (!cur) return;
    const d = cur.data, i = d.info;
    $('psTitle').textContent = (cur.letter ? cur.letter + ' · ' : '') + (i.place || `${i.lat.toFixed(2)}, ${i.lon.toFixed(2)}`);
    $('psSub').textContent = `${i.utc} · ${i.where} · ${i.lat.toFixed(3)}, ${i.lon.toFixed(3)} · ground ${Math.round(i.zsfc)} m` +
      (S.live === false ? ' · (the model now, not the replayed frame)' : '');
    $('psPin').textContent = cur.letter ? 'Unpin' : 'Pin';
    const others = pins.filter(q => q.letter !== cur.letter);
    if (vs && !others.some(q => q.letter === vs)) vs = '';
    $('psVs').innerHTML = `<option value="">vs —</option>` + others.map(q => `<option value="${q.letter}"${q.letter === vs ? ' selected' : ''}>vs ${q.letter}</option>`).join('');
    $('psVs').classList.toggle('hidden', !others.length);
    const ref = vs ? (pins.find(q => q.letter === vs) || {}).data : null;
    drawSkew($('psSkew'), d, ref);
    drawHodo($('psHodo'), d, ref);
    $('psDiag').innerHTML = table(d.diag, ref && ref.diag, vs);
    $('psPins').innerHTML = pins.length ? pins.map(q => {
      const g = q.data && q.data.diag;
      return `<div class="ps-pin${q.letter === cur.letter ? ' sel' : ''}" data-l="${q.letter}"><b>${q.letter}</b> ` +
        (g ? `${Math.round(g.mlcape)} / ${Math.round(g.mlcin)} · STP ${(+g.stp).toFixed(1)}` : '…') + `</div>`;
    }).join('') : '<span class="meta">Pin points to compare them</span>';
    for (const el of $('psPins').querySelectorAll('.ps-pin')) {
      el.onclick = () => { const q = pins.find(p => p.letter === el.dataset.l); if (q) open(q.x, q.y, q.letter); };
    }
  }

  // ------------------------------------------------------------ the numbers
  const ROWS = [
    ['SBCAPE / CIN', g => [g.sbcape, g.sbcin], 0, 'J/kg'],
    ['MLCAPE / CIN', g => [g.mlcape, g.mlcin], 0, 'J/kg'],
    ['MUCAPE / CIN', g => [g.mucape, g.mucin], 0, 'J/kg'],
    ['ML LCL / LFC', g => [g.lcl, g.lfc], 0, 'm'],
    ['MU EL', g => [g.el], 0, 'm'],
    ['DCAPE', g => [g.dcape], 0, 'J/kg'],
    ['0–500 m SRH', g => [g.srh05], 0, 'm²/s²'],
    ['0–1 km SRH', g => [g.srh1], 0, 'm²/s²'],
    ['0–3 km SRH', g => [g.srh3], 0, 'm²/s²'],
    ['0–1 / 0–6 km shear', g => [g.shear1 / KT, g.shear6 / KT], 0, 'kt'],
    ['Bunkers RM', g => g.rm ? [((Math.atan2(-g.rm[0], -g.rm[1]) * 180 / Math.PI) + 360) % 360, Math.hypot(...g.rm) / KT] : [], 0, '° / kt'],
    ['0–3 km lapse', g => [g.lapse03], 1, '°C/km'],
    ['700–500 lapse', g => [g.lapse75], 1, '°C/km'],
    ['PWAT', g => [g.pw_mm / 25.4], 2, 'in'],
    ['Low level T / Td', g => [g.t2m, g.td2m], 1, '°C'],
    ['STP', g => [g.stp], 1, ''],
    ['SCP', g => [g.scp], 1, ''],
  ];
  function table(g, ref, letter) {
    const num = v => typeof v === 'number' && isFinite(v);
    const f = (vals, n) => vals.length ? vals.map(v => num(v) ? v.toFixed(n) : '—').join(' / ') : '—';
    const head = `<tr><th></th><th>here</th>${ref ? `<th>${letter}</th>` : ''}<th></th></tr>`;
    return `<table>${head}${ROWS.map(([k, val, n, u]) => {
      const a = val(g);
      let cls = '';
      if (k === 'STP') cls = g.stp >= 3 ? 'hi' : g.stp >= 1 ? 'mid' : '';
      if (k === 'SCP') cls = g.scp >= 8 ? 'hi' : g.scp >= 2 ? 'mid' : '';
      return `<tr><td>${k}</td><td class="${cls}">${f(a, n)}</td>${ref ? `<td class="ref">${f(val(ref), n)}</td>` : ''}<td class="u">${u}</td></tr>`;
    }).join('')}</table>`;
  }

  // ------------------------------------------------------------ the Skew-T
  const P_TOP = 100, P_BOT = 1050;
  function drawSkew(cv, d, ref) {
    const dpr = window.devicePixelRatio || 1;
    const W = cv.clientWidth || 400, H = cv.clientHeight || 420;
    cv.width = W * dpr; cv.height = H * dpr;
    const g = cv.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = '#0a0d12'; g.fillRect(0, 0, W, H);
    const PW = W - 46;                                         // the plot; barbs on the right
    const yOf = p => H * Math.log(p / P_TOP) / Math.log(P_BOT / P_TOP);
    const xOf = (T, p) => PW * (0.30 + (T + 10) / 120) + 0.95 * (H - yOf(p)) * PW / H;
    g.save(); g.beginPath(); g.rect(0, 0, PW, H); g.clip();
    g.lineWidth = 0.6;
    // isobars, isotherms, dry adiabats
    g.strokeStyle = '#26303d';
    for (const p of [1000, 900, 850, 800, 700, 600, 500, 400, 300, 250, 200, 150, 100]) { g.beginPath(); g.moveTo(0, yOf(p)); g.lineTo(PW, yOf(p)); g.stroke(); }
    for (let T = -110; T <= 50; T += 10) {
      g.strokeStyle = T === 0 ? '#4a6a90' : '#2b3542';
      g.beginPath(); g.moveTo(xOf(T, P_BOT), yOf(P_BOT)); g.lineTo(xOf(T, P_TOP), yOf(P_TOP)); g.stroke();
    }
    g.strokeStyle = '#3a2f22';
    for (let th = 250; th <= 450; th += 10) {
      g.beginPath();
      for (let p = P_BOT, k = 0; p >= P_TOP; p -= 25, k++) {
        const T = th * Math.pow(p / 1000, 0.2857) - 273.15;
        k ? g.lineTo(xOf(T, p), yOf(p)) : g.moveTo(xOf(T, p), yOf(p));
      }
      g.stroke();
    }
    const line = (s, key, color, w, dash) => {
      g.strokeStyle = color; g.lineWidth = w; g.setLineDash(dash || []); g.beginPath();
      let first = true;
      for (let i = 0; i < s.p.length; i++) {
        if (s.p[i] < P_TOP) break;
        const x = xOf(s[key][i], s.p[i]), y = yOf(s.p[i]);
        first ? g.moveTo(x, y) : g.lineTo(x, y); first = false;
      }
      g.stroke(); g.setLineDash([]);
    };
    if (ref) {
      line(ref.sounding, 'Td', 'rgba(120,220,170,0.7)', 1.4, [5, 4]);
      line(ref.sounding, 'T', 'rgba(255,160,120,0.7)', 1.4, [5, 4]);
    }
    if (d.parcel) line(d.parcel, 'T', '#e8e8e8', 1.3, [3, 3]);
    line(d.sounding, 'Td', '#3ccf7a', 2);
    line(d.sounding, 'T', '#ef5b5b', 2);
    // heights (km AGL) on the left, the LCL / LFC / EL marks
    const s = d.sounding, z0 = s.z[0];
    const pAt = h => { for (let i = 1; i < s.z.length; i++) if (s.z[i] - z0 >= h) { const f = (h - (s.z[i - 1] - z0)) / (s.z[i] - s.z[i - 1]); return Math.exp(Math.log(s.p[i - 1]) + f * (Math.log(s.p[i]) - Math.log(s.p[i - 1]))); } return null; };
    g.fillStyle = '#c8a050'; g.font = '9px Segoe UI';
    for (const km of [1, 3, 6, 9, 12, 15]) { const p = pAt(km * 1000); if (p && p > P_TOP) { const y = yOf(p); g.fillRect(0, y, 6, 1); g.fillText(km + ' km', 8, y + 3); } }
    const dg = d.diag;
    g.font = 'bold 9px Segoe UI';
    for (const [h, lab, col] of [[dg.lcl, 'LCL', '#5fd35f'], [dg.lfc, 'LFC', '#f2d24b'], [dg.el, 'EL', '#c080ff']]) {
      if (typeof h !== 'number' || !isFinite(h)) continue;
      const p = pAt(h); if (!p) continue;
      const y = yOf(p);
      g.fillStyle = col; g.fillRect(PW - 44, y, 14, 1.5); g.fillText(lab, PW - 28, y + 3);
    }
    g.restore();
    g.fillStyle = '#8a96a8'; g.font = '9px Segoe UI';
    for (const p of [850, 700, 500, 300, 200]) g.fillText(p, PW - 22, yOf(p) - 2);
    // wind barbs (kt) every ~500 m in the lowest 3 km, then every ~1 km
    g.strokeStyle = '#d8dde6'; g.fillStyle = '#d8dde6'; g.lineWidth = 1.1;
    let next = 0;
    for (let i = 0; i < s.p.length; i++) {
      const h = s.z[i] - z0;
      if (s.p[i] < P_TOP) break;
      if (h < next) continue;
      next = h + (h < 3000 ? 500 : 1000);
      barb(g, W - 20, yOf(s.p[i]), s.u[i], s.v[i]);
    }
  }

  function barb(g, x, y, u, v) {
    const kt = Math.hypot(u, v) / KT;
    if (kt < 2.5) { g.beginPath(); g.arc(x, y, 3, 0, 7); g.stroke(); return; }
    const a = Math.atan2(-u, -v);                     // toward where it comes from (screen: up is north)
    const ux = Math.sin(a), uy = -Math.cos(a), px = -uy, py = ux;
    const L = 18, F = 8;
    g.beginPath(); g.moveTo(x, y); g.lineTo(x + ux * L, y + uy * L);
    let dd = L, left = Math.round(kt / 5) * 5;
    while (left >= 50) {
      g.moveTo(x + ux * dd, y + uy * dd); g.lineTo(x + ux * dd + px * F, y + uy * dd + py * F); g.lineTo(x + ux * (dd - 5), y + uy * (dd - 5));
      dd -= 6; left -= 50;
    }
    while (left >= 10) { g.moveTo(x + ux * dd, y + uy * dd); g.lineTo(x + ux * (dd + 2) + px * F, y + uy * (dd + 2) + py * F); dd -= 3.5; left -= 10; }
    if (left >= 5) { if (dd === L) dd -= 3.5; g.moveTo(x + ux * dd, y + uy * dd); g.lineTo(x + ux * (dd + 1) + px * F / 2, y + uy * (dd + 1) + py * F / 2); }
    g.stroke();
  }

  // ------------------------------------------------------------ the hodograph (kt), 0-12 km coloured by height
  function drawHodo(cv, d, ref) {
    const dpr = window.devicePixelRatio || 1;
    const W = cv.clientWidth || 200, H = cv.clientHeight || 200;
    cv.width = W * dpr; cv.height = H * dpr;
    const g = cv.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = '#0a0d12'; g.fillRect(0, 0, W, H);
    const all = [d].concat(ref ? [ref] : []);
    let vmax = 30;
    for (const q of all) { const s = q.sounding; for (let i = 0; i < s.z.length; i++) if (s.z[i] - s.z[0] <= 12000) vmax = Math.max(vmax, Math.hypot(s.u[i], s.v[i]) / KT); }
    vmax = Math.ceil(vmax / 20) * 20;
    const sc = (W / 2 - 6) / vmax, cx = W / 2, cy = H / 2;
    g.strokeStyle = '#26303d'; g.fillStyle = '#56627a'; g.font = '9px Segoe UI';
    for (let r = 20; r <= vmax; r += 20) { g.beginPath(); g.arc(cx, cy, r * sc, 0, 7); g.stroke(); g.fillText(r, cx + r * sc * 0.71 + 2, cy - r * sc * 0.71); }
    g.beginPath(); g.moveTo(0, cy); g.lineTo(W, cy); g.moveTo(cx, 0); g.lineTo(cx, H); g.stroke();
    const COL = [[1000, '#c060ff'], [3000, '#ef5b5b'], [6000, '#3ccf7a'], [9000, '#f2d24b'], [12000, '#4ad8e8']];
    const trace = (s, dashed) => {
      g.lineWidth = dashed ? 1.3 : 2; g.setLineDash(dashed ? [4, 3] : []);
      for (let i = 1; i < s.z.length; i++) {
        const h = s.z[i] - s.z[0];
        if (h > 12000) break;
        g.strokeStyle = dashed ? 'rgba(200,200,200,0.6)' : (COL.find(c => h <= c[0]) || COL[4])[1];
        g.beginPath(); g.moveTo(cx + s.u[i - 1] / KT * sc, cy - s.v[i - 1] / KT * sc); g.lineTo(cx + s.u[i] / KT * sc, cy - s.v[i] / KT * sc); g.stroke();
      }
      g.setLineDash([]);
    };
    if (ref) trace(ref.sounding, true);
    trace(d.sounding, false);
    const dg = d.diag;
    if (dg.rm) for (const [m, c, lab] of [[dg.rm, '#ff7070', 'RM'], [dg.lm, '#70a0ff', 'LM']]) {
      const x = cx + m[0] / KT * sc, y = cy - m[1] / KT * sc;
      g.fillStyle = c; g.beginPath(); g.arc(x, y, 3.5, 0, 7); g.fill(); g.font = 'bold 9px Segoe UI'; g.fillText(lab, x + 5, y - 3);
    }
    g.fillStyle = '#8a96a8'; g.font = '9px Segoe UI'; g.fillText('kt', 4, 11);
  }

  // ------------------------------------------------------------ the map
  function draw(g, m) {
    const marks = pins.map(p => [p.x, p.y, p.letter]);
    if (cur && !cur.letter && $('psWin') && !$('psWin').classList.contains('hidden')) marks.push([cur.x, cur.y, '']);
    if (!marks.length) return;
    g.save();
    g.font = 'bold 11px Segoe UI'; g.textAlign = 'center'; g.textBaseline = 'middle';
    for (const [x, y, L] of marks) {
      const [a, b] = m.toScreen(x, y);
      const sel = cur && Math.abs(cur.x - x) < 1e-6 && Math.abs(cur.y - y) < 1e-6;
      g.beginPath(); g.moveTo(a, b - 9); g.lineTo(a + 8, b); g.lineTo(a, b + 9); g.lineTo(a - 8, b); g.closePath();
      g.fillStyle = sel ? '#9be38b' : '#ffffff'; g.fill(); g.lineWidth = 1.5; g.strokeStyle = '#000'; g.stroke();
      g.fillStyle = '#000'; g.fillText(L || '•', a, b + 0.5);
    }
    g.restore();
  }
  function hit(x, y) {                       // km: a pinned point under the click (10 px)
    const r = 10 / (map.scale || 1);
    return pins.find(p => Math.hypot(p.x - x, p.y - y) < r) || null;
  }

  return { open, onPoll, reset, draw, hit };
})();

window.PointSnd = PointSnd;
