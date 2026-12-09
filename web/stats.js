// Statistics page: each model's metrics on validation and test, its training report and charts.

const COLORS = {precision: '#257de0', coverage: '#f47230', loss: '#6a4ce2'};
const pct = v => v == null || Number.isNaN(v) ? '-' : (v * 100).toFixed(1) + '%';

// ---------------------------------------------------------------- line chart (SVG, hover tooltip)

// series: [{name, color, points: [{x, y}]}]; hLines / vLines: [{at, label}]; marks: [{x, y, label}]
function lineChart({series, xLabel, xFormat, yFormat, yMin, yMax, integerX = false, hLines = [], vLines = [], marks = []}) {
  const W = 440, H = 230, L = 46, R = 12, T = 12, B = 38;
  const xs = series.flatMap(s => s.points.map(p => p.x));
  const ys = series.flatMap(s => s.points.map(p => p.y));
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  const y0 = yMin ?? Math.min(...ys), y1 = yMax ?? Math.max(...ys);
  const sx = x => L + (x1 === x0 ? 0.5 : (x - x0) / (x1 - x0)) * (W - L - R);
  const sy = y => T + (1 - (y1 === y0 ? 0.5 : (y - y0) / (y1 - y0))) * (H - T - B);

  let svg = '';
  for (let i = 0; i <= 4; i++) {  // recessive grid and y ticks
    const y = y0 + (y1 - y0) * i / 4;
    svg += `<line class="grid" x1="${L}" x2="${W - R}" y1="${sy(y)}" y2="${sy(y)}"/>
      <text class="tick" x="${L - 6}" y="${sy(y) + 4}" text-anchor="end">${yFormat(y)}</text>`;
  }
  const xTicks = [0, 1, 2, 3, 4].map(i => x0 + (x1 - x0) * i / 4);
  for (const x of integerX ? [...new Set(xTicks.map(Math.round))] : xTicks) {
    svg += `<text class="tick" x="${sx(x)}" y="${H - B + 16}" text-anchor="middle">${xFormat(x)}</text>`;
  }
  svg += `<text class="tick" x="${(L + W - R) / 2}" y="${H - 4}" text-anchor="middle">${esc(xLabel)}</text>`;
  for (const h of hLines) {
    svg += `<line class="ref" x1="${L}" x2="${W - R}" y1="${sy(h.at)}" y2="${sy(h.at)}"/>
      <text class="ref-label" x="${L + 4}" y="${sy(h.at) - 4}">${esc(h.label)}</text>`;
  }
  for (const v of vLines) {
    svg += `<line class="ref" x1="${sx(v.at)}" x2="${sx(v.at)}" y1="${T}" y2="${H - B}"/>
      <text class="ref-label" y="${T + 10}" ${sx(v.at) > W / 2
        ? `x="${sx(v.at) - 4}" text-anchor="end"` : `x="${sx(v.at) + 4}"`}>${esc(v.label)}</text>`;
  }
  for (const s of series) {
    const d = s.points.map((p, i) => `${i ? 'L' : 'M'}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join('');
    svg += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round"/>`;
  }
  for (const m of marks) {
    svg += `<circle cx="${sx(m.x)}" cy="${sy(m.y)}" r="5" fill="${m.color}" stroke="#fff" stroke-width="2"/>
      <text class="mark-label" x="${sx(m.x)}" y="${sy(m.y) - 10}" text-anchor="middle">${esc(m.label)}</text>`;
  }
  svg += `<line class="cross" x1="0" x2="0" y1="${T}" y2="${H - B}" visibility="hidden"/>
    <rect class="hit" x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}" fill="transparent"/>`;

  const legend = series.length < 2 ? '' : '<div class="legend">' + series.map(s =>
    `<span><i style="background:${s.color}"></i>${esc(s.name)}</span>`).join('') + '</div>';
  const id = 'chart-' + Math.random().toString(36).slice(2);
  charts[id] = {series, sx, x0, x1, L, R, W, xFormat, yFormat, xLabel};
  return `${legend}<svg id="${id}" class="chart" viewBox="0 0 ${W} ${H}">${svg}</svg>`;
}

const charts = {};
const tooltip = document.getElementById('tooltip');

// Crosshair + tooltip: the points of every series nearest the pointer's x.
document.addEventListener('pointermove', event => {
  const svg = event.target.closest?.('svg.chart');
  document.querySelectorAll('svg.chart .cross').forEach(c => c.setAttribute('visibility', 'hidden'));
  if (!svg || !event.target.classList.contains('hit')) { tooltip.hidden = true; return; }
  const c = charts[svg.id], box = svg.getBoundingClientRect();
  const vx = (event.clientX - box.left) * c.W / box.width;
  const x = c.x0 + (vx - c.L) / (c.W - c.L - c.R) * (c.x1 - c.x0);
  const nearest = c.series.map(s => s.points.reduce((a, b) => Math.abs(b.x - x) < Math.abs(a.x - x) ? b : a));
  const cross = svg.querySelector('.cross');
  cross.setAttribute('x1', c.sx(nearest[0].x)); cross.setAttribute('x2', c.sx(nearest[0].x));
  cross.setAttribute('visibility', 'visible');
  tooltip.innerHTML = `<b>${esc(c.xLabel)} ${c.xFormat(nearest[0].x, true)}</b>` + c.series.map((s, i) =>
    `<div><i style="background:${s.color}"></i>${esc(s.name)} : ${c.yFormat(nearest[i].y, true)}</div>`).join('');
  tooltip.hidden = false;
  tooltip.style.left = event.pageX + 14 + 'px';
  tooltip.style.top = event.pageY + 14 + 'px';
});

// ---------------------------------------------------------------- sections

function targetBadge(value, target) {
  const ok = value >= target;
  return `<span class="${ok ? 'ok' : 'ko'}">${ok ? '✓ objectif atteint' : '✗ objectif manqué'} (${pct(target)})</span>`;
}

function kpis(s) {
  const test = s.metrics.test;
  return `<div class="kpis">
    <div><small>Confidence Threshold</small><b>${s.threshold.toFixed(4)}</b><small>réglé sur validation</small></div>
    <div><small>Précision (test)</small><b>${pct(test.precision)}</b>${targetBadge(test.precision, s.targets.precision)}</div>
    <div><small>Coverage (test)</small><b>${pct(test.coverage)}</b>${targetBadge(test.coverage, s.targets.coverage)}</div>
    <div><small>Recall (test)</small><b>${pct(test.recall)}</b><small>tags vrais retrouvés</small></div>
  </div>`;
}

function metricsTable(s) {
  const {validation: v, test: t} = s.metrics;
  const row = (label, f) => `<tr><td>${label}</td><td>${f(v)}</td><td>${f(t)}</td></tr>`;
  return `<table class="metrics"><tr><th>Métrique</th><th>Validation</th><th>Test</th></tr>
    ${row('Précision', m => pct(m.precision))}
    ${row('Coverage', m => pct(m.coverage))}
    ${row('Recall', m => pct(m.recall))}
    ${row('Tags suggérés', m => m.n_suggested_tags)}
    ${row('Posts', m => m.n_posts)}
  </table>`;
}

function duration(seconds) {
  const m = Math.floor(seconds / 60), s = Math.round(seconds % 60);
  return m ? `${m} min ${s} s` : `${s} s`;
}

const SETTING_LABELS = {
  features: 'Features', classifier: 'Classifieur', C: 'Régularisation C', class_weight: 'Poids des classes',
  bert_variant: 'Variante BERT', batch_size: 'Batch size', mixed_precision: 'Mixed precision',
  max_epochs: 'Epochs max', patience: 'Patience (early stopping)', learning_rate: 'Learning rate',
  max_title_tokens: 'Tokens max par Title',
};

function trainingInfo(report) {
  if (!report?.trained_at) {
    const best = report?.best_epoch ? ` Meilleure epoch enregistrée : <b>${report.best_epoch}</b>.` : '';
    return `<h3>Entraînement</h3><p><small>Pas d'historique d'entraînement : modèle téléchargé depuis la
      release GitHub (ou entraîné avec une version antérieure de l'app). Entraînez-le ici pour voir sa durée,
      ses réglages${report?.best_epoch ? ' et ses courbes par epoch' : ''}.${best}</small></p>`;
  }
  const rows = [
    ['Entraîné le', new Date(report.trained_at).toLocaleString('fr-FR')],
    ['Durée', duration(report.seconds)],
    ['Matériel', report.hardware],
    ["Posts d'entraînement", report.train_posts],
    ['Tag Vocabulary', report.tags + ' tags'],
    ...Object.entries(report.settings).map(([k, v]) => [SETTING_LABELS[k] ?? k, v ?? '-']),
  ];
  if (report.best_epoch) rows.push(['Meilleure epoch', `${report.best_epoch} sur ${report.history.length} effectuées`]);
  return `<h3>Entraînement</h3><dl>${rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join('')}</dl>`;
}

function history(report) {
  if (!report?.history?.length) return '';
  const h = report.history, best = h.find(e => e.epoch === report.best_epoch);
  const covered = h.filter(e => e.coverage != null);
  const epochFmt = x => Math.round(x);
  const loss = lineChart({
    series: [{name: 'Train loss', color: COLORS.loss, points: h.map(e => ({x: e.epoch, y: e.train_loss}))}],
    xLabel: 'Epoch', xFormat: epochFmt, integerX: true, yFormat: (y, exact) => y.toFixed(exact ? 4 : 3),
  });
  const coverage = covered.length ? lineChart({
    series: [{name: 'Coverage validation', color: COLORS.coverage, points: covered.map(e => ({x: e.epoch, y: e.coverage}))}],
    xLabel: 'Epoch', xFormat: epochFmt, integerX: true, yFormat: pct, yMin: 0, yMax: 1,
    hLines: [{at: 0.5, label: 'objectif 50%'}],
    marks: best?.coverage != null ? [{x: best.epoch, y: best.coverage, color: COLORS.coverage, label: 'meilleure'}] : [],
  }) : '<p><small>Aucune epoch n\'a atteint la précision cible.</small></p>';
  const rows = h.map(e => `<tr class="${e.epoch === report.best_epoch ? 'best' : ''}"><td>${e.epoch}</td>
    <td>${e.train_loss.toFixed(4)}</td><td>${pct(e.precision)}</td><td>${pct(e.coverage)}</td><td>${pct(e.recall)}</td>
    <td>${e.threshold?.toFixed(4) ?? '-'}</td><td>${duration(e.seconds)}</td></tr>`).join('');
  return `<h3>Historique par epoch</h3>
    <div class="charts"><div><small>Train loss</small>${loss}</div><div><small>Coverage sur validation (précision ≥ 85%)</small>${coverage}</div></div>
    <details><summary>Tableau des epochs</summary><table class="metrics">
      <tr><th>Epoch</th><th>Train loss</th><th>Précision val.</th><th>Coverage val.</th><th>Recall val.</th><th>Threshold</th><th>Durée</th></tr>
      ${rows}</table></details>`;
}

function thresholdCurve(s) {
  const c = s.threshold_curve;
  if (!c.length) return '';
  const chart = lineChart({
    series: [
      {name: 'Précision', color: COLORS.precision, points: c.map(p => ({x: p.threshold, y: p.precision}))},
      {name: 'Coverage', color: COLORS.coverage, points: c.map(p => ({x: p.threshold, y: p.coverage}))},
    ],
    xLabel: 'Confidence Threshold', xFormat: (x, exact) => x.toFixed(exact ? 4 : 2), yFormat: pct, yMin: 0, yMax: 1,
    hLines: [{at: s.targets.precision, label: 'précision cible 85%'}, {at: s.targets.coverage, label: 'Coverage cible 50%'}],
    vLines: [{at: s.threshold, label: 'threshold choisi'}],
  });
  return `<h3>Précision et Coverage selon le Confidence Threshold <small>(validation)</small></h3>
    <p><small>Monter le threshold rend les suggestions plus sûres mais moins fréquentes : le threshold choisi est
    le plus bas qui atteint 85% de précision.</small></p><div class="wide">${chart}</div>`;
}

async function showModel(key) {
  const card = document.getElementById('stats-' + key);
  const title = card.querySelector('h2').outerHTML;
  try {
    const response = await fetch('/api/stats/' + key);
    const s = await response.json();
    if (response.status === 404) {
      card.innerHTML = `${title}<p>Pas encore entraîné ni téléchargé - <a href="/">l'entraîner ou le télécharger</a>.</p>`;
      return;
    }
    if (!response.ok) throw new Error(s.error || 'HTTP ' + response.status);
    card.innerHTML = `${title}${kpis(s)}${metricsTable(s)}${trainingInfo(s.training)}${history(s.training)}${thresholdCurve(s)}`;
  } catch (error) {
    card.innerHTML = `${title}<p class="error"><b>Erreur :</b> ${esc(error.message)}</p>`;
  }
  if (location.hash === '#' + key) card.scrollIntoView();
}

// One after the other: the server measures one model at a time anyway.
(async () => { await showModel('classic'); await showModel('bert'); })();
