// Training page: hardware scan, then one card per model polled every second.

const STATUS_LABELS = {running: 'En cours', done: 'Terminé', error: 'Erreur'};
// What is on disk when no job has run since the app started.
const MODEL_LABELS = {
  present: '<span class="ok">✓ Modèle présent</span>',
  incomplete: '<span class="ko">✗ Modèle incomplet : fichiers manquants ou vides, retéléchargez-le</span>',
  absent: 'Modèle absent : téléchargez-le ou entraînez-le',
};
const BUTTON_LABELS = {
  train: {present: "Relancer l'entraînement", other: "Lancer l'entraînement"},
  download: {present: 'Retélécharger le modèle', other: 'Télécharger le modèle entraîné'},
};
const models = {};  // key -> 'present' | 'incomplete' | 'absent', from the last refresh

async function showScan() {
  const h = await (await fetch('/api/scan')).json();
  const warning = h.gpu ? '' : `<p><small>Pas de GPU détecté : le BERT Model s'entraînera sur CPU
    (beaucoup plus long). Le Classic Model est rapide dans tous les cas.</small></p>`;
  document.getElementById('scan').innerHTML = `
    <span class="badge ${h.gpu ? 'gpu' : 'cpu'}">${h.gpu ? 'GPU' : 'CPU'} - ${esc(h.device)}</span>
    <dl>
      <dt>Appareil</dt><dd>${esc(h.device_name)}</dd>
      <dt>Mémoire</dt><dd>${esc(h.memory)}</dd>
      <dt>Variante BERT</dt><dd>${esc(h.bert_variant)}</dd>
      <dt>Batch size</dt><dd>${h.batch_size}</dd>
      <dt>Threads CPU</dt><dd>${h.cpu_threads}</dd>
      <dt>Mixed precision</dt><dd>${esc(h.mixed_precision)}</dd>
    </dl>${warning}`;
}

async function start(action, key) {
  if (models[key] === 'present') {
    const what = action === 'train' ? 'Le réentraîner' : 'Le retélécharger';
    if (!confirm(`Le modèle est déjà présent. ${what} remplacera le modèle actuel. Continuer ?`)) return;
  }
  const r = await (await fetch(`/api/${action}/${key}`, {method: 'POST'})).json();
  if (!r.ok) alert(r.message);
  refresh();
}

function showJob(key, job, anyRunning) {
  const card = document.getElementById('card-' + key);
  const fill = card.querySelector('.fill');
  fill.style.width = (job.progress * 100).toFixed(1) + '%';
  // The Classic Model reports only milestones: an animated bar until its threshold is tuned.
  fill.classList.toggle('indeterminate',
    job.status === 'running' && job.action === 'train' && key === 'classic' && job.progress < 0.9);

  models[key] = job.model;
  const present = job.model === 'present';
  const label = job.status === 'idle' ? MODEL_LABELS[job.model] : STATUS_LABELS[job.status];
  const percent = job.status === 'idle' ? '' : ` - ${(job.progress * 100).toFixed(0)}%`;
  const step = job.step ? ' - ' + esc(job.step) : '';
  card.querySelector('.step').innerHTML = `<small><b>${label}</b>${percent}${step}</small>`;

  const log = card.querySelector('pre');
  log.textContent = job.log.join('\n');
  log.scrollTop = log.scrollHeight;
  card.querySelectorAll('button').forEach(b => {
    b.disabled = anyRunning;
    b.textContent = BUTTON_LABELS[b.dataset.action][present ? 'present' : 'other'];
  });
  card.querySelector('.stats-link').hidden = !(present && job.status !== 'running');
}

async function refresh() {
  const jobs = await (await fetch('/api/status')).json();
  const anyRunning = Object.values(jobs).some(job => job.status === 'running');
  for (const [key, job] of Object.entries(jobs)) showJob(key, job, anyRunning);
  document.getElementById('test-link').hidden = !Object.values(jobs).some(job => job.model === 'present');
}

for (const card of document.querySelectorAll('.card[id^="card-"]')) {
  const key = card.id.slice('card-'.length);
  card.querySelectorAll('button').forEach(b => b.onclick = () => start(b.dataset.action, key));
}
showScan();
refresh();
setInterval(refresh, 1000);
