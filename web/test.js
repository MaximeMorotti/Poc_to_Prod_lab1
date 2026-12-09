// Test page: the top 5 Tags of every model for one Title, side by side.

const TOP_TAGS = 5;

function header(model) {
  const detail = model.missing
    ? `pas encore entraîné - <a href="/">l'entraîner ou le télécharger</a>`
    : `threshold ${model.threshold.toFixed(3)}`;
  return `<th>${esc(model.name)}<br><small>${detail}</small></th>`;
}

function cell(tag) {
  if (!tag) return '<td></td>';
  const percent = (tag.score * 100).toFixed(1);
  return `<td class="${tag.suggested ? '' : 'off'}"><span class="tag">${esc(tag.tag)}</span> ${percent}%
    <div class="bar" style="width:${percent}%"></div></td>`;
}

function table(models) {
  let rows = '';
  for (let rank = 0; rank < TOP_TAGS; rank++) rows += '<tr>' + models.map(m => cell(m.tags[rank])).join('') + '</tr>';
  return `<table><tr>${models.map(header).join('')}</tr>${rows}</table>`;
}

document.getElementById('form').onsubmit = async event => {
  event.preventDefault();
  const title = document.getElementById('title').value.trim();
  if (!title) return;
  const out = document.getElementById('out');
  out.textContent = 'Calcul...';
  try {
    const response = await fetch('/predict', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({title}),
    });
    const body = await response.json();
    if (!response.ok) throw new Error(body.error || 'HTTP ' + response.status);
    out.innerHTML = table(body);
  } catch (error) {
    out.innerHTML = `<p class="error"><b>Erreur :</b> ${esc(error.message)}</p>`;
  }
};
