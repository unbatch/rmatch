import init, { dedupe_csv_json, preset_model_toml } from './pkg/rmatch_wasm.js';

const statusEl = document.getElementById('status');
const csvEl = document.getElementById('csvInput');
const fileEl = document.getElementById('fileInput');
const presetEl = document.getElementById('presetSelect');
const btnRun = document.getElementById('btnRun');
const btnDownload = document.getElementById('btnDownload');
const resultsEl = document.getElementById('results');
const kpisEl = document.getElementById('kpis');
const clustersEl = document.getElementById('clustersOut');
const waterfallsEl = document.getElementById('waterfallsOut');

let lastGoldenCsv = '';
let wasmReady = false;

const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

function renderWaterfall(wf) {
  const mkBar = v => {
    const w = Math.min(50, Math.abs(v) / 16 * 50).toFixed(1);
    return v >= 0 ? `<div class="bar-pos" style="width:${w}%"></div>` : `<div class="bar-neg" style="width:${w}%"></div>`;
  };
  let rows = `<div class="wf-row"><span class="mono muted">prior (λ)</span><span class="muted">base prior odds</span><div class="bar-track"><div class="bar-mid"></div>${mkBar(wf.prior_log2_odds)}</div><span class="mono" style="text-align:right">${wf.prior_log2_odds.toFixed(2)}</span></div>`;
  for (const st of wf.steps || []) {
    const tfTag = Math.abs(st.tf_adjustment_log2 || 0) > 1e-6 ? ` · <span class="mono" style="color:var(--accent)">TF ${st.tf_adjustment_log2 >= 0 ? '+' : ''}${st.tf_adjustment_log2.toFixed(2)}</span>` : '';
    const vetoTag = st.vetoed ? ' <strong style="color:var(--red)">[VETO]</strong>' : '';
    rows += `<div class="wf-row"><span class="mono">${esc(st.comparison)}</span><span><code>${esc(st.left_value)}</code> vs <code>${esc(st.right_value)}</code> · <span class="muted">${esc(st.level_label)}</span>${tfTag}${vetoTag}</span><div class="bar-track"><div class="bar-mid"></div>${mkBar(st.bayes_factor_log2)}</div><span class="mono" style="text-align:right">${st.bayes_factor_log2 >= 0 ? '+' : ''}${st.bayes_factor_log2.toFixed(2)}</span></div>`;
  }
  const vetoNote = wf.veto_reason ? `<div class="muted" style="margin-bottom:6px">Veto: <code style="color:var(--red)">${esc(wf.veto_reason)}</code></div>` : '';
  return `<div class="wf-card"><div class="wf-head"><div><strong class="mono">${esc(wf.left_id)}</strong> ↔ <strong class="mono">${esc(wf.right_id)}</strong></div><div class="mono">${esc(wf.decision)} · p=${wf.match_probability.toFixed(4)} (${wf.match_weight.toFixed(2)} bits)</div></div>${vetoNote}${rows}</div>`;
}

async function loadFile(f) {
  if (!f) return;
  csvEl.value = await f.text();
  statusEl.textContent = `Loaded ${f.name} (${f.size.toLocaleString()} bytes) locally.`;
}

async function boot() {
  try {
    await init();
    wasmReady = true;
    statusEl.textContent = 'WASM ready. Drop any CSV — all normalization, blocking, Fellegi-Sunter scoring, and anti-chaining run locally.';
  } catch (e) {
    statusEl.textContent = 'Build WASM bundle first: wasm-pack build crates/rmatch-wasm --target web --out-dir demo/pkg (' + e.message + ')';
  }
}

fileEl.addEventListener('change', async (e) => {
  await loadFile(e.target.files?.[0]);
});

for (const evName of ['dragenter', 'dragover']) {
  csvEl.addEventListener(evName, (e) => {
    e.preventDefault();
    csvEl.classList.add('drop-active');
  });
}
for (const evName of ['dragleave', 'drop']) {
  csvEl.addEventListener(evName, (e) => {
    e.preventDefault();
    csvEl.classList.remove('drop-active');
  });
}
csvEl.addEventListener('drop', async (e) => {
  const f = e.dataTransfer?.files?.[0];
  await loadFile(f);
});

btnRun.addEventListener('click', () => {
  if (!wasmReady) return;
  const t0 = performance.now();
  try {
    const runEm = document.getElementById('chkEm').checked;
    const presetName = presetEl?.value || '';
    const modelToml = presetName ? preset_model_toml(presetName) : '';
    const raw = dedupe_csv_json(csvEl.value, modelToml, runEm);
    const data = JSON.parse(raw);
    const ms = (performance.now() - t0).toFixed(2);
    statusEl.textContent = `Resolved ${data.summary.record_count} records into ${data.summary.cluster_count} entities in ${ms} ms (0 network requests).`;
    lastGoldenCsv = data.golden_csv || '';
    btnDownload.disabled = !lastGoldenCsv;
    resultsEl.style.display = '';
    kpisEl.innerHTML = [
      ['Records', data.summary.record_count],
      ['Entities', data.summary.cluster_count],
      ['Multi-Record Clusters', data.summary.multi_record_clusters],
      ['Anti-Chaining Splits', data.summary.anti_chaining_splits],
      ['Candidates Scored', data.blocking.total_pairs_emitted],
      ['Time (WASM)', ms + ' ms'],
    ].map(([l, v]) => `<div class="kpi"><div class="l">${l}</div><div class="v">${v}</div></div>`).join('');

    clustersEl.innerHTML = (data.top_clusters || []).map(c => `
      <div style="margin-bottom:14px">
        <strong>Cluster #${c.cluster_id}</strong> <span class="muted">(${c.size} records · confidence ${c.confidence.toFixed(3)})</span>
        <table><thead><tr><th>Key</th><th>Attributes</th></tr></thead><tbody>
          ${c.members.map(m => `<tr><td class="mono">${esc(m.record_key)}</td><td>${esc(Object.entries(m.attributes).map(([k,v]) => k + '=' + v).join(' · '))}</td></tr>`).join('')}
        </tbody></table>
      </div>`).join('') || '<p class="muted">No duplicate clusters detected.</p>';

    waterfallsEl.innerHTML = (data.waterfalls || []).map(renderWaterfall).join('') || '<p class="muted">No scored candidate pairs above review threshold.</p>';
  } catch (e) {
    statusEl.textContent = 'Error: ' + e;
  }
});

btnDownload.addEventListener('click', () => {
  const blob = new Blob([lastGoldenCsv], { type: 'text/csv;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'golden_records.csv';
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

boot();
