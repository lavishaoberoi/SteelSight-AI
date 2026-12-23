// SteelSight AI Frontend Controller

const CLASS_COLORS = {
  crazing: '#F59E0B',
  inclusion: '#EF4444',
  patches: '#3B82F6',
  pitted_surface: '#A855F7',
  'rolled-in_scale': '#EC4899',
  scratches: '#10B981',
};

const DEFECT_GUIDE = [
  {
    name: 'crazing',
    title: 'Crazing',
    severity: 'HIGH / CRITICAL',
    cause: 'Excessive thermal stress or uneven cooling rates during hot rolling and annealing cycles.',
    appearance: 'Fine, interconnected network of micro-cracks resembling spiderwebs across the sheet surface.',
    criteria: 'Reject coil section if crack network exceeds 15 mm span or penetrates > 0.1 mm depth.',
  },
  {
    name: 'inclusion',
    title: 'Inclusion',
    severity: 'HIGH / CRITICAL',
    cause: 'Non-metallic slag, refractory particles, or deoxidation products entrapped during continuous casting.',
    appearance: 'Dark, elongated or irregular embedded spots often aligned along the rolling direction.',
    criteria: 'Immediate FAIL for automotive/exposed grades; check ultrasonic internal soundness.',
  },
  {
    name: 'patches',
    title: 'Patches',
    severity: 'MEDIUM',
    cause: 'Localized surface oxidation, uneven pickling acid exposure, or emulsion residue before annealing.',
    appearance: 'Broad, irregular discolored or matte zones contrasting against bright metallic steel.',
    criteria: 'Flag for re-pickling or surface conditioning if contrast exceeds gloss tolerance.',
  },
  {
    name: 'pitted_surface',
    title: 'Pitted Surface',
    severity: 'HIGH',
    cause: 'Localized chemical corrosion, over-pickling, or gas porosity exposed during cold reduction.',
    appearance: 'Clusters of small dark circular craters or pinholes distributed across the strip.',
    criteria: 'Reject if pit density exceeds 5 pits per 100 cm2 or compromises coating adhesion.',
  },
  {
    name: 'rolled-in_scale',
    title: 'Rolled-in Scale',
    severity: 'MEDIUM / HIGH',
    cause: 'Incomplete high-pressure descaling prior to hot-strip finishing stands, pressing oxide into metal.',
    appearance: 'Rough, flaky, dark-gray textured streaks or fish-scale impressions.',
    criteria: 'Adjust descaler header pressure; divert affected length to secondary/non-exposed grade.',
  },
  {
    name: 'scratches',
    title: 'Scratches',
    severity: 'LOW / MEDIUM',
    cause: 'Mechanical abrasion from seized guide rolls, burr buildup, or debris on coiler mandrels.',
    appearance: 'Sharp, straight or slightly curved bright/dark linear grooves along or across the strip.',
    criteria: 'Inspect line rolls immediately if recurring at fixed intervals; reject deep gouges.',
  },
];

let selectedFile = null;
let selectedSample = null;
let currentInspectionId = null;
let currentViewMode = 'side-by-side';

document.addEventListener('DOMContentLoaded', () => {
  initDropZone();
  initConfidenceSlider();
  loadHealthStatus();
  loadSamples();
  loadHistoryAndAnalytics();
  renderDefectGuide();
});

function switchView(viewName) {
  ['overview', 'workspace', 'history', 'guide'].forEach((name) => {
    const el = document.getElementById(`view-${name}`);
    if (el) el.classList.toggle('hidden', name !== viewName);
  });
  document.querySelectorAll('.nav-tab').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.tab === viewName);
  });
  if (viewName === 'history' || viewName === 'overview') {
    loadHistoryAndAnalytics();
  }
}

async function loadHealthStatus() {
  const badge = document.getElementById('model-status-badge');
  try {
    const res = await fetch('/api/health');
    const data = await res.json();
    const isCustom = Boolean(data.is_custom_model);
    badge.innerHTML = isCustom
      ? `<span class="w-2 h-2 rounded-full bg-emerald-400"></span><span class="text-emerald-300">YOLOv8 Active (${data.model_mode})</span>`
      : `<span class="w-2 h-2 rounded-full bg-amber-400"></span><span class="text-amber-300">Demo Mode (OpenCV Fallback)</span>`;
  } catch {
    badge.innerHTML = `<span class="w-2 h-2 rounded-full bg-red-500"></span><span class="text-red-400">Backend Offline</span>`;
  }
}

function initConfidenceSlider() {
  const slider = document.getElementById('conf-slider');
  const label = document.getElementById('conf-value');
  slider.addEventListener('input', () => {
    label.textContent = Number(slider.value).toFixed(2);
  });
}

function initDropZone() {
  const zone = document.getElementById('drop-zone');
  const input = document.getElementById('file-input');

  zone.addEventListener('click', () => input.click());
  zone.addEventListener('dragover', (e) => {
    e.preventDefault();
    zone.classList.add('dragover');
  });
  zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
  zone.addEventListener('drop', (e) => {
    e.preventDefault();
    zone.classList.remove('dragover');
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileSelected(e.dataTransfer.files[0]);
    }
  });
  input.addEventListener('change', () => {
    if (input.files && input.files[0]) {
      handleFileSelected(input.files[0]);
    }
  });
}

function handleFileSelected(file) {
  selectedFile = file;
  selectedSample = null;
  document.querySelectorAll('.sample-card').forEach((c) => c.classList.remove('selected'));
  document.getElementById('selected-file-label').textContent = `Selected: ${file.name}`;

  const reader = new FileReader();
  reader.onload = (ev) => showOriginalPreview(ev.target.result);
  reader.readAsDataURL(file);
}

function showOriginalPreview(src) {
  const img = document.getElementById('img-original');
  const ph = document.getElementById('placeholder-original');
  img.src = src;
  img.onload = () => {
    document.getElementById('orig-dims').textContent = `${img.naturalWidth}x${img.naturalHeight}px`;
  };
  img.classList.remove('hidden');
  ph.classList.add('hidden');
}

async function loadSamples() {
  const container = document.getElementById('sample-gallery');
  try {
    const res = await fetch('/api/samples');
    const samples = await res.json();
    container.innerHTML = samples
      .map(
        (s) => `
        <button type="button" class="sample-card rounded-lg p-2 text-left" data-sample="${s.filename}" onclick="selectSample('${s.filename}', '${s.url}', this)">
          <img src="${s.url}" alt="${s.title}" class="w-full h-16 object-cover rounded mb-1.5 border border-[#1F2937]" />
          <div class="text-[11px] font-semibold text-slate-200 truncate">${s.title}</div>
          <div class="text-[10px] text-slate-400 truncate">${s.subtitle}</div>
        </button>
      `
      )
      .join('');
  } catch {
    container.innerHTML = `<p class="col-span-2 text-xs text-slate-500">Failed to load samples.</p>`;
  }
}

function selectSample(filename, url, el) {
  selectedSample = filename;
  selectedFile = null;
  document.getElementById('selected-file-label').textContent = `Sample: ${filename}`;
  document.querySelectorAll('.sample-card').forEach((c) => c.classList.remove('selected'));
  el.classList.add('selected');
  showOriginalPreview(url);
}

function setImageViewMode(mode) {
  currentViewMode = mode;
  document.querySelectorAll('.view-toggle-btn').forEach((btn) => {
    const active = btn.dataset.mode === mode;
    btn.className = active
      ? 'view-toggle-btn px-3 py-1 text-xs font-medium rounded-md bg-blue-600 text-white'
      : 'view-toggle-btn px-3 py-1 text-xs font-medium rounded-md text-slate-400 hover:text-white';
  });

  const stage = document.getElementById('image-stage');
  const origPanel = document.getElementById('panel-original');
  const annPanel = document.getElementById('panel-annotated');

  if (mode === 'side-by-side') {
    stage.className = 'grid grid-cols-1 md:grid-cols-2 gap-4';
    origPanel.classList.remove('hidden');
    annPanel.classList.remove('hidden');
  } else if (mode === 'original') {
    stage.className = 'grid grid-cols-1 gap-4';
    origPanel.classList.remove('hidden');
    annPanel.classList.add('hidden');
  } else {
    stage.className = 'grid grid-cols-1 gap-4';
    origPanel.classList.add('hidden');
    annPanel.classList.remove('hidden');
  }
}

async function runInspection() {
  if (!selectedFile && !selectedSample) {
    alert('Please upload a steel sheet image or click a quick-test sample first.');
    return;
  }

  const btn = document.getElementById('run-inspect-btn');
  btn.disabled = true;
  btn.innerHTML = `<span class="font-mono text-xs">RUNNING INFERENCE...</span>`;

  const formData = new FormData();
  if (selectedFile) {
    formData.append('file', selectedFile);
  } else {
    formData.append('sample_name', selectedSample);
  }
  formData.append('confidence', document.getElementById('conf-slider').value);
  formData.append('batch_id', document.getElementById('meta-batch').value);
  formData.append('coil_number', document.getElementById('meta-coil').value);
  formData.append('line_id', document.getElementById('meta-line').value);
  formData.append('inspector_name', document.getElementById('meta-inspector').value);

  try {
    const res = await fetch('/api/inspect', { method: 'POST', body: formData });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || 'Inspection failed');
    }
    renderInspectionResult(data);
    loadHistoryAndAnalytics();
  } catch (err) {
    alert(`Error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.innerHTML = `
      <svg class="w-4 h-4" fill="none" stroke="currentColor" stroke-width="2.5" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" /></svg>
      <span>Run YOLOv8 Inspection</span>
    `;
  }
}

function renderInspectionResult(data) {
  currentInspectionId = data.id;

  const annImg = document.getElementById('img-annotated');
  const annPh = document.getElementById('placeholder-annotated');
  annImg.src = data.annotated_image_base64 || data.annotated_image_url;
  annImg.classList.remove('hidden');
  annPh.classList.add('hidden');

  document.getElementById('inf-time-badge').textContent = `${data.inference_time_ms.toFixed(2)} ms`;
  document.getElementById('res-uid').textContent = data.inspection_uid;
  document.getElementById('res-severity').textContent = data.max_severity;
  document.getElementById('res-engine').textContent = data.model_mode;

  const badge = document.getElementById('qa-status-badge');
  if (data.status === 'PASS') {
    badge.className = 'px-4 py-1.5 rounded-md font-mono font-bold text-sm bg-emerald-500/15 text-emerald-400 border border-emerald-500/40';
    badge.textContent = 'PASS — CLEAN SHEET';
  } else {
    badge.className = 'px-4 py-1.5 rounded-md font-mono font-bold text-sm bg-red-500/15 text-red-400 border border-red-500/40';
    badge.textContent = `FAIL — ${data.defect_count} DEFECT${data.defect_count > 1 ? 'S' : ''}`;
  }

  document.getElementById('download-pdf-btn').disabled = false;

  const tbody = document.getElementById('detections-tbody');
  if (!data.detections || data.detections.length === 0) {
    tbody.innerHTML = `
      <tr>
        <td colspan="5" class="py-6 text-center text-xs font-mono text-emerald-400">
          No surface defects detected above threshold (${data.confidence_threshold.toFixed(2)}). Sheet passed QA.
        </td>
      </tr>`;
    return;
  }

  tbody.innerHTML = data.detections
    .map((det, idx) => {
      const color = CLASS_COLORS[det.class_name] || '#F59E0B';
      const bboxText = det.bbox.map((v) => Math.round(v)).join(', ');
      return `
        <tr class="hover:bg-[#161F30]">
          <td class="py-2.5 px-3 font-mono text-xs text-slate-400">${idx + 1}</td>
          <td class="py-2.5 px-3">
            <span class="inline-flex items-center gap-2 font-medium text-white">
              <span class="w-2.5 h-2.5 rounded-full" style="background:${color}"></span>
              <span>${det.class_name}</span>
            </span>
          </td>
          <td class="py-2.5 px-3 font-mono text-xs text-amber-300">${(det.confidence * 100).toFixed(1)}%</td>
          <td class="py-2.5 px-3">${renderSeverityBadge(det.severity)}</td>
          <td class="py-2.5 px-3 font-mono text-xs text-slate-300">[${bboxText}]</td>
        </tr>
      `;
    })
    .join('');
}

function renderSeverityBadge(sev) {
  const styles = {
    CRITICAL: 'bg-red-500/20 text-red-300 border-red-500/40',
    HIGH: 'bg-amber-500/20 text-amber-300 border-amber-500/40',
    MEDIUM: 'bg-blue-500/20 text-blue-300 border-blue-500/40',
    LOW: 'bg-slate-700/60 text-slate-300 border-slate-600',
  };
  return `<span class="px-2 py-0.5 rounded text-[11px] font-mono border ${styles[sev] || styles.LOW}">${sev}</span>`;
}

function downloadCurrentReport() {
  if (!currentInspectionId) return;
  window.location.href = `/api/report/${currentInspectionId}`;
}

async function loadHistoryAndAnalytics() {
  try {
    const res = await fetch('/api/analytics');
    const stats = await res.json();

    // Overview KPIs
    document.getElementById('ov-total').textContent = stats.total_inspections;
    document.getElementById('ov-pass-rate').textContent = `${stats.pass_rate.toFixed(1)}%`;
    document.getElementById('ov-avg-ms').textContent = `${stats.avg_inference_ms.toFixed(1)} ms`;
    document.getElementById('ov-defects').textContent = stats.total_defects;

    // History KPIs
    document.getElementById('kpi-total').textContent = stats.total_inspections;
    document.getElementById('kpi-pass-fail').textContent = `${stats.pass_rate.toFixed(1)}% / ${stats.fail_rate.toFixed(1)}%`;
    document.getElementById('kpi-avg-ms').textContent = `${stats.avg_inference_ms.toFixed(1)} ms`;
    document.getElementById('kpi-defects').textContent = stats.total_defects;

    renderClassChart(stats.defects_by_class || {});
  } catch {
    // Ignore transient startup errors
  }
  loadInspectionsTable();
}

function renderClassChart(counts) {
  const container = document.getElementById('class-chart');
  const entries = Object.entries(counts);
  const maxVal = Math.max(1, ...entries.map(([, v]) => v));

  container.innerHTML = entries
    .map(([cls, count]) => {
      const pct = Math.round((count / maxVal) * 100);
      const color = CLASS_COLORS[cls] || '#3B82F6';
      return `
        <div class="grid grid-cols-12 items-center gap-3 text-xs">
          <div class="col-span-4 sm:col-span-3 font-mono text-slate-300 truncate">${cls}</div>
          <div class="col-span-6 sm:col-span-8 h-3 rounded-full bg-[#0B0F19] border border-[#1F2937] overflow-hidden">
            <div class="h-full rounded-full transition-all duration-300" style="width:${pct}%; background:${color}"></div>
          </div>
          <div class="col-span-2 sm:col-span-1 text-right font-mono font-semibold text-white">${count}</div>
        </div>
      `;
    })
    .join('');
}

async function loadInspectionsTable() {
  const search = document.getElementById('filter-search').value;
  const status = document.getElementById('filter-status').value;
  const defectClass = document.getElementById('filter-class').value;

  const params = new URLSearchParams();
  if (status && status !== 'ALL') params.set('status', status);
  if (defectClass && defectClass !== 'ALL') params.set('defect_class', defectClass);
  if (search.trim()) params.set('search', search.trim());

  const tbody = document.getElementById('history-tbody');
  try {
    const res = await fetch(`/api/inspections?${params.toString()}`);
    const rows = await res.json();
    if (!rows.length) {
      tbody.innerHTML = `<tr><td colspan="7" class="py-8 text-center text-xs font-mono text-slate-500">No inspection records match the active filters.</td></tr>`;
      return;
    }

    tbody.innerHTML = rows
      .map((r) => {
        const statusCls =
          r.status === 'PASS'
            ? 'bg-emerald-500/15 text-emerald-400 border-emerald-500/40'
            : 'bg-red-500/15 text-red-400 border-red-500/40';
        const ts = r.created_at.slice(0, 19).replace('T', ' ');
        return `
          <tr class="hover:bg-[#161F30]">
            <td class="py-3 px-3 font-mono text-xs text-amber-300">${r.inspection_uid}</td>
            <td class="py-3 px-3">
              <div class="font-mono text-xs text-white">${r.batch_id}</div>
              <div class="font-mono text-[11px] text-slate-400">${r.coil_number} &bull; ${r.line_id}</div>
            </td>
            <td class="py-3 px-3"><span class="px-2 py-0.5 rounded text-[11px] font-mono border ${statusCls}">${r.status}</span></td>
            <td class="py-3 px-3 font-mono text-xs text-slate-200">${r.defect_count}</td>
            <td class="py-3 px-3 font-mono text-xs text-blue-400">${Number(r.inference_time_ms).toFixed(1)} ms</td>
            <td class="py-3 px-3 font-mono text-xs text-slate-400">${ts}</td>
            <td class="py-3 px-3 text-right space-x-2 whitespace-nowrap">
              <button onclick="openDetailModal(${r.id})" class="px-2.5 py-1 rounded bg-[#1F2937] hover:bg-slate-700 text-xs font-mono text-slate-200">Inspect</button>
              <a href="/api/report/${r.id}" class="inline-block px-2.5 py-1 rounded bg-blue-600/20 hover:bg-blue-600/40 border border-blue-500/40 text-xs font-mono text-blue-300">PDF</a>
              <button onclick="deleteRecord(${r.id})" class="px-2 py-1 rounded bg-red-500/10 hover:bg-red-500/25 text-xs font-mono text-red-400">Del</button>
            </td>
          </tr>
        `;
      })
      .join('');
  } catch {
    tbody.innerHTML = `<tr><td colspan="7" class="py-8 text-center text-xs font-mono text-red-400">Failed to load inspection history.</td></tr>`;
  }
}

async function openDetailModal(id) {
  const res = await fetch(`/api/inspections/${id}`);
  if (!res.ok) return;
  const r = await res.json();
  document.getElementById('modal-title').textContent = `${r.inspection_uid} (${r.status})`;
  document.getElementById('modal-subtitle').textContent = `Batch: ${r.batch_id} | Coil: ${r.coil_number} | Inspector: ${r.inspector_name} | Engine: ${r.model_mode}`;
  document.getElementById('modal-orig-img').src = r.original_image_url;
  document.getElementById('modal-ann-img').src = r.annotated_image_url;
  document.getElementById('modal-detections').innerHTML = r.detections.length
    ? r.detections
        .map(
          (d, i) =>
            `<div class="py-1 border-b border-[#1F2937]">#${i + 1} <strong>${d.class_name}</strong> — ${(d.confidence * 100).toFixed(1)}% (${d.severity}) — bbox [${d.bbox.map((v) => Math.round(v)).join(', ')}]</div>`
        )
        .join('')
    : '<div class="text-emerald-400">No defects detected.</div>';

  document.getElementById('detail-modal').classList.remove('hidden');
}

function closeDetailModal() {
  document.getElementById('detail-modal').classList.add('hidden');
}

async function deleteRecord(id) {
  if (!confirm('Delete this inspection record?')) return;
  await fetch(`/api/inspections/${id}`, { method: 'DELETE' });
  loadHistoryAndAnalytics();
}

function renderDefectGuide() {
  const grid = document.getElementById('defect-guide-grid');
  grid.innerHTML = DEFECT_GUIDE.map((item) => {
    const color = CLASS_COLORS[item.name] || '#F59E0B';
    return `
      <div class="card-surface p-6 space-y-3 flex flex-col justify-between">
        <div class="space-y-3">
          <div class="flex items-center justify-between">
            <div class="flex items-center gap-2.5">
              <span class="w-3 h-3 rounded-full" style="background:${color}"></span>
              <h3 class="text-base font-bold text-white">${item.title}</h3>
            </div>
            <span class="text-[11px] font-mono px-2 py-0.5 rounded bg-[#0B0F19] border border-[#1F2937] text-slate-300">${item.name}</span>
          </div>
          <div>
            <div class="text-[11px] font-mono text-amber-400 uppercase">Manufacturing Root Cause</div>
            <p class="text-xs text-slate-300 mt-1 leading-relaxed">${item.cause}</p>
          </div>
          <div>
            <div class="text-[11px] font-mono text-blue-400 uppercase">Visual Signature</div>
            <p class="text-xs text-slate-400 mt-1 leading-relaxed">${item.appearance}</p>
          </div>
        </div>
        <div class="pt-3 border-t border-[#1F2937]">
          <div class="text-[11px] font-mono text-emerald-400 uppercase">QA Inspection Criteria</div>
          <p class="text-xs text-slate-300 mt-1 leading-relaxed">${item.criteria}</p>
        </div>
      </div>
    `;
  }).join('');
}
