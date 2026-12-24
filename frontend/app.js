// SteelSight AI Frontend Controller

const isLocal = ['localhost', '127.0.0.1'].includes(window.location.hostname);
const API_BASE = (window.API_BASE_URL || (isLocal ? '' : 'https://web-production-4ed41ef9.up.railway.app')).replace(/\/+$/, '');
const apiUrl = (path) => (path && path.startsWith('http') ? path : `${API_BASE}${path}`);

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
let currentDetections = [];

document.addEventListener('DOMContentLoaded', () => {
  initDropZone();
  initConfidenceSlider();
  loadHealthStatus();
  loadSamples();
  loadHistoryAndAnalytics();
  renderDefectGuide();
  window.addEventListener('resize', positionAnnotationOverlay);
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
    const res = await fetch(apiUrl('/api/health'));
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
    const res = await fetch(apiUrl('/api/samples'));
    const samples = await res.json();
    container.innerHTML = samples
      .map(
        (s) => {
          const sampleUrl = apiUrl(s.url);
          return `
        <button type="button" class="sample-card rounded-lg p-2 text-left" data-sample="${s.filename}" onclick="selectSample('${s.filename}', '${sampleUrl}', this)">
          <img src="${sampleUrl}" alt="${s.title}" class="w-full h-16 object-cover rounded mb-1.5 border border-[#1F2937]" />
          <div class="text-[11px] font-semibold text-slate-200 truncate">${s.title}</div>
          <div class="text-[10px] text-slate-400 truncate">${s.subtitle}</div>
        </button>
      `;
        }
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
  requestAnimationFrame(positionAnnotationOverlay);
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
  formData.append('normalize_grayscale', document.getElementById('normalize-grayscale').checked ? 'true' : 'false');
  formData.append('batch_id', document.getElementById('meta-batch').value);
  formData.append('coil_number', document.getElementById('meta-coil').value);
  formData.append('line_id', document.getElementById('meta-line').value);
  formData.append('inspector_name', document.getElementById('meta-inspector').value);

  try {
    const res = await fetch(apiUrl('/api/inspect'), { method: 'POST', body: formData });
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
  currentDetections = data.detections || [];

  const annImg = document.getElementById('img-annotated');
  const annPh = document.getElementById('placeholder-annotated');
  annImg.onload = () => {
    renderAnnotationOverlay(currentDetections);
  };
  annImg.src = data.annotated_image_base64 || apiUrl(data.annotated_image_url);
  annImg.classList.remove('hidden');
  annPh.classList.add('hidden');

  document.getElementById('inf-time-badge').textContent = `${data.inference_time_ms.toFixed(2)} ms`;
  document.getElementById('res-uid').textContent = data.inspection_uid;
  document.getElementById('res-severity').textContent = data.max_severity;
  document.getElementById('res-engine').textContent = data.model_mode;

  const badge = document.getElementById('qa-status-badge');
  const reasonBanner = document.getElementById('review-reason-banner');
  if (data.status === 'PASS') {
    badge.className = 'px-4 py-1.5 rounded-md font-mono font-bold text-sm bg-emerald-500/15 text-emerald-400 border border-emerald-500/40';
    badge.textContent = 'PASS — CLEAN SHEET';
  } else if (data.status === 'REVIEW REQUIRED') {
    badge.className = 'px-4 py-1.5 rounded-md font-mono font-bold text-sm bg-amber-500/20 text-amber-300 border border-amber-500/50';
    badge.textContent = `REVIEW REQUIRED — ${data.defect_count} CANDIDATE${data.defect_count === 1 ? '' : 'S'}`;
  } else {
    badge.className = 'px-4 py-1.5 rounded-md font-mono font-bold text-sm bg-red-500/15 text-red-400 border border-red-500/40';
    badge.textContent = `FAIL — ${data.defect_count} DEFECT${data.defect_count > 1 ? 'S' : ''}`;
  }

  const qm = data.quality_metrics || {};
  const qmText = qm.preprocessing_mode
    ? `Sat: ${qm.mean_saturation ?? '--'} | Blur: ${qm.blur_score ?? '--'} | ${qm.preprocessing_mode}`
    : '';
  if (data.review_reason) {
    reasonBanner.textContent = `${data.review_reason}${qmText ? ' (' + qmText + ')' : ''}`;
    reasonBanner.classList.remove('hidden');
  } else {
    reasonBanner.textContent = '';
    reasonBanner.classList.add('hidden');
  }

  const flagBtn = document.getElementById('flag-feedback-btn');
  flagBtn.disabled = false;
  flagBtn.className = 'inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-[#1F2937] hover:bg-slate-700 text-amber-300 border border-slate-700 font-semibold text-xs transition';
  flagBtn.innerHTML = '<span>Flag Misdetection</span>';

  document.getElementById('download-pdf-btn').disabled = false;

  const tbody = document.getElementById('detections-tbody');
  if (!currentDetections.length) {
    renderAnnotationOverlay([]);
    tbody.innerHTML = `
      <tr>
        <td colspan="5" class="py-6 text-center text-xs font-mono text-emerald-400">
          No surface defects detected above threshold (${data.confidence_threshold.toFixed(2)}). Sheet passed QA.
        </td>
      </tr>`;
    return;
  }

  tbody.innerHTML = currentDetections
    .map((det, idx) => {
      const color = CLASS_COLORS[det.class_name] || '#F59E0B';
      const bboxText = det.bbox.map((v) => Math.round(v)).join(', ');
      return `
        <tr class="hover:bg-[#161F30] cursor-pointer" data-det-idx="${idx}" onmouseenter="highlightDetection(${idx})" onmouseleave="clearDetectionHighlight()">
          <td class="py-2.5 px-3 font-mono text-xs text-slate-400">#${idx + 1}</td>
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

function positionAnnotationOverlay() {
  const container = document.getElementById('annotated-container');
  const img = document.getElementById('img-annotated');
  const overlay = document.getElementById('annotation-overlay');
  if (!container || !img || !overlay || img.classList.contains('hidden') || !img.naturalWidth) {
    return;
  }
  const cw = container.clientWidth;
  const ch = container.clientHeight;
  const scale = Math.min(cw / img.naturalWidth, ch / img.naturalHeight);
  const rw = img.naturalWidth * scale;
  const rh = img.naturalHeight * scale;
  overlay.style.left = `${(cw - rw) / 2}px`;
  overlay.style.top = `${(ch - rh) / 2}px`;
  overlay.style.width = `${rw}px`;
  overlay.style.height = `${rh}px`;
}

function renderAnnotationOverlay(detections) {
  const overlay = document.getElementById('annotation-overlay');
  clearDetectionHighlight();
  if (!detections || !detections.length) {
    overlay.innerHTML = '';
    overlay.classList.add('hidden');
    return;
  }
  positionAnnotationOverlay();
  overlay.classList.remove('hidden');
  overlay.innerHTML = detections
    .map((det, idx) => {
      const [nx1, ny1, nx2, ny2] = det.norm_bbox;
      const color = CLASS_COLORS[det.class_name] || '#F59E0B';
      return `<div class="overlay-bbox" data-det-idx="${idx}" style="left:${nx1 * 100}%;top:${ny1 * 100}%;width:${(nx2 - nx1) * 100}%;height:${(ny2 - ny1) * 100}%;--box-color:${color}" onmouseenter="highlightDetection(${idx})" onmouseleave="clearDetectionHighlight()"></div>`;
    })
    .join('');
}

function highlightDetection(idx) {
  const det = currentDetections[idx];
  if (!det) return;
  document.querySelectorAll('.overlay-bbox').forEach((el) => {
    el.classList.toggle('active', Number(el.dataset.detIdx) === idx);
  });
  document.querySelectorAll('#detections-tbody tr').forEach((tr) => {
    tr.classList.toggle('det-row-active', Number(tr.dataset.detIdx) === idx);
  });

  const container = document.getElementById('annotated-container');
  const overlay = document.getElementById('annotation-overlay');
  const tooltip = document.getElementById('annotation-tooltip');
  const boxEl = overlay.querySelector(`.overlay-bbox[data-det-idx="${idx}"]`);
  if (!boxEl || !container) return;

  const color = CLASS_COLORS[det.class_name] || '#F59E0B';
  tooltip.innerHTML = `<span style="color:${color}">#${idx + 1}</span> ${det.class_name} — ${Math.round(det.confidence * 100)}% <span class="text-slate-400">(${det.severity})</span>`;
  tooltip.style.borderColor = color;
  tooltip.classList.remove('hidden');

  const cRect = container.getBoundingClientRect();
  const bRect = boxEl.getBoundingClientRect();
  const tW = tooltip.offsetWidth;
  const tH = tooltip.offsetHeight;

  let left = bRect.left - cRect.left;
  let top = bRect.top - cRect.top - tH - 6;
  if (top < 4) top = bRect.bottom - cRect.top + 6;
  left = Math.max(4, Math.min(cRect.width - tW - 4, left));
  top = Math.max(4, Math.min(cRect.height - tH - 4, top));

  tooltip.style.left = `${left}px`;
  tooltip.style.top = `${top}px`;
}

function clearDetectionHighlight() {
  document.querySelectorAll('.overlay-bbox.active').forEach((el) => el.classList.remove('active'));
  document.querySelectorAll('#detections-tbody tr.det-row-active').forEach((tr) => tr.classList.remove('det-row-active'));
  const tooltip = document.getElementById('annotation-tooltip');
  if (tooltip) tooltip.classList.add('hidden');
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
  window.location.href = apiUrl(`/api/report/${currentInspectionId}`);
}

async function loadHistoryAndAnalytics(throwOnError = false) {
  try {
    const res = await fetch(apiUrl('/api/analytics'), { cache: 'no-store' });
    if (!res.ok) throw new Error(`Analytics HTTP ${res.status}`);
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

    const clearBtn = document.getElementById('clear-history-btn');
    if (clearBtn) {
      clearBtn.disabled = Number(stats.total_inspections) === 0;
    }

    renderClassChart(stats.defects_by_class || {});
  } catch (err) {
    if (throwOnError) throw err;
  }
  await loadInspectionsTable(throwOnError);
}

let refreshResetTimer = null;

async function handleRefreshData() {
  const btn = document.getElementById('refresh-data-btn');
  const icon = document.getElementById('refresh-data-icon');
  const label = document.getElementById('refresh-data-label');
  const updatedEl = document.getElementById('last-updated-label');
  if (!btn || !icon || !label) return;

  if (refreshResetTimer) {
    clearTimeout(refreshResetTimer);
    refreshResetTimer = null;
  }

  const baseCls = 'inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-[#111827] hover:bg-[#1F2937] disabled:opacity-60 disabled:cursor-not-allowed border border-[#1F2937] text-xs font-mono text-slate-300 transition';
  btn.disabled = true;
  btn.className = baseCls;
  icon.classList.add('icon-spin');
  label.textContent = 'Refreshing...';

  try {
    await Promise.all([
      loadHistoryAndAnalytics(true),
      new Promise((resolve) => setTimeout(resolve, 350)),
    ]);
    icon.classList.remove('icon-spin');
    btn.className = 'inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-emerald-500/10 border border-emerald-500/40 text-xs font-mono text-emerald-300 transition';
    label.textContent = '✓ Updated';
    if (updatedEl) {
      const now = new Date();
      updatedEl.textContent = `Last updated: ${now.toTimeString().slice(0, 8)}`;
    }
    refreshResetTimer = setTimeout(() => {
      btn.disabled = false;
      btn.className = baseCls;
      label.textContent = 'Refresh Data';
    }, 1500);
  } catch (err) {
    console.error('Refresh Data failed:', err);
    icon.classList.remove('icon-spin');
    btn.className = 'inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-red-500/10 border border-red-500/45 text-xs font-mono text-red-400 transition';
    label.textContent = 'Refresh failed';
    refreshResetTimer = setTimeout(() => {
      btn.disabled = false;
      btn.className = baseCls;
      label.textContent = 'Refresh Data';
    }, 2000);
  }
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

async function loadInspectionsTable(throwOnError = false) {
  const search = document.getElementById('filter-search').value;
  const status = document.getElementById('filter-status').value;
  const defectClass = document.getElementById('filter-class').value;

  const params = new URLSearchParams();
  if (status && status !== 'ALL') params.set('status', status);
  if (defectClass && defectClass !== 'ALL') params.set('defect_class', defectClass);
  if (search.trim()) params.set('search', search.trim());

  const tbody = document.getElementById('history-tbody');
  try {
    const res = await fetch(apiUrl(`/api/inspections?${params.toString()}`), { cache: 'no-store' });
    if (!res.ok) throw new Error(`Inspections HTTP ${res.status}`);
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
            : r.status === 'REVIEW REQUIRED'
              ? 'bg-amber-500/20 text-amber-300 border-amber-500/50'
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
              <button onclick="openFeedbackModal(${r.id})" class="px-2.5 py-1 rounded bg-amber-500/10 hover:bg-amber-500/25 border border-amber-500/30 text-xs font-mono text-amber-300">Flag</button>
              <a href="${apiUrl(`/api/report/${r.id}`)}" class="inline-block px-2.5 py-1 rounded bg-blue-600/20 hover:bg-blue-600/40 border border-blue-500/40 text-xs font-mono text-blue-300">PDF</a>
              <button onclick="deleteRecord(${r.id})" class="px-2 py-1 rounded bg-red-500/10 hover:bg-red-500/25 text-xs font-mono text-red-400">Del</button>
            </td>
          </tr>
        `;
      })
      .join('');
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="7" class="py-8 text-center text-xs font-mono text-red-400">Failed to load inspection history.</td></tr>`;
    if (throwOnError) throw err;
  }
}

async function openDetailModal(id) {
  const res = await fetch(apiUrl(`/api/inspections/${id}`));
  if (!res.ok) return;
  const r = await res.json();
  document.getElementById('modal-title').textContent = `${r.inspection_uid} (${r.status})`;
  document.getElementById('modal-subtitle').textContent = `Batch: ${r.batch_id} | Coil: ${r.coil_number} | Inspector: ${r.inspector_name} | Engine: ${r.model_mode}`;
  document.getElementById('modal-orig-img').src = apiUrl(r.original_image_url);
  document.getElementById('modal-ann-img').src = apiUrl(r.annotated_image_url);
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

let feedbackTargetId = null;

function openFeedbackModal(targetId) {
  feedbackTargetId = targetId || currentInspectionId;
  if (!feedbackTargetId) return;
  document.getElementById('fb-corrected-class').value = '';
  document.getElementById('fb-note').value = '';
  document.getElementById('feedback-modal').classList.remove('hidden');
}

function closeFeedbackModal() {
  document.getElementById('feedback-modal').classList.add('hidden');
}

async function submitFeedback() {
  if (!feedbackTargetId) return;
  const submitBtn = document.getElementById('fb-submit-btn');
  submitBtn.disabled = true;
  try {
    const res = await fetch(apiUrl(`/api/inspections/${feedbackTargetId}/feedback`), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        issue_type: document.getElementById('fb-issue-type').value,
        corrected_class: document.getElementById('fb-corrected-class').value || null,
        note: document.getElementById('fb-note').value.trim(),
      }),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || 'Feedback submission failed');
    }
    closeFeedbackModal();
    if (feedbackTargetId === currentInspectionId) {
      const flagBtn = document.getElementById('flag-feedback-btn');
      flagBtn.disabled = true;
      flagBtn.className = 'inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-slate-800 text-slate-400 border border-slate-700 font-mono text-xs';
      flagBtn.innerHTML = '<span>Flagged &#10003;</span>';
    }
  } catch (err) {
    alert(`Error: ${err.message}`);
  } finally {
    submitBtn.disabled = false;
  }
}

async function deleteRecord(id) {
  if (!confirm('Delete this inspection record?')) return;
  await fetch(apiUrl(`/api/inspections/${id}`), { method: 'DELETE' });
  loadHistoryAndAnalytics();
}

async function clearAllHistory() {
  if (!confirm('Delete all inspection history? This cannot be undone.')) return;
  const btn = document.getElementById('clear-history-btn');
  if (btn) btn.disabled = true;
  try {
    const res = await fetch(apiUrl('/api/inspections'), { method: 'DELETE' });
    if (!res.ok) {
      throw new Error('Failed to clear inspection history');
    }
    await loadHistoryAndAnalytics();
  } catch (err) {
    alert(`Error: ${err.message}`);
  }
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
