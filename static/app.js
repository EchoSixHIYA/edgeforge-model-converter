const form = document.querySelector('#convertForm');
const vendor = document.querySelector('#vendor');
const arch = document.querySelector('#architecture');
const platform = document.querySelector('#platform');
const precision = document.querySelector('#precision');
const modelFile = document.querySelector('#modelFile');
const errorBox = document.querySelector('#formError');
const inputSizeFields = document.querySelector('#inputSizeFields');
const inputWidth = document.querySelector('#inputWidth');
const inputHeight = document.querySelector('#inputHeight');
const inputShape = document.querySelector('#inputShape');
const inputSizeHelp = document.querySelector('#inputSizeHelp');
let inputSizeKey = '';
let precisionKey = '';
const watchers = new Map();
const taskRows = new Map();
const cancelRequests = new Set();
const terminalStatuses = ['completed', 'failed', 'canceled'];

function showInputShape(size) {
  inputShape.value = size?.length === 2 ? `1, 3, ${size[1]}, ${size[0]}` : size?.join(', ') || '—';
}

function previewInputShape() {
  showInputShape(inputWidth.value && inputHeight.value ? [inputWidth.value, inputHeight.value] : null);
}

function choosePrecision(allowed, current, contextChanged) {
  if (!contextChanged && allowed.includes(current)) return current;
  return ['fp', 'f32', 'f16', 'bf16'].find(value => allowed.includes(value)) || '';
}

const vlmForm = document.querySelector('#vlmForm');
const vlmSubmit = document.querySelector('#vlmSubmit');
const vlmCheck = document.querySelector('#vlmPreflight');
const vlmError = document.querySelector('#vlmError');
const vlmResult = document.querySelector('#vlmPreflightResult');
const uploadError = document.querySelector('#uploadError');
const drop = document.querySelector('#modelDrop');
const submit = document.querySelector('#submitButton');
const profiles = new Map([...arch.options].map(option => [option.value, JSON.parse(option.dataset.vendorSupport || '{}')]));
let vlmCheckVersion = 0;
let vlmController = null;
let vlmCheckedFingerprint = null;
let vlmSubmitting = false;
let uploading = false;
let directoryMode = false;

function isDirectory(option) {
  return option.dataset.kind === 'hf_directory';
}

// Directory models are selectable for preflight only; they are never ordinary CV exports.
function canSelect(option, manufacturer) {
  const profile = profiles.get(option.value)?.[manufacturer];
  return !!profile && (profile.available || (isDirectory(option) && profile.input_kind === 'hf_directory'));
}

function setSourceMode(directory) {
  if (directory !== directoryMode) {
    invalidateVlmCheck();
    vlmResult.classList.add('hidden');
    vlmResult.textContent = '';
    directoryMode = directory;
  }
  for (const [id, show] of [['fileSource', !directory], ['cvOptions', !directory],
      ['directorySource', directory], ['vlmForm', directory]]) {
    const fieldset = document.getElementById(id);
    fieldset.disabled = !show;
    fieldset.classList.toggle('hidden', !show);
  }
  document.querySelector('#resetOptions').classList.toggle('hidden', directory);
  document.querySelector('#vlmLowMemoryPreset').classList.toggle('hidden', !directory);
  document.querySelector('#sourceType').textContent = directory ? '导入目录' : '上传权重';
}

function syncOptions() {
  const selectedVendor = vendor.value;
  const previousPlatform = platform.value;
  const notice = document.querySelector('#platformNotice');
  notice.textContent = '';
  errorBox.textContent = '';
  for (const item of arch.options) {
    item.hidden = !canSelect(item, selectedVendor);
    item.disabled = item.hidden;
  }
  for (const group of arch.querySelectorAll('optgroup')) {
    group.hidden = ![...group.children].some(item => !item.hidden);
  }
  if (!arch.selectedOptions[0] || arch.selectedOptions[0].hidden) {
    arch.value = [...arch.options].find(item => !item.disabled)?.value || '';
  }
  const option = arch.selectedOptions[0];
  submit.disabled = !option || uploading;
  if (!option) return;
  const support = profiles.get(option.value)[selectedVendor];
  const allowed = support.platforms;
  for (const item of platform.options) {
    item.disabled = item.hidden = !allowed.includes(item.value);
  }
  if (!allowed.includes(previousPlatform)) {
    platform.value = allowed[0];
    if (previousPlatform && inputSizeKey && inputSizeKey.startsWith(selectedVendor + ':')) {
      notice.textContent = `该架构不支持 ${previousPlatform.toUpperCase()}，目标芯片已切换为 ${platform.value.toUpperCase()}。`;
    }
  }
  setSourceMode(isDirectory(option));
  if (directoryMode) {
    inputSizeKey = '';
    precisionKey = '';
    return;
  }
  const size = support.input_size || JSON.parse(option.dataset.size || 'null');
  const canResize = Boolean(support.custom_input_size);
  const sizeKey = `${selectedVendor}:${option.value}`;
  const precisions = support.platform_precisions?.[platform.value] || support.precisions;
  const precisionContext = `${sizeKey}:${platform.value}`;
  for (const item of precision.options) {
    item.hidden = !precisions.includes(item.value);
    item.disabled = item.hidden;
  }
  precision.value = choosePrecision(precisions, precision.value, precisionContext !== precisionKey);
  precisionKey = precisionContext;
  modelFile.accept = support.weight_formats.join(',');
  document.querySelector('#outputFormat').textContent = support.format;
  inputSizeFields.classList.toggle('hidden', !canResize);
  for (const [index, input] of [inputWidth, inputHeight].entries()) {
    input.disabled = !canResize;
    if (sizeKey !== inputSizeKey) input.value = size?.[index] ?? '';
  }
  inputSizeKey = sizeKey;
  inputSizeHelp.textContent = canResize ? `宽高须为 ${inputWidth.step} 的倍数`
    : size?.length === 2 ? `固定尺寸 · ${size.join(' × ')} px` : '固定输入';
  if (canResize) previewInputShape();
  else showInputShape(size);
  showModelName();
}

[vendor, arch, platform].forEach(input => input.addEventListener('change', syncOptions));
inputWidth.addEventListener('input', previewInputShape);
inputHeight.addEventListener('input', previewInputShape);
document.querySelector('#resetOptions').addEventListener('click', () => {
  inputSizeKey = '';
  precisionKey = '';
  syncOptions();
});

function showModelName() {
  const file = modelFile.files[0];
  const formats = modelFile.accept.split(',');
  const typeError = file && !formats.some(ext => file.name.toLowerCase().endsWith(ext.toLowerCase()));
  const message = typeError ? `当前架构需要 ${formats.join(' / ')} 文件，请更换权重或模型架构。` : '';
  modelFile.setCustomValidity(message);
  uploadError.textContent = message;
  errorBox.textContent = '';
  drop.classList.toggle('invalid', !!message);
  drop.classList.toggle('selected', !!file);
  document.querySelector('#clearFile').hidden = !file;
  document.querySelector('#modelLabel').textContent = file ? file.name : '拖入模型权重，或';
  document.querySelector('#browseLabel').textContent = file ? '重新选择' : '点击选择文件';
  document.querySelector('#sourceHint').textContent = file
    ? `${(file.size / 1024 ** 2).toFixed(2)} MB · ${formats.join(' / ')}`
    : `支持 ${formats.join(' / ')} 格式，最大 4 GB`;
}
modelFile.addEventListener('change', showModelName);
modelFile.addEventListener('invalid', () => {
  if (!modelFile.files.length) uploadError.textContent = '请先选择要转换的模型权重。';
  drop.classList.add('invalid');
});
document.querySelector('#clearFile').addEventListener('click', () => {
  modelFile.value = '';
  showModelName();
  modelFile.focus();
});

['dragenter', 'dragover'].forEach(name => drop.addEventListener(name, event => {
  event.preventDefault();
  drop.classList.add('drag');
}));
['dragleave', 'dragend'].forEach(name => drop.addEventListener(name, () => drop.classList.remove('drag')));
drop.addEventListener('drop', event => {
  event.preventDefault();
  drop.classList.remove('drag');
  if (uploading || directoryMode) return;
  if (event.dataTransfer.files.length > 1) {
    uploadError.textContent = '一次只能上传一个权重文件。';
    return;
  }
  if (event.dataTransfer.files.length) {
    const transfer = new DataTransfer();
    transfer.items.add(event.dataTransfer.files[0]);
    modelFile.files = transfer.files;
    showModelName();
  }
});

async function readResponse(response) {
  let data;
  try { data = await response.json(); }
  catch (_) { throw new Error(`服务返回了非 JSON 响应（HTTP ${response.status}），请检查服务日志。`); }
  if (!response.ok) {
    const error = new Error(data.error || `请求失败（HTTP ${response.status}）`);
    error.details = data;
    throw error;
  }
  return data;
}

function setPickerBusy(busy) {
  for (const field of [vendor, arch, platform, modelFile, precision, document.querySelector('#clearFile'), document.querySelector('#resetOptions')]) {
    field.disabled = busy;
  }
  for (const field of [inputWidth, inputHeight]) field.readOnly = busy;
  document.querySelectorAll('#catalogList button').forEach(button => button.disabled = busy);
}

form.addEventListener('submit', async event => {
  event.preventDefault();
  if (vlmSubmitting || uploading) return;
  if (directoryMode) return submitDirectory();
  if (submit.disabled || !form.reportValidity()) return;
  errorBox.textContent = '';
  const body = new FormData(form);
  uploading = true;
  setPickerBusy(true);
  submit.disabled = true;
  submit.querySelector('span').textContent = '正在上传权重…';
  try {
    const data = await readResponse(await fetch('/api/tasks', {method: 'POST', body}));
    showSubmittedTask(data);
    // Retain the target chip and resolution for a second file, never a stale INT8 choice.
    modelFile.value = '';
    precisionKey = '';
    syncOptions();
  } catch (error) { errorBox.textContent = error.message; }
  finally {
    uploading = false;
    setPickerBusy(false);
    submit.disabled = !arch.value;
    submit.querySelector('span').textContent = '开始转换';
  }
});

function vlmParameters() {
  return {
    architecture: document.querySelector('#architecture').value,
    model_dir: document.querySelector('#vlmModelDir').value.trim(),
    platform: document.querySelector('#platform').value,
    precision: document.querySelector('#vlmPrecision').value,
    seq_length: Number(document.querySelector('#vlmSeqLength').value),
    max_pixels: Number(document.querySelector('#vlmMaxPixels').value),
    jobs: Number(document.querySelector('#vlmJobs').value),
  };
}
function vlmFingerprint() { return JSON.stringify(vlmParameters()); }
function updateVlmSubmit() {
  const checked = vlmCheckedFingerprint !== null && vlmCheckedFingerprint === vlmFingerprint();
  vlmSubmit.disabled = vlmSubmitting || !checked;
  document.querySelector('#vlmLowMemoryPreset').disabled = vlmSubmitting;
  vlmSubmit.querySelector('span').textContent = vlmSubmitting ? '正在创建任务…'
    : !checked ? '请先完成预检' : '开始转换';
}
function invalidateVlmCheck() {
  vlmCheckVersion += 1;
  vlmController?.abort();
  vlmController = null;
  vlmCheckedFingerprint = null;
  vlmCheck.disabled = false;
  vlmCheck.textContent = '检查目录与编译环境';
  if (!vlmResult.classList.contains('hidden')) {
    vlmResult.className = 'panel preflight-result';
    vlmResult.textContent = '配置已修改，请重新预检。';
  }
  vlmError.textContent = '';
  document.querySelector('#vlmPresetHint').textContent = '';
  const pixels = Number(document.querySelector('#vlmMaxPixels').value);
  document.querySelector('#vlmVisualTokens').value = Number.isFinite(pixels) && pixels > 0
    ? `${Math.floor(pixels / 1024)}（每图 / 每时序组）` : '请填写有效像素预算';
  updateVlmSubmit();
}
function applyVlmLowMemoryPreset() {
  if (vlmSubmitting) return;
  document.querySelector('#vlmPrecision').value = 'w4bf16';
  document.querySelector('#vlmSeqLength').value = '1024';
  document.querySelector('#vlmMaxPixels').value = '65536';
  document.querySelector('#vlmJobs').value = '1';
  invalidateVlmCheck();
  document.querySelector('#vlmPresetHint').textContent = '已应用低内存预设；旧预检已失效，请重新检查。';
}
document.querySelectorAll('#vlmForm input:not([readonly]), #vlmForm select, #vlmModelDir').forEach(input => {
  input.addEventListener('input', invalidateVlmCheck);
  input.addEventListener('change', invalidateVlmCheck);
});
document.querySelector('#vlmLowMemoryPreset').addEventListener('click', applyVlmLowMemoryPreset);

function escapeHtml(value) {
  const element = document.createElement('span');
  element.textContent = String(value ?? '');
  return element.innerHTML.replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}
function formatBytes(value, digits = 1) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return '未知';
  return `${(Number(value) / (1024 ** 3)).toFixed(digits)} GiB`;
}
function renderDeviceMemoryEstimate(estimate) {
  const heading = '<h4>板端内存估算</h4>';
  if (!estimate || typeof estimate !== 'object') {
    return `<section class="device-memory-note">${heading}<p>暂无估算数据。</p></section>`;
  }
  const scenarios = Array.isArray(estimate.scenarios) ? estimate.scenarios : [];
  const rows = scenarios.map(scenario => `<div><dt>${escapeHtml(scenario.label || scenario.id)} · 理论权重</dt><dd>${escapeHtml(formatBytes(scenario.weight_bytes, 2))}</dd></div>
    <div><dt>${escapeHtml(scenario.label || scenario.id)} · 预计内存</dt><dd>${escapeHtml(formatBytes(scenario.known_component_sum_bytes, 2))}</dd></div>`).join('');
  const measuredLabels = {
    kv_cache_bytes: 'KV 缓存计算量', explicit_device_buffers_bytes: '显式设备 buffer 计算量',
    peak_memory_bytes: '真实峰值内存', tpu_heap_available_bytes: 'TPU 可分配 heap',
    board_system_total_bytes: '板端 Linux 可见总内存', board_system_available_bytes: '板端 Linux MemAvailable',
  };
  const measuredRows = Object.entries(measuredLabels).map(([key, label]) => `<div><dt>${label}</dt><dd>${escapeHtml(formatBytes(estimate[key], 2))}</dd></div>`).join('');
  return `<section class="device-memory-note">${heading}
    <dl class="resource-summary">${rows}${measuredRows}</dl>
    </section>`;
}
function renderPreflight(data) {
  vlmResult.className = `panel preflight-result ${data.ready === true ? 'check-ready' : 'check-blocked'}`;
  const errors = Array.isArray(data.errors) ? data.errors : [];
  const resources = data.resources || {};
  const resourceLabels = {
    weight_bytes: '源权重大小', available_memory_bytes: '可用主机内存', minimum_memory_bytes: '最低预检内存阈值（非峰值）',
    disk_free_bytes: '可用工作磁盘', estimated_work_disk_bytes: '工作磁盘估算（启发式）',
  };
  const resourceRows = Object.entries(resourceLabels).filter(([key]) => key in resources)
    .map(([key, label]) => `<div><dt>${label}</dt><dd>${escapeHtml(formatBytes(resources[key]))}</dd></div>`).join('');
  const {warnings: _warnings, assumptions: _assumptions, ...memoryDetails} = data.device_memory_estimate || {};
  const metadata = {model: data.model || {}, parameters: data.parameters || {}, toolchain: data.toolchain || {}, device_memory_estimate: memoryDetails};
  vlmResult.innerHTML = `<h3>${data.ready === true ? '预检通过' : '请先处理以下问题'}</h3>
    ${errors.length ? `<ul class="check-errors">${errors.map(error => `<li>${escapeHtml(error)}</li>`).join('')}</ul>` : ''}
    ${resourceRows ? `<h4 class="resource-section-title">转换电脑资源</h4><dl class="resource-summary">${resourceRows}</dl>` : ''}
    ${renderDeviceMemoryEstimate(data.device_memory_estimate)}
    <details class="check-metadata"><summary>模型、参数与工具链检测详情</summary><pre>${escapeHtml(JSON.stringify(metadata, null, 2))}</pre></details>`;
}
async function requestVlm(url, parameters, signal) {
  return readResponse(await fetch(url, {
    method: 'POST',
    headers: {'Content-Type': 'application/json', 'X-EdgeForge-Local-Import': '1'},
    body: JSON.stringify({...parameters, acknowledge_experimental: true}),
    signal,
  }));
}
vlmCheck.addEventListener('click', async () => {
  if (!directoryMode || vlmSubmitting || vlmCheck.disabled || !form.reportValidity()) return;
  vlmError.textContent = '';
  vlmCheckedFingerprint = null;
  updateVlmSubmit();
  const parameters = vlmParameters();
  const fingerprint = JSON.stringify(parameters);
  const version = ++vlmCheckVersion;
  vlmController?.abort();
  vlmController = new AbortController();
  vlmCheck.disabled = true;
  vlmCheck.textContent = '正在检查…';
  try {
    const data = await requestVlm('/api/vlm/preflight', parameters, vlmController.signal);
    if (version !== vlmCheckVersion || fingerprint !== vlmFingerprint()) return;
    renderPreflight(data);
    if (data.ready === true) vlmCheckedFingerprint = fingerprint;
  } catch (error) {
    if (version !== vlmCheckVersion || error.name === 'AbortError') return;
    vlmError.textContent = error.message;
    vlmResult.className = 'panel preflight-result check-blocked';
    vlmResult.textContent = '预检未完成。请确认本机访问、模型根目录配置与服务状态后重试。';
  } finally {
    if (version === vlmCheckVersion) {
      vlmController = null;
      vlmCheck.disabled = false;
      vlmCheck.textContent = '重新检查目录与编译环境';
      updateVlmSubmit();
    }
  }
});
async function submitDirectory() {
  if (vlmSubmit.disabled || !form.reportValidity()) return;
  const parameters = vlmParameters();
  if (JSON.stringify(parameters) !== vlmCheckedFingerprint) return;
  vlmSubmitting = true;
  setPickerBusy(true);
  vlmForm.disabled = true;
  document.querySelector('#directorySource').disabled = true;
  vlmError.textContent = '';
  updateVlmSubmit();
  try {
    const task = await requestVlm('/api/vlm/tasks', parameters);
    showSubmittedTask(task);
    vlmCheckedFingerprint = null;
    vlmResult.className = 'panel preflight-result';
    vlmResult.textContent = '任务已创建。再次提交前请重新预检；请在下方查看进度、日志与产物。';
  } catch (error) {
    vlmError.textContent = error.message;
    if (Array.isArray(error.details?.errors)) renderPreflight(error.details);
    vlmCheckedFingerprint = null;
  } finally {
    vlmSubmitting = false;
    setPickerBusy(false);
    vlmForm.disabled = false;
    document.querySelector('#directorySource').disabled = false;
    updateVlmSubmit();
  }
}

const statusLabels = {queued: '排队中', running: '转换中', canceling: '正在停止', canceled: '已取消', completed: '已完成', failed: '失败'};
function formatTime(value) {
  if (!value) return '-';
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString('zh-CN', {hour12: false});
}
function isVlmTask(task) { return task.input_kind === 'hf_directory' || task.architecture === 'cosmos_reason2_2b'; }

const jobList = document.querySelector('#jobList');
const taskSearch = document.querySelector('#taskSearch');
const taskStatus = document.querySelector('#taskStatus');
const pageSize = 10;
let pageNumber = 1;
let view = 'converter';
let tasksLoaded = false;

function updateTaskView() {
  const history = view === 'jobs';
  const rows = [...jobList.children];
  const active = rows.filter(row => !terminalStatuses.includes(row.dataset.status));
  const counter = document.querySelector('#runningCount');
  counter.hidden = !active.length;
  counter.textContent = String(active.length);
  let matching;
  if (history) {
    const term = taskSearch.value.trim().toLowerCase();
    const filter = taskStatus.value;
    matching = rows.filter(row => row.dataset.search.includes(term) && (filter === 'all'
      || (filter === 'active' ? !terminalStatuses.includes(row.dataset.status) : row.dataset.status === filter)));
  } else {
    matching = [...active, ...rows.filter(row => terminalStatuses.includes(row.dataset.status))];
  }
  const totalPages = Math.max(1, Math.ceil(matching.length / pageSize));
  pageNumber = Math.max(1, Math.min(pageNumber, totalPages));
  const start = history ? (pageNumber - 1) * pageSize : 0;
  const visible = new Set(matching.slice(start, start + (history ? pageSize : 5)));
  for (const row of rows) {
    row.hidden = !visible.has(row);
    row.style.order = !history && !terminalStatuses.includes(row.dataset.status) ? '-1' : '';
  }
  document.querySelector('#pagination').hidden = !history || totalPages < 2;
  document.querySelector('#pageInfo').textContent = `${pageNumber} / ${totalPages}`;
  document.querySelector('#previousPage').disabled = pageNumber <= 1;
  document.querySelector('#nextPage').disabled = pageNumber >= totalPages;
  document.querySelector('#taskCount').textContent = history ? `共 ${matching.length} 个` : (active.length ? `${active.length} 个进行中` : '');
  const empty = document.querySelector('#empty');
  empty.hidden = matching.length > 0;
  empty.querySelector('span').textContent = !tasksLoaded ? '正在读取任务…'
    : rows.length ? '没有符合筛选条件的任务' : '暂无任务，提交转换后可在这里查看进度和下载产物。';
}

function applyTaskFilters() {
  pageNumber = 1;
  updateTaskView();
}
taskSearch.addEventListener('input', applyTaskFilters);
taskStatus.addEventListener('change', applyTaskFilters);
for (const [id, offset] of [['previousPage', -1], ['nextPage', 1]]) {
  document.getElementById(id).addEventListener('click', () => {
    pageNumber += offset;
    updateTaskView();
    window.scrollTo(0, 0);
  });
}

function showSubmittedTask(task) {
  tasksLoaded = true;
  document.querySelector('#tasksError').classList.add('hidden');
  renderTask(task, true);
  updateTaskView();
  if (!terminalStatuses.includes(task.status)) watch(task.id);
  if (view === 'converter') document.querySelector('#jobs').scrollIntoView({block: 'start'});
  if (view === 'jobs') {
    taskSearch.value = '';
    taskStatus.value = 'all';
    applyTaskFilters();
  }
}

function prettyPrecision(value) {
  return ({i8: 'INT8', fp: '浮点', f16: 'FP16', f32: 'FP32'})[value] || String(value || '').toUpperCase();
}

function svgIcon(name) {
  return `<svg class="icon" aria-hidden="true"><use href="#i-${name}"/></svg>`;
}

function renderTask(task, prepend = false) {
  let row = taskRows.get(task.id);
  if (!row) {
    row = document.createElement('article');
    row.className = 'job';
    row.dataset.job = task.id;
    taskRows.set(task.id, row);
    prepend ? document.querySelector('#jobList').prepend(row) : document.querySelector('#jobList').append(row);
  }
  const expanded = row.querySelector('details')?.open;
  const done = task.status === 'completed';
  const vlm = isVlmTask(task);
  const active = !terminalStatuses.includes(task.status);
  const progress = Math.max(0, Math.min(100, Number(task.progress) || 0));
  const url = `/api/tasks/${encodeURIComponent(task.id)}`;
  const status = Object.hasOwn(statusLabels, task.status) ? task.status : 'unknown';
  const log = typeof task.log_tail === 'string' ? task.log_tail : '';
  const message = vlm && done ? 'BModel 与 SDK 已生成' : task.message || '';
  const resolution = Array.isArray(task.input_size) && task.input_size.length === 2 ? ` · ${escapeHtml(task.input_size.join(' × '))}` : '';
  const architecture = vlm ? 'Cosmos Reason 2 2B' : String(task.architecture || '').replaceAll('_', ' ').toUpperCase().replace('YOLOV', 'YOLOv');
  row.dataset.status = status;
  row.dataset.search = [task.id, task.architecture, architecture, task.original_filename, task.vendor, task.platform, prettyPrecision(task.precision)].join(' ').toLowerCase();
  row.innerHTML = `
    <div class="job-model">
      <span class="file-icon ${vlm ? 'vlm' : ''}">${svgIcon(vlm ? 'image' : 'cube')}</span>
      <div>
        <h3 title="${escapeHtml(task.original_filename)}">${escapeHtml(task.original_filename || task.architecture)}</h3>
        <small>${escapeHtml(architecture)}${resolution}</small>
      </div>
    </div>
    <div class="job-platform">${escapeHtml(String(task.platform || '').toUpperCase())}<small>${task.vendor === 'sophon' ? 'BModel' : 'RKNN'} · ${escapeHtml(prettyPrecision(task.precision))}</small></div>
    <div class="job-state">
      <div class="state-line"><span class="status ${status}">${escapeHtml(statusLabels[status] || '未知')}</span>${active ? `<span class="percent">${progress}%</span>` : ''}</div>
      <div class="progress-track" ${active ? '' : 'hidden'}><div class="progress-bar" style="width:${progress}%"></div></div>
      ${active ? `<div class="job-message" title="${escapeHtml(message)}">${escapeHtml(message)}</div>` : ''}
    </div>
    <div class="job-time"><time>${escapeHtml(formatTime(task.created_at))}</time><small title="${escapeHtml(task.id)}">#${escapeHtml(String(task.id).slice(0, 8).toUpperCase())}</small></div>
    <div class="downloads">${done ? `<a href="${url}/download/model">${svgIcon('download')}模型</a><a class="sdk" href="${url}/download/package">${svgIcon('download')}SDK 包</a>` : ''}${vlm && active ? `<button type="button" class="cancel-task" data-cancel="${escapeHtml(task.id)}" ${task.status === 'canceling' || cancelRequests.has(task.id) ? 'disabled' : ''}>${task.status === 'canceling' ? '正在停止' : '取消'}</button>` : ''}</div>
    ${vlm || status === 'failed' ? `<details class="task-details ${!vlm ? 'failure' : ''}" ${expanded ? 'open' : ''}>
      <summary>${status === 'failed' ? '查看失败原因' : '任务参数与日志'}</summary>
      <p class="task-message">${escapeHtml(message)}</p>
      ${vlm ? `<p class="task-budget">${escapeHtml(JSON.stringify(task.parameters || {}, null, 2))}</p>${log ? `<a class="log-download" href="${url}/download/log">下载完整转换日志</a>` : '<span class="log-pending">日志尚未生成</span>'}<pre class="task-log">${escapeHtml(log || '暂未产生日志；任务运行后会实时更新。')}</pre>` : ''}
    </details>` : ''}`;
}

function watch(id) {
  if (watchers.has(id)) return;
  const stream = new EventSource(`/api/tasks/${encodeURIComponent(id)}/events`);
  watchers.set(id, stream);
  stream.onmessage = event => {
    try {
      const task = JSON.parse(event.data);
      renderTask(task);
      updateTaskView();
      if (terminalStatuses.includes(task.status)) {
        stream.close();
        watchers.delete(id);
      }
    } catch (_) { /* Keep the last valid task; a later event or refresh can recover. */ }
  };
  // EventSource reconnects automatically after a temporary disconnect.
  stream.onerror = () => {
    const notice = document.querySelector('#tasksError');
    notice.classList.remove('hidden');
    notice.textContent = '实时连接暂时中断，正在自动重连；也可刷新任务状态。';
  };
  stream.onopen = () => document.querySelector('#tasksError').classList.add('hidden');
}
let tasksLoadVersion = 0;
async function loadTasks() {
  const version = ++tasksLoadVersion;
  const button = document.querySelector('#refresh');
  button.disabled = true;
  // A submission can finish while this list request is in flight.
  const beforeRefresh = new Set(taskRows.keys());
  try {
    const tasks = await readResponse(await fetch('/api/tasks'));
    if (version !== tasksLoadVersion) return;
    if (!Array.isArray(tasks)) throw new Error('任务列表响应格式错误');
    document.querySelector('#tasksError').classList.add('hidden');
    tasksLoaded = true;
    const present = new Set(tasks.map(task => task.id));
    for (const [id, row] of taskRows) {
      if (present.has(id) || !beforeRefresh.has(id)) continue;
      watchers.get(id)?.close();
      watchers.delete(id);
      row.remove();
      taskRows.delete(id);
    }
    tasks.forEach(task => {
      renderTask(task);
      jobList.append(taskRows.get(task.id));
      if (!terminalStatuses.includes(task.status)) watch(task.id);
      else if (watchers.has(task.id)) {
        watchers.get(task.id).close();
        watchers.delete(task.id);
      }
    });
    updateTaskView();
  } catch (error) {
    if (version !== tasksLoadVersion) return;
    document.querySelector('#empty').hidden = true;
    const notice = document.querySelector('#tasksError');
    notice.classList.remove('hidden');
    notice.textContent = `读取任务失败：${error.message}`;
  } finally { if (version === tasksLoadVersion) button.disabled = false; }
}
document.querySelector('#jobList').addEventListener('click', async event => {
  const button = event.target.closest('[data-cancel]');
  if (!button || button.disabled) return;
  const id = button.dataset.cancel;
  if (!window.confirm('取消这个转换任务？已产生的日志会保留。')) return;
  cancelRequests.add(id);
  button.disabled = true;
  try {
    const task = await readResponse(await fetch(`/api/tasks/${encodeURIComponent(id)}/cancel`, {method: 'POST', headers: {'X-EdgeForge-Local-Import': '1'}}));
    renderTask(task);
    updateTaskView();
    if (!terminalStatuses.includes(task.status)) watch(task.id);
    else if (watchers.has(task.id)) {
      watchers.get(task.id).close();
      watchers.delete(task.id);
    }
  } catch (error) {
    const notice = document.querySelector('#tasksError');
    notice.classList.remove('hidden');
    notice.textContent = `取消失败：${error.message}`;
    button.disabled = false;
  } finally { cancelRequests.delete(id); }
});
document.querySelector('#refresh').addEventListener('click', loadTasks);
for (const link of document.querySelectorAll('#allTasks, #delivery a[href="#jobs"]')) {
  link.addEventListener('click', () => {
    taskSearch.value = '';
    taskStatus.value = link.id === 'allTasks' ? 'all' : 'completed';
    pageNumber = 1;
  });
}

const catalogVendor = document.querySelector('#catalogVendor');
const catalogChip = document.querySelector('#catalogChip');
const catalogSearch = document.querySelector('#catalogSearch');
function renderCatalog() {
  const manufacturer = catalogVendor.value;
  for (const option of catalogChip.options) {
    option.disabled = option.hidden = !!option.value && option.dataset.vendor !== manufacturer;
  }
  if (catalogChip.selectedOptions[0]?.disabled) catalogChip.value = '';
  const chip = catalogChip.value;
  const term = catalogSearch.value.trim().toLowerCase();
  const rows = [];
  for (const item of arch.options) {
    if (!canSelect(item, manufacturer)) continue;
    const support = profiles.get(item.value)[manufacturer];
    if (chip && !support.platforms.includes(chip)) continue;
    const source = isDirectory(item) ? 'HF 模型目录' : support.weight_formats.join(' / ');
    if (![item.dataset.label, item.value, source].join(' ').toLowerCase().includes(term)) continue;
    const chips = chip ? [chip] : support.platforms;
    const [name, category] = item.dataset.label.split(' · ');
    // Group by actual chip precision support instead of presenting a union as a guarantee.
    const groups = new Map();
    for (const platformId of chips) {
      const choices = support.platform_precisions?.[platformId] || support.precisions;
      const label = choices.map(prettyPrecision).join(' / ');
      if (!groups.has(label)) groups.set(label, []);
      groups.get(label).push(platformId.toUpperCase());
    }
    const targets = [...groups].map(([label, platforms]) =>
      `<div class="target-pair"><span>${escapeHtml(platforms.join('、'))}</span><span>${escapeHtml(label)}</span></div>`).join('');
    rows.push(`<article class="catalog-row">
      <div><h3>${escapeHtml(name)}</h3><small>${escapeHtml(category)}</small></div>
      <span class="catalog-source">${escapeHtml(source)}</span>
      <div class="target-groups">${targets}</div>
      <button type="button" class="secondary" data-model="${escapeHtml(item.value)}" ${uploading || vlmSubmitting ? 'disabled' : ''}>去配置${svgIcon('arrow')}</button>
    </article>`);
  }
  document.querySelector('#catalogCount').textContent = `${rows.length} 个模型架构`;
  document.querySelector('#catalogList').innerHTML = rows.join('') || '<p class="empty">没有匹配的模型，请更换筛选条件。</p>';
}
catalogVendor.addEventListener('change', renderCatalog);
catalogChip.addEventListener('change', renderCatalog);
catalogSearch.addEventListener('input', renderCatalog);
document.querySelector('#converter a[href="#catalog"]').addEventListener('click', () => {
  catalogVendor.value = vendor.value;
  catalogChip.value = '';
  catalogSearch.value = '';
});
document.querySelector('#catalogList').addEventListener('click', event => {
  const option = event.target.closest('[data-model]');
  if (!option || uploading || vlmSubmitting) return;
  vendor.value = catalogVendor.value;
  arch.value = option.dataset.model;
  if (catalogChip.value) platform.value = catalogChip.value;
  syncOptions();
  location.hash = 'converter';
});

const pageTitles = {converter: '模型转换', jobs: '任务中心', catalog: '模型目录', delivery: 'SDK 指南'};
function showView() {
  const target = location.hash.slice(1);
  view = Object.hasOwn(pageTitles, target) ? target : 'converter';
  document.title = `${pageTitles[view]} · EdgeForge`;
  for (const id of Object.keys(pageTitles)) {
    document.getElementById(id).hidden = id !== view && !(id === 'jobs' && view === 'converter');
  }
  for (const link of document.querySelectorAll('nav a')) {
    if (link.hash === '#' + view) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  const history = view === 'jobs';
  document.querySelectorAll('.history-only').forEach(element => element.hidden = !history);
  document.querySelector('#allTasks').hidden = history;
  document.querySelector('#jobsTitle span').textContent = history ? '全部任务' : '最近任务';
  if (view === 'catalog') renderCatalog();
  updateTaskView();
  if (narrowScreen.matches) environment.open = false;
  window.scrollTo(0, 0);
}
const environment = document.querySelector('#environment');
const narrowScreen = window.matchMedia('(max-width: 1000px)');
environment.open = !narrowScreen.matches;
narrowScreen.addEventListener('change', () => { environment.open = !narrowScreen.matches; });
document.addEventListener('click', event => {
  if (narrowScreen.matches && !environment.contains(event.target)) environment.open = false;
});
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && narrowScreen.matches && environment.open) {
    environment.open = false;
    document.querySelector('#health').focus();
  }
});
window.addEventListener('hashchange', showView);
window.addEventListener('pageshow', showView);
// A second click on the current view should return to its top, not jump to the recent list.
document.querySelectorAll('nav a, .brand').forEach(link => link.addEventListener('click', event => {
  if (link.hash === location.hash) {
    event.preventDefault();
    showView();
  }
}));

async function refreshHealth() {
  const element = document.querySelector('#health');
  const button = document.querySelector('#refreshHealth');
  const list = document.querySelector('#environmentList');
  const readiness = document.querySelector('#vlmReadiness');
  button.disabled = true;
  element.className = '';
  element.querySelector('span').textContent = '环境检查中';
  try {
    const health = await readResponse(await fetch('/health'));
    const rockchipReady = Boolean(health.rockchip?.ready ?? (health.rknn_toolkit2 && health.model_zoo));
    const sophonReady = Boolean(health.sophon?.ready);
    const vlm = health.sophon?.vlm;
    const vlmReady = Boolean(vlm?.ready && vlm.enabled && vlm.local_import?.enabled !== false);
    const components = [
      ['Rockchip · RKNN', rockchipReady, 'Rockchip 环境就绪'],
      ['Sophon · BModel', sophonReady, 'SOPHGO 环境就绪'],
      ['多模态编译', vlmReady, 'HF VLM 工具链就绪'],
    ];
    element.className = rockchipReady && sophonReady && vlmReady ? 'ready' : 'warn';
    element.querySelector('span').textContent = element.className === 'ready' ? '环境就绪'
      : rockchipReady || sophonReady || vlmReady ? '部分环境未就绪' : '转换环境组件待安装';
    list.innerHTML = components.map(([name, ready, hint]) =>
      `<div><dt>${name}</dt><dd class="${ready ? 'ready' : 'warn'}" title="${ready ? hint : '未就绪'}">${ready ? '就绪' : '未就绪'}</dd></div>`).join('');
    readiness.className = vlmReady ? 'ready' : 'warn';
    readiness.textContent = !vlm ? 'HF VLM 接口不可用，请检查服务版本。'
      : !vlm.enabled || vlm.local_import?.enabled === false ? '本机目录导入未启用，请配置 EDGEFORGE_MODEL_ROOTS。'
      : vlmReady ? 'HF VLM 工具链就绪' : '请在服务本机预检，确认编译环境。';
  } catch (error) {
    element.className = 'warn';
    element.querySelector('span').textContent = '环境状态暂不可用';
    list.textContent = '检查失败，请重试。';
    readiness.className = 'warn';
    readiness.textContent = `无法检查 VLM 环境：${error.message}`;
  } finally { button.disabled = false; }
}
document.querySelector('#refreshHealth').addEventListener('click', refreshHealth);
syncOptions();
showView();
refreshHealth();
loadTasks();
