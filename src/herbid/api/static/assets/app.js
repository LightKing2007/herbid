/* =========================================================================
   本草验真 · HerbID — 前端应用
   无框架、无依赖；对接 /v1/health · /v1/identify(_stream) · /v1/kb/search · /v1/feedback
   ========================================================================= */
'use strict';

/* ------------------------------------------------------------ utilities */
const $  = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
const esc = (v) => String(v ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const pct = (v, d = 1) => (Number(v || 0) * 100).toFixed(d);
const clamp01 = (v) => Math.max(0, Math.min(1, Number(v) || 0));
const icon = (id, cls = '') => `<svg class="${cls}" aria-hidden="true"><use href="#i-${id}"/></svg>`;
const fmtMs = (ms) => {
  const n = Number(ms);
  if (!isFinite(n)) return '';
  return n >= 1000 ? `${(n / 1000).toFixed(2)} s` : `${Math.round(n)} ms`;
};
const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
const isTyping = (el) => el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT' || el.isContentEditable);
const IS_MAC = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);

/* ------------------------------------------------------------ constants */
const TRAIT_LABELS = {
  part_category: '药用部位',
  shape: '外观形态',
  cut_type: '切制类型',
  surface_color: '表面色泽',
  surface_texture: '表面纹理',
  special_structures: '特殊标志',
  rhizome_structure: '根茎形态',
  cross_section_color: '断面色泽',
  cross_section_pattern: '断面特征',
  cross_section_visible: '断面可见',
  scale_calibrated: '比例标定',
  diameter_mm: '直径 mm',
  length_mm: '长度 mm',
};
const TRAIT_ORDER = Object.keys(TRAIT_LABELS);
const PREVIEW_TRAITS = ['shape', 'surface_color', 'cross_section_pattern', 'special_structures', 'surface_texture', 'cross_section_color', 'cut_type'];

const RISK = {
  TOXIC:  { label: '法定毒性', cls: 'toxic' },
  HIGH:   { label: '高风险',   cls: 'high' },
  NORMAL: { label: '常规',     cls: 'normal' },
};
const FORM_META = {
  HERB:      { label: '中药材', cls: 'crude', desc: '未经切制与炮制的原生动植物或矿物药材' },
  DECOCTION: { label: '饮片',   cls: 'cut',   desc: '经净选、切制或炮制加工后的中药饮片' },
};
const DECISION = {
  AUTO_SUGGEST:         { stamp: '建议放行',     text: '建议放行',     cls: 'ok' },
  REJECT_TO_PHARMACIST: { stamp: '转药师复核',   text: '转药师复核',   cls: 'stop' },
  RETAKE_IMAGE:         { stamp: '建议重拍',     text: '建议重拍',     cls: 'warn' },
  NEED_SUPPLEMENT:      { stamp: '需补充信息',   text: '需补充信息',   cls: 'warn' },
  HIERARCHICAL_DEGRADE: { stamp: '降级至部位类', text: '降级至部位类', cls: 'info' },
};
const ROUTE = {
  FAST_PATH_VISION:       '快通道 · 视觉直出',
  SLOW_PATH_VLM_DECISION: '慢通道 · 性状融合',
  OOD_REJECT:             '超出识别范围 · 拒识',
  L0_QC_REJECT:           '图像质控拦截',
};
// 六大简洁分类（合并原十部，直观易查）
const GROUPS = [
  ['roots',   '根茎类',   ['01']],
  ['fruits',  '果实种子', ['02']],
  ['herbs',   '全草花叶', ['03', '04', '05']],
  ['stems',   '茎木皮类', ['06', '07']],
  ['animals', '动物类',   ['09']],
  ['others',  '菌藻矿物', ['08', '10']],
];
const PART_TO_GROUP = Object.fromEntries(GROUPS.flatMap(([gid, , codes]) => codes.map((c) => [c, gid])));
const MODEL_NAMES = {
  v5_1_dinov3_320_r16_lora_wise70: 'V5.1 · DINOv3-320 LoRA · 423 类（推荐）',
  v5_dinov3_base_lora_wise100:     'V5 · DINOv3-Base LoRA',
  unified_all_base_lora:           'V4 · DINOv2-Base LoRA · 379 类',
  unified_all_base:                'V4 · DINOv2-Base',
  unified_all:                     'V3 · 全量融合模型',
};
const RING_C = 2 * Math.PI * 52;

/* ---------------------------------------------------------------- state */
const S = {
  route: 'identify',
  health: null,
  vlmEnabled: false,
  image: null,
  filename: 'upload.jpg',
  loupe: true,
  running: false,
  mode: 'vision',
  vlmCalled: false,
  cands: [],
  sel: 0,
  visionRank: {},
  barWidths: new Map(),
  evKey: null,
  verdictName: null,
  refs: [],
  last: null,
  vlmTimer: null,
  cmpIdx: 0,
  cam: {
    stream: null, active: false, live: false, inflight: false, timer: null,
    facing: 'environment', devices: [], idx: 0, lastId: null, stable: 0, refsId: null,
  },
  atlas: {
    loaded: false, loading: null, items: [], rawTotal: 0, byId: new Map(), byName: new Map(),
    q: '', risk: '', part: '', view: 'grid',
  },
};

/* ================================================================ toast */
function toast(msg, type = 'info', ms = 3200) {
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  el.innerHTML = `${icon(type === 'err' ? 'alert' : type === 'ok' ? 'check' : 'info')}<span>${esc(msg)}</span>`;
  $('#toasts').appendChild(el);
  setTimeout(() => { el.classList.add('out'); setTimeout(() => el.remove(), 320); }, ms);
}

/* ================================================================ theme */
function applyThemeIcon() {
  const dark = document.documentElement.getAttribute('data-theme') === 'dark';
  $('#theme-btn use').setAttribute('href', dark ? '#i-sun' : '#i-moon');
}
$('#theme-btn').addEventListener('click', () => {
  const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
  document.documentElement.setAttribute('data-theme', next);
  try { localStorage.setItem('herbid.theme', next); } catch (e) {}
  applyThemeIcon();
});
applyThemeIcon();

/* =============================================================== router */
function placeNavPill() {
  const btn = $(`.nav-seg button[data-route="${S.route}"]`);
  const pill = $('.nav-seg .nav-pill');
  if (!btn || !pill) return;
  pill.style.width = btn.offsetWidth + 'px';
  pill.style.transform = `translateX(${btn.offsetLeft}px)`;
}
function setRoute(route) {
  if (!['identify', 'atlas'].includes(route)) route = 'identify';
  S.route = route;
  $$('.nav-seg button').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.route === route)));
  $('#view-identify').classList.toggle('hidden', route !== 'identify');
  $('#view-atlas').classList.toggle('hidden', route !== 'atlas');
  placeNavPill();
  if (route !== 'identify' && S.cam.live) pauseLive();
  if (route === 'atlas') ensureAtlas().then(renderAtlas).catch(() => {});
  window.scrollTo(0, 0);
}
function routeFromHash() { return (location.hash.match(/^#\/(\w+)/) || [])[1] || 'identify'; }
$$('.nav-seg button').forEach((b) => b.addEventListener('click', () => { location.hash = `#/${b.dataset.route}`; }));
window.addEventListener('hashchange', () => setRoute(routeFromHash()));
window.addEventListener('resize', debounce(placeNavPill, 80));
if (window.ResizeObserver) new ResizeObserver(placeNavPill).observe($('.nav-seg'));

/* =============================================================== health */
async function loadHealth() {
  try {
    const res = await fetch('/v1/health');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    S.health = data;
    S.vlmEnabled = data.vlm_enabled === true;

    const s = data.kb_stats || {};
    $('#dot-kb').className = 'dot on';
    $('#chip-kb-text').textContent = `药典 ${s.total_herbs ?? '—'} 味`;
    $('#chip-kb').title = `视觉性状 ${s.total_traits} 条 · 易混对照 ${s.total_confusable_pairs} 组 · 法定毒性 ${s.toxic_herbs} 味`;
    $('#dot-vlm').className = 'dot ' + (S.vlmEnabled ? 'on' : 'off');
    $('#chip-vlm-text').textContent = S.vlmEnabled ? `VLM · ${data.vlm_model || '已就绪'}` : 'VLM 未启用';
    $('#foot-std').textContent = `规范 ${data.schema_standard || 'HerbID-STD-00'} · 科研与教学演示原型 · 本地离线运行`;

    const useVlm = $('#use-vlm'), forceVlm = $('#force-vlm');
    useVlm.checked = S.vlmEnabled; useVlm.disabled = !S.vlmEnabled;
    forceVlm.checked = false; forceVlm.disabled = !S.vlmEnabled;
    if (!S.vlmEnabled) $('#vlm-desc').textContent = '当前入口未启用 VLM 服务';

    const sel = $('#dataset');
    const list = data.available_datasets || [];
    sel.innerHTML = list.length
      ? list.map((d) => `<option value="${esc(d.dataset)}">${esc(MODEL_NAMES[d.dataset] || d.dataset)}</option>`).join('')
      : '<option value="">未找到模型包</option>';
    try {
      const saved = localStorage.getItem('herbid.model');
      if (saved && list.some((d) => d.dataset === saved)) sel.value = saved;
    } catch (e) {}
  } catch (err) {
    $('#dot-kb').className = 'dot err';
    $('#chip-kb-text').textContent = '服务未连接';
    toast('无法连接 HerbID 服务，请确认后端已启动', 'err', 5000);
  }
}
$('#dataset').addEventListener('change', (e) => { try { localStorage.setItem('herbid.model', e.target.value); } catch (_) {} });
$('#use-vlm').addEventListener('change', (e) => {
  if (!e.target.checked) $('#force-vlm').checked = false;
});
$('#force-vlm').addEventListener('change', (e) => {
  if (e.target.checked) $('#use-vlm').checked = true;
});

/* ================================================================ stage */
const stage = $('#stage');
const preview = $('#preview');
const loupe = $('#loupe');
const LOUPE_R = 64, ZOOM = 2.4;

function setImage(dataUrl, name) {
  S.image = dataUrl;
  S.filename = name || 'upload.jpg';
  preview.src = dataUrl;
  preview.style.animation = 'none'; void preview.offsetWidth; preview.style.animation = '';
  loupe.style.backgroundImage = `url("${dataUrl}")`;
  $('#stage-empty').classList.add('hidden');
  $('#photo').classList.remove('hidden');
  $('#file-name').textContent = S.filename;
  $('#file-name').title = S.filename;
  $('#run-btn').disabled = false;
  $('#btn-rotate').disabled = false;
  $('#btn-clear').disabled = false;
}
function clearImage() {
  S.image = null;
  preview.removeAttribute('src');
  loupe.style.display = 'none';
  $('#photo').classList.add('hidden');
  $('#stage-empty').classList.remove('hidden');
  $('#file-name').textContent = '未载入图像';
  $('#run-btn').disabled = true;
  $('#btn-rotate').disabled = true;
  $('#btn-clear').disabled = true;
  showEmptyResult();
}
function loadFile(file) {
  if (!file) return;
  if (!/^image\//.test(file.type)) { toast('请选择图片文件（JPG / PNG / WebP / BMP）', 'err'); return; }
  if (S.cam.active) stopCamera();
  const reader = new FileReader();
  reader.onload = () => setImage(reader.result, file.name || 'pasted.png');
  reader.onerror = () => toast('读取图片失败', 'err');
  reader.readAsDataURL(file);
}

$('#file-input').addEventListener('change', (e) => { loadFile(e.target.files[0]); e.target.value = ''; });
$('#btn-pick').addEventListener('click', () => $('#file-input').click());
stage.addEventListener('click', () => { if (!S.cam.active && !S.image) $('#file-input').click(); });
stage.addEventListener('keydown', (e) => {
  if ((e.key === 'Enter' || e.key === ' ') && !S.cam.active) { e.preventDefault(); $('#file-input').click(); }
});
stage.addEventListener('dblclick', () => { if (!S.cam.active && S.image) $('#file-input').click(); });

// drag & drop — 整个鉴别页均可接收
let dragDepth = 0;
document.addEventListener('dragenter', (e) => {
  if (S.route !== 'identify' || !e.dataTransfer?.types?.includes('Files')) return;
  dragDepth++; stage.classList.add('dragover');
});
document.addEventListener('dragleave', () => { if (--dragDepth <= 0) { dragDepth = 0; stage.classList.remove('dragover'); } });
document.addEventListener('dragover', (e) => { if (S.route === 'identify') e.preventDefault(); });
document.addEventListener('drop', (e) => {
  if (S.route !== 'identify') return;
  e.preventDefault(); dragDepth = 0; stage.classList.remove('dragover');
  const f = e.dataTransfer?.files?.[0];
  if (f) loadFile(f);
});
// paste
document.addEventListener('paste', (e) => {
  if (S.route !== 'identify' || isTyping(document.activeElement)) return;
  const item = Array.from(e.clipboardData?.items || []).find((it) => it.type.startsWith('image/'));
  if (item) { e.preventDefault(); loadFile(item.getAsFile()); toast('已从剪贴板置入图片', 'ok', 1800); }
});

// loupe
$('#btn-loupe').addEventListener('click', (e) => {
  S.loupe = !S.loupe;
  e.currentTarget.classList.toggle('is-on', S.loupe);
  e.currentTarget.setAttribute('aria-pressed', String(S.loupe));
  if (!S.loupe) loupe.style.display = 'none';
});
stage.addEventListener('mousemove', (e) => {
  if (!S.loupe || !S.image || S.cam.active) { loupe.style.display = 'none'; return; }
  const r = preview.getBoundingClientRect();
  const x = e.clientX - r.left, y = e.clientY - r.top;
  if (x < 0 || y < 0 || x > r.width || y > r.height) { loupe.style.display = 'none'; return; }
  const sr = stage.getBoundingClientRect();
  loupe.style.display = 'block';
  loupe.style.left = `${e.clientX - sr.left - LOUPE_R}px`;
  loupe.style.top = `${e.clientY - sr.top - LOUPE_R}px`;
  loupe.style.backgroundSize = `${r.width * ZOOM}px ${r.height * ZOOM}px`;
  loupe.style.backgroundPosition = `${-(x * ZOOM - LOUPE_R)}px ${-(y * ZOOM - LOUPE_R)}px`;
});
stage.addEventListener('mouseleave', () => { loupe.style.display = 'none'; });

// rotate — 真实旋转像素，送检图像与预览一致
$('#btn-rotate').addEventListener('click', () => {
  if (!S.image) return;
  const img = new Image();
  img.onload = () => {
    const c = document.createElement('canvas');
    c.width = img.naturalHeight; c.height = img.naturalWidth;
    const ctx = c.getContext('2d');
    ctx.translate(c.width / 2, c.height / 2);
    ctx.rotate(Math.PI / 2);
    ctx.drawImage(img, -img.naturalWidth / 2, -img.naturalHeight / 2);
    const base = S.filename.replace(/\.[^.]+$/, '');
    setImage(c.toDataURL('image/jpeg', 0.95), `${base}.jpg`);
  };
  img.src = S.image;
});
$('#btn-clear').addEventListener('click', () => { if (!S.running) clearImage(); });

/* ============================================================= pipeline */
function setStep(key, state, time = '') {
  const el = $(`.step[data-step="${key}"]`);
  if (!el) return;
  el.className = 'step' + (state ? ' ' + state : '');
  const node = $('.node', el);
  if (!node.dataset.ch) node.dataset.ch = node.textContent;
  node.innerHTML = state === 'done' ? icon('check') : state === 'fail' ? icon('x') : esc(node.dataset.ch);
  $('.tm', el).textContent = time;
}
function resetRail() { ['l0', 'l2', 'triage', 'vlm', 'l4'].forEach((k) => setStep(k, '')); }
function setRouteTag(text, dot = '') {
  $('#route-text').textContent = text;
  $('#route-dot').className = 'dot ' + dot;
}
function failRunningSteps() {
  $$('.step.running').forEach((el) => setStep(el.dataset.step, 'fail', '中断'));
}

/* ============================================================ result UI */
function showEmptyResult() {
  $('#result').classList.add('hidden');
  $('#result-empty').classList.remove('hidden');
  resetRail();
  setRouteTag('待机');
  S.verdictName = null; S.evKey = null; S.cands = []; S.barWidths.clear();
}
function prepareResult() {
  $('#result-empty').classList.add('hidden');
  $('#result').classList.remove('hidden');
  S.cands = []; S.sel = 0; S.visionRank = {}; S.last = null; S.refs = [];
  S.evKey = null; S.verdictName = null; S.barWidths.clear(); S.vlmCalled = false;

  $('#verdict-kicker').textContent = '正在执行鉴别';
  $('#verdict-name').innerHTML = '<span class="skel" style="display:inline-block;width:180px;height:48px;vertical-align:middle"></span>';
  $('#verdict-meta').innerHTML = '';
  $('#verdict').dataset.mark = '';
  setRing(0, '综合得分', '');
  setStamp(null);
  $('#reason').classList.add('hidden');
  $('#cand-title').textContent = '视觉候选';
  $('#cand-list').innerHTML = Array.from({ length: 5 }, () => '<div class="skel" style="height:50px;border-radius:12px;margin-bottom:4px"></div>').join('');
  $('#evidence').innerHTML = '<div class="skel" style="height:34px;width:60%;margin-bottom:18px"></div>' +
    Array.from({ length: 4 }, () => '<div class="skel" style="height:22px;margin-bottom:16px"></div>').join('');
  $('#refs-card').classList.add('hidden');
  $('#traits-card').classList.add('hidden');
  $('#log').innerHTML = '';
  $('#log-total').textContent = '';
  $('#feedback').classList.add('hidden');
  resetFeedback();
}

function setRing(v, label, cls) {
  const val = clamp01(v);
  const fg = $('#ring-fg');
  fg.style.strokeDashoffset = String(RING_C * (1 - val));
  fg.style.stroke = cls === 'ok' ? 'var(--jade)' : cls === 'stop' ? 'var(--cinnabar)' : cls === 'warn' ? 'var(--amber)' : cls === 'info' ? 'var(--indigo)' : 'var(--ink)';
  $('#ring-lbl').textContent = label;
  countUp($('#ring-val'), val * 100);
}
function countUp(el, to) {
  const from = parseFloat(el.dataset.v || '0');
  el.dataset.v = String(to);
  const t0 = performance.now(), dur = 800;
  cancelAnimationFrame(el._raf);
  const tick = (t) => {
    const p = Math.min(1, (t - t0) / dur);
    const e = 1 - Math.pow(1 - p, 3);
    el.innerHTML = `${(from + (to - from) * e).toFixed(1)}<small>%</small>`;
    if (p < 1) el._raf = requestAnimationFrame(tick);
  };
  el._raf = requestAnimationFrame(tick);
}
function setStamp(stateKey) {
  const el = $('#stamp');
  if (!stateKey) { el.className = 'stamp pending'; el.textContent = '核验中'; return; }
  if (stateKey === 'VISION') { el.className = 'stamp pending'; el.textContent = '视觉初判'; return; }
  const d = DECISION[stateKey] || { stamp: stateKey, cls: 'info' };
  el.className = `stamp ${d.cls}`;
  el.textContent = d.stamp;
}
function riskOf(id, fallback) {
  if (fallback) return fallback;
  const h = S.atlas.byId.get(id);
  return h ? h.risk_level : null;
}
function riskBadge(level) {
  const r = RISK[level];
  return r ? `<span class="badge ${r.cls}"><span class="dot"></span>${r.label}</span>` : '';
}
function formBadge(formType) {
  const f = FORM_META[formType];
  return f ? `<span class="badge ${f.cls}">${f.label}</span>` : '';
}

function renderVerdict({ kicker, name, id, part, risk, score, scoreLabel, decision, latency }) {
  $('#verdict-kicker').textContent = kicker;
  const nameEl = $('#verdict-name');
  if (S.verdictName !== name) {
    nameEl.textContent = name;
    nameEl.classList.remove('reveal'); void nameEl.offsetWidth; nameEl.classList.add('reveal');
    S.verdictName = name;
  }
  $('#verdict').dataset.mark = (name || '').charAt(0);
  const meta = [];
  if (id) meta.push(`<span class="code">${esc(id)}</span>`);
  if (part) meta.push(`<span class="badge">${esc(part)}</span>`);
  if (risk) meta.push(riskBadge(risk));
  if (latency) meta.push(`<span class="mono muted" style="font-size:12px">${esc(latency)}</span>`);
  if (id && S.atlas.byId.has(id)) meta.push(`<button class="link-btn" data-open-herb="${esc(id)}">药典条目${icon('arrow')}</button>`);
  $('#verdict-meta').innerHTML = meta.join('');
  const cls = decision && DECISION[decision] ? DECISION[decision].cls : '';
  setRing(score, scoreLabel, cls);
  setStamp(decision || 'VISION');
}
function renderReason(text, decision) {
  const el = $('#reason');
  if (!text) { el.classList.add('hidden'); return; }
  const cls = DECISION[decision]?.cls || '';
  el.className = 'reason ' + (cls === 'info' ? '' : cls);
  $('use', el).setAttribute('href', cls === 'ok' ? '#i-check' : cls ? '#i-alert' : '#i-info');
  $('#reason-text').textContent = text;
}

function normCand(c, mode) {
  const final = mode === 'final';
  const eb = final ? (c.evidence_breakdown || null) : null;
  let traits = eb ? eb.traits : null;
  let knowledge = eb ? eb.knowledge : null;
  const neutral = final && !S.vlmCalled && traits === 0.5 && knowledge === 0.5;
  return {
    id: c.herb_id,
    name: c.name_zh || c.herb_id,
    part: c.part_category && c.part_category !== 'unknown' ? c.part_category : (S.atlas.byId.get(c.herb_id)?.part_category || ''),
    score: final ? c.fused_score : c.fused_prob,
    vision: final ? c.vision_prob : c.classifier_prob,
    retrieval: c.retrieval_prob || 0,
    traits, knowledge, neutral,
    risk: riskOf(c.herb_id, final ? c.risk_level : null),
    conflicts: c.conflicts || [],
  };
}

function renderCandidates(raw, mode) {
  S.mode = mode;
  S.cands = (raw || []).map((c) => normCand(c, mode));
  const box = $('#cand-list');
  $('#cand-title').textContent = mode === 'final' ? '融合排序' : '视觉候选';
  if (!S.cands.length) {
    box.innerHTML = '<div class="muted" style="padding:24px 4px;font-size:13px">未生成候选结果。</div>';
    $('#evidence').innerHTML = '<div class="muted" style="font-size:13px">暂无可拆解的证据。</div>';
    return;
  }
  if (S.sel >= S.cands.length) S.sel = 0;

  const firstTop = new Map();
  $$('.cand', box).forEach((el) => firstTop.set(el.dataset.id, el.getBoundingClientRect().top));
  const prevW = S.barWidths;

  box.innerHTML = S.cands.map((c, i) => {
    let dl = '';
    if (mode === 'final') {
      const old = S.visionRank[c.id];
      if (old && old > i + 1) dl = `<span class="dl up">↑${old - i - 1}</span>`;
      else if (old && old < i + 1) dl = `<span class="dl down">↓${i + 1 - old}</span>`;
      else if (!old && Object.keys(S.visionRank).length) dl = '<span class="dl up">新</span>';
    }
    const w0 = prevW.has(c.id) ? prevW.get(c.id) : 0;
    return `<button class="cand${i === S.sel ? ' sel' : ''}" data-id="${esc(c.id)}" data-idx="${i}" role="option" aria-selected="${i === S.sel}">
      <span class="rk">${i + 1}</span>
      <span style="min-width:0">
        <span class="nm"><span>${esc(c.name)}</span>${c.risk === 'TOXIC' ? '<span class="tox" title="法定毒性"></span>' : ''}</span>
        <span class="bar"><i style="width:${w0}%"></i></span>
      </span>
      <span class="sc">${pct(c.score)}%</span>
      <span>${dl}</span>
    </button>`;
  }).join('');

  const cands = S.cands;
  const els = $$('.cand', box);
  requestAnimationFrame(() => {
    els.forEach((el, i) => {
      const c = cands[i];
      if (!c || !el.isConnected) return;
      const f = firstTop.get(c.id);
      if (f != null) {
        const dy = f - el.getBoundingClientRect().top;
        if (Math.abs(dy) > 1) el.animate([{ transform: `translateY(${dy}px)` }, { transform: 'none' }], { duration: 650, easing: 'cubic-bezier(.2,.8,.2,1)' });
      } else {
        el.animate([{ opacity: 0, transform: 'translateY(8px)' }, { opacity: 1, transform: 'none' }], { duration: 420, delay: i * 55, easing: 'cubic-bezier(.2,.8,.2,1)', fill: 'backwards' });
      }
      const w = (clamp01(c.score) * 100).toFixed(1);
      requestAnimationFrame(() => { const bar = $('.bar i', el); if (bar) bar.style.width = w + '%'; });
    });
  });
  S.barWidths = new Map(S.cands.map((c) => [c.id, (clamp01(c.score) * 100).toFixed(1)]));
  renderEvidence(S.sel);
}
$('#cand-list').addEventListener('click', (e) => {
  const b = e.target.closest('.cand');
  if (b) selectCand(+b.dataset.idx);
});
$('#cand-list').addEventListener('keydown', (e) => {
  if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
  e.preventDefault();
  const n = S.cands.length; if (!n) return;
  selectCand((S.sel + (e.key === 'ArrowDown' ? 1 : -1) + n) % n);
  $$('.cand')[S.sel]?.focus();
});
function selectCand(i) {
  S.sel = i;
  $$('.cand').forEach((el, k) => { el.classList.toggle('sel', k === i); el.setAttribute('aria-selected', String(k === i)); });
  renderEvidence(i);
}

function meter(cls, label, v, pendingText) {
  const has = v !== null && v !== undefined;
  const w = has ? (clamp01(v) * 100).toFixed(1) : 0;
  return `<div class="meter ${cls}">
    <div class="meter-top"><span>${label}</span>${has ? `<b>${pct(v)}%</b>` : `<span class="pend">${pendingText}</span>`}</div>
    <div class="bar${has ? '' : ' pending'}"><i data-w="${w}"></i></div>
  </div>`;
}
function renderEvidence(i) {
  const c = S.cands[i];
  const box = $('#evidence');
  if (!c) { box.innerHTML = ''; return; }
  const final = S.mode === 'final';
  const key = `${c.id}|${S.mode}`;
  const animate = S.evKey !== key;
  S.evKey = key;

  const traitsPend = final ? (c.neutral ? '未调用 · 中性' : '—') : '待核验';
  const tv = c.neutral ? null : c.traits;
  const kv = c.neutral ? null : c.knowledge;

  let note;
  if (!final) note = `<div class="ev-note">正在等待导诊分流与药典复核，完成后将补齐性状与药典得分。</div>`;
  else if (c.conflicts.length) note = `<div class="ev-note bad"><b>性状冲突</b>：${c.conflicts.map(esc).join('；')}</div>`;
  else if (c.neutral) note = `<div class="ev-note">本次走快通道，未调用多模态性状核验，性状与药典得分取中性先验 50%，不参与区分。</div>`;
  else note = `<div class="ev-note ok">药典性状核验一致，未见明显外观冲突。</div>`;

  box.innerHTML = `
    <div class="ev-head">
      <div style="min-width:0">
        <div class="eyebrow">第 ${i + 1} 候选 · 证据拆解</div>
        <div class="ev-name">${esc(c.name)}</div>
        <div class="ev-sub"><span class="code">${esc(c.id)}</span>${c.part ? `<span class="badge">${esc(c.part)}</span>` : ''}${riskBadge(c.risk)}</div>
      </div>
      <div class="ev-total"><b>${pct(c.score)}<small style="font-size:14px;opacity:.6">%</small></b><span>${final ? '融合得分' : '视觉得分'}</span></div>
    </div>
    <div class="meters">
      ${meter('m-vis', '视觉分类', c.vision)}
      ${meter('m-ret', '图库检索', c.retrieval)}
      ${meter('m-tr', '性状匹配', tv, traitsPend)}
      ${meter('m-kb', '药典一致', kv, traitsPend)}
    </div>
    ${note}
    ${S.atlas.byId.has(c.id) ? `<div class="ev-foot"><button class="link-btn" data-open-herb="${esc(c.id)}">在药典图录中查看${icon('arrow')}</button></div>` : ''}`;

  const bars = $$('.meter .bar i', box);
  if (animate) {
    requestAnimationFrame(() => requestAnimationFrame(() => bars.forEach((b) => { b.style.width = b.dataset.w + '%'; })));
  } else {
    bars.forEach((b) => { b.style.transition = 'none'; b.style.width = b.dataset.w + '%'; });
  }
}

function renderRefs(refs) {
  S.refs = (refs || []).filter(Boolean);
  const card = $('#refs-card');
  if (!S.refs.length) { card.classList.add('hidden'); syncExtras(); return; }
  card.classList.remove('hidden');
  $('#refs').innerHTML = S.refs.map((r, i) => `
    <button class="ref" data-idx="${i}" title="与「${esc(r.label)}」并排比对">
      <div class="img">${r.thumbnail ? `<img src="${r.thumbnail}" alt="${esc(r.label)}" loading="lazy" />` : '<span class="noimg">无图</span>'}<span class="sim">${pct(r.similarity)}%</span></div>
      <div class="cap">${esc(r.label)}</div>
    </button>`).join('');
  syncExtras();
}
$('#refs').addEventListener('click', (e) => {
  const b = e.target.closest('.ref');
  if (b) openCompare(+b.dataset.idx);
});

function fmtTraitVal(v) {
  if (typeof v === 'boolean') return v ? '是' : '否';
  if (Array.isArray(v)) return v.join('、');
  return String(v);
}
function renderTraits(payload) {
  const card = $('#traits-card');
  const merged = { ...(payload?.visual_traits || {}), ...(payload?.conditional_traits || {}) };
  const rows = Object.entries(merged)
    .filter(([, v]) => v !== null && v !== undefined && v !== 'unknown' && !(Array.isArray(v) && !v.length))
    .sort((a, b) => (TRAIT_ORDER.indexOf(a[0]) + 99) % 99 - (TRAIT_ORDER.indexOf(b[0]) + 99) % 99);
  if (!rows.length) { card.classList.add('hidden'); syncExtras(); return; }
  card.classList.remove('hidden');
  $('#traits').innerHTML = rows.map(([k, v]) =>
    `<div class="trait-row"><dt>${esc(TRAIT_LABELS[k] || k)}</dt><dd>${esc(fmtTraitVal(v))}</dd></div>`).join('');
  syncExtras();
}
function syncExtras() {
  const visible = ['#refs-card', '#traits-card'].filter((s) => !$(s).classList.contains('hidden')).length;
  $('#extras').classList.toggle('single', visible < 2);
  $('#extras').classList.toggle('hidden', visible === 0);
}

function addLog(step, detail, t = '') {
  const li = document.createElement('li');
  li.innerHTML = `<b>${esc(step)}</b><span>${detail}</span><span class="t">${esc(t)}</span>`;
  $('#log').appendChild(li);
  return li;
}

/* ======================================================= identify flow */
function setRunBusy(busy) {
  const btn = $('#run-btn');
  btn.classList.toggle('is-busy', busy);
  btn.disabled = busy || !S.image;
  const lbl = $('#run-label');
  lbl.style.display = busy ? 'inline-flex' : '';
  lbl.style.alignItems = busy ? 'center' : '';
  lbl.style.gap = busy ? '8px' : '';
  lbl.innerHTML = busy ? '<span class="spinner"></span><span>正在鉴别…</span>' : '开始鉴别';
  $('#run-kbd').classList.toggle('hidden', busy);
  stage.classList.toggle('is-scanning', busy);
  $('#btn-clear').disabled = busy || !S.image;
  $('#btn-rotate').disabled = busy || !S.image;
}

async function runIdentify() {
  if (!S.image || S.running) return;
  S.running = true;
  setRunBusy(true);
  prepareResult();
  resetRail();
  const runQc = $('#run-qc').checked;
  setStep('l0', 'running');
  setRouteTag('正在执行审方流程', 'on');

  const body = {
    image_b64: S.image,
    filename: S.filename,
    dataset: $('#dataset').value,
    use_vlm: !$('#use-vlm').disabled && $('#use-vlm').checked,
    force_vlm: !$('#force-vlm').disabled && $('#force-vlm').checked,
    run_qc: runQc,
  };
  try {
    const resp = await fetch('/v1/identify_stream', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err.error || `HTTP ${resp.status}`);
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder('utf-8');
    let buf = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split('\n');
      buf = lines.pop();
      for (const line of lines) if (line.trim()) handleEvent(JSON.parse(line), runQc);
    }
    if (buf.trim()) handleEvent(JSON.parse(buf), runQc);
  } catch (err) {
    failRunningSteps();
    setRouteTag('鉴别中断', 'err');
    addLog('异常', esc(err.message || String(err)));
    toast(`鉴别失败：${err.message || err}`, 'err', 5000);
    if (!S.cands.length) showEmptyResult();
  } finally {
    stopVlmTimer();
    S.running = false;
    setRunBusy(false);
  }
}
$('#run-btn').addEventListener('click', runIdentify);

function stopVlmTimer() { if (S.vlmTimer) { clearInterval(S.vlmTimer); S.vlmTimer = null; } }

function handleEvent(ev, runQc = true) {
  switch (ev.event) {
    case 'l0_qc': {
      if (ev.passed) {
        setStep('l0', runQc ? 'done' : 'skip', runQc ? fmtMs(ev.ms) : '已关闭');
        setStep('l2', 'running');
        addLog('图像质控', runQc ? `清晰度与曝光核验通过，清晰度指标 <span class="mono">${Number(ev.blur_score).toFixed(1)}</span>` : '已关闭质控，直接进入视觉识别', fmtMs(ev.ms));
      } else {
        setStep('l0', 'fail', fmtMs(ev.ms));
        addLog('图像质控', `未通过：${esc(ev.reason)}`, fmtMs(ev.ms));
      }
      break;
    }
    case 'l2_vision': {
      const top = ev.candidates?.[0];
      setStep('l2', 'done', fmtMs(ev.ms));
      setStep('triage', 'running');
      S.visionRank = {};
      (ev.candidates || []).forEach((c, i) => { S.visionRank[c.herb_id] = i + 1; });
      addLog('视觉初判', `首选「${esc(top?.name_zh || '—')}」，视觉得分 <span class="mono">${pct(top?.fused_prob)}%</span>，最近邻余弦距离 <span class="mono">${Number(ev.min_cosine_dist).toFixed(3)}</span>`, fmtMs(ev.ms));
      if (top) {
        renderVerdict({
          kicker: '视觉初判 · 首选', name: top.name_zh, id: top.herb_id,
          part: S.atlas.byId.get(top.herb_id)?.part_category, risk: riskOf(top.herb_id),
          score: top.fused_prob, scoreLabel: '视觉得分', decision: null, latency: `视觉 ${fmtMs(ev.ms)}`,
        });
      }
      S.sel = 0;
      renderCandidates(ev.candidates, 'vision');
      renderRefs(ev.nearest_references);
      break;
    }
    case 'triage': {
      if (ev.need_vlm) {
        setStep('triage', 'done', '慢通道');
        setStep('vlm', 'running', '0.0 s');
        const li = addLog('导诊分流', `进入慢通道：${esc(ev.reason)}。正在调用多模态模型提取客观性状…`, '0.0 s');
        const t0 = Date.now();
        S.vlmTimer = setInterval(() => {
          const s = ((Date.now() - t0) / 1000).toFixed(1) + ' s';
          li.lastElementChild.textContent = s;
          $('.step[data-step="vlm"] .tm').textContent = s;
        }, 100);
      } else {
        setStep('triage', 'done', '快通道');
        setStep('vlm', 'skip', '免检');
        setStep('l4', 'running');
        addLog('导诊分流', `命中快通道：${esc(ev.reason)}`, '');
      }
      break;
    }
    case 'vlm_done': {
      stopVlmTimer();
      S.vlmCalled = true;
      const ok = ev.ok && ev.extracted_traits?.visual_traits;
      setStep('vlm', ok ? 'done' : 'fail', fmtMs(ev.ms));
      setStep('l4', 'running');
      if (ok) {
        addLog('性状核验', '已完成客观可见性状的结构化记录（不作药名猜测）', fmtMs(ev.ms));
        renderTraits(ev.extracted_traits);
      } else {
        addLog('性状核验', `触发安全降级${ev.fallback_reason ? `（${esc(ev.fallback_reason)}）` : ''}，回退至视觉与药典规则核验`, fmtMs(ev.ms));
      }
      break;
    }
    case 'final': handleFinal(ev); break;
    case 'error': {
      failRunningSteps();
      setRouteTag('鉴别中断', 'err');
      addLog('异常', esc(ev.error));
      toast(ev.error || '服务端异常', 'err', 5000);
      if (!S.cands.length) {
        S.verdictName = null;
        renderVerdict({
          kicker: '服务异常', name: '鉴别中断',
          score: 0, scoreLabel: '综合得分', decision: 'REJECT_TO_PHARMACIST', latency: '',
        });
        const st = $('#stamp');
        st.className = 'stamp stop';
        st.textContent = '流程中断';
        renderReason(ev.error || '服务端执行异常，请查看审方日志。', 'REJECT_TO_PHARMACIST');
        renderCandidates([], 'final');
      }
      break;
    }
  }
}

function handleFinal(ev) {
  stopVlmTimer();
  S.last = ev;
  S.vlmCalled = !!ev.vlm_called;
  const d = DECISION[ev.decision_state] || { text: ev.decision_state, cls: '' };
  const retake = ev.decision_state === 'RETAKE_IMAGE';

  if (retake) {
    ['l2', 'triage', 'vlm'].forEach((k) => { if (!$(`.step[data-step="${k}"]`).classList.contains('done')) setStep(k, 'skip', ''); });
  }
  setStep('l4', 'done', fmtMs(ev.total_latency_ms));
  setRouteTag(ROUTE[ev.route] || ev.route || '审方完成', d.cls === 'ok' ? 'on' : d.cls === 'stop' ? 'err' : '');
  addLog('药典裁决', `结论「${esc(d.text)}」— ${esc(ev.reason)}`, fmtMs(ev.total_latency_ms));
  $('#log-total').textContent = `总计 ${fmtMs(ev.total_latency_ms)}`;

  const top = ev.candidates?.[0];
  if (retake || !top) {
    S.verdictName = null;
    renderVerdict({
      kicker: retake ? '图像质控' : '裁决结果', name: retake ? '请重新拍摄' : '无推荐结果',
      score: 0, scoreLabel: '综合得分', decision: ev.decision_state, latency: `总计 ${fmtMs(ev.total_latency_ms)}`,
    });
    renderCandidates([], 'final');
  } else {
    const nc = normCand(top, 'final');
    renderVerdict({
      kicker: `${ROUTE[ev.route] || '融合裁决'} · 首选`, name: nc.name, id: nc.id, part: nc.part, risk: nc.risk,
      score: nc.score, scoreLabel: '融合得分', decision: ev.decision_state,
      latency: `视觉 ${fmtMs(ev.vision_latency_ms)} · 总计 ${fmtMs(ev.total_latency_ms)}`,
    });
    S.sel = 0;
    renderCandidates(ev.candidates, 'final');
  }
  renderReason(ev.reason, ev.decision_state);
  if (ev.nearest_references && !S.refs.length) renderRefs(ev.nearest_references);
  if (!retake && top) $('#feedback').classList.remove('hidden');
}

/* ============================================================ feedback */
function resetFeedback() {
  $('#fb-controls').innerHTML = `
    <button class="btn" id="fb-confirm">${icon('check')}确认无误</button>
    <input class="text-input" id="fb-name" placeholder="如有偏差，录入正确品名" list="herb-names" />
    <button class="btn" id="fb-correct">提交纠错</button>`;
}
$('#feedback').addEventListener('click', (e) => {
  if (e.target.closest('#fb-confirm')) sendFeedback('CONFIRMED');
  else if (e.target.closest('#fb-correct')) sendFeedback('CORRECTED');
});
$('#feedback').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && e.target.id === 'fb-name') sendFeedback('CORRECTED');
});
async function sendFeedback(verdict) {
  if (!S.last) return;
  const name = ($('#fb-name')?.value || '').trim();
  if (verdict === 'CORRECTED' && !name) { toast('请先录入正确品名', 'err'); $('#fb-name').focus(); return; }
  const top = S.last.candidates?.[0] || {};
  try {
    const resp = await fetch('/v1/feedback', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        dataset: S.last.dataset, predicted_herb_id: top.herb_id || '', predicted_name: top.name_zh || '',
        verdict, corrected_name: name,
        corrected_herb_id: name ? (S.atlas.byName.get(name)?.herb_id || '') : '',
        decision_state: S.last.decision_state, route: S.last.route,
      }),
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    $('#fb-controls').innerHTML = `<span class="fb-ok">${icon('check')}已登记复核记录${verdict === 'CORRECTED' ? `：更正为「${esc(name)}」` : ''}</span>`;
  } catch (err) {
    toast(`反馈提交失败：${err.message}`, 'err');
  }
}

/* ============================================================== compare */
function openCompare(idx) {
  if (!S.refs.length) return;
  S.cmpIdx = idx;
  $('#cmp-q').src = (S.cam.active && S.liveFrame) || S.image || '';
  $('#cmp-nav').innerHTML = S.refs.length > 1 ? S.refs.map((r, i) =>
    `<button class="btn sm${i === idx ? ' on' : ''}" data-idx="${i}">${esc(r.label)} · <span class="mono">${pct(r.similarity)}%</span></button>`).join('') : '';
  const r = S.refs[idx];
  $('#cmp-r').src = r.thumbnail || '';
  $('#cmp-ref-name').textContent = r.label;
  $('#cmp-ref-sim').textContent = `相似度 ${pct(r.similarity)}%`;
  $('#cmp-title').textContent = `标本对照 · ${r.label}`;
  const m = $('#cmp-modal');
  m.classList.add('open'); m.setAttribute('aria-hidden', 'false');
}
function closeCompare() { const m = $('#cmp-modal'); m.classList.remove('open'); m.setAttribute('aria-hidden', 'true'); }
$('#cmp-close').addEventListener('click', closeCompare);
$('#cmp-modal').addEventListener('click', (e) => { if (e.target.id === 'cmp-modal') closeCompare(); });
$('#cmp-nav').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) openCompare(+b.dataset.idx); });

/* =============================================================== camera */
function setCameraUI(on) {
  $('#camera').classList.toggle('hidden', !on);
  $('#photo-tools').classList.toggle('hidden', on);
  $('#camera-tools').classList.toggle('hidden', !on);
  $('#run-btn').classList.toggle('hidden', on);
  $('#snap-btn').classList.toggle('hidden', !on);
  if (on) {
    $('#stage-empty').classList.add('hidden');
    $('#photo').classList.add('hidden');
    loupe.style.display = 'none';
    $('#file-name').textContent = '实时摄像头';
  } else if (S.image) {
    $('#photo').classList.remove('hidden');
    $('#file-name').textContent = S.filename;
  } else {
    $('#stage-empty').classList.remove('hidden');
    $('#file-name').textContent = '未载入图像';
  }
}
async function startCamera(deviceId = null) {
  if (!navigator.mediaDevices?.getUserMedia) {
    toast('当前环境不支持摄像头，请通过 localhost 或 HTTPS 访问', 'err', 5000);
    return;
  }
  stopCamera(false);
  const C = S.cam;
  try {
    const v = deviceId
      ? { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
      : { facingMode: { ideal: C.facing }, width: { ideal: 1280 }, height: { ideal: 720 } };
    C.stream = await navigator.mediaDevices.getUserMedia({ video: v, audio: false });
    const video = $('#camera-video');
    video.srcObject = C.stream;
    await video.play().catch(() => {});
    const devs = await navigator.mediaDevices.enumerateDevices().catch(() => []);
    C.devices = devs.filter((d) => d.kind === 'videoinput');
    const activeId = C.stream.getVideoTracks()[0]?.getSettings?.().deviceId;
    const k = C.devices.findIndex((d) => d.deviceId === activeId);
    if (k >= 0) C.idx = k;
    $('#btn-switch-cam').disabled = C.devices.length < 2 && !('facingMode' in (C.stream.getVideoTracks()[0]?.getSettings?.() || {}));
    C.active = true; C.lastId = null; C.stable = 0; C.refsId = null;
    setCameraUI(true);
    $('#cam-name').textContent = '对准饮片…';
    $('#cam-score').textContent = '等待首帧';
    updateStability(0);
    prepareResult();
    resetRail();
    setRouteTag('实时摄像头 · 纯视觉连续识别', 'on');
    startLive();
  } catch (err) {
    toast(`无法开启摄像头：${err.message || err.name || '请检查权限'}`, 'err', 5000);
    stopCamera();
  }
}
function stopCamera(restore = true) {
  const C = S.cam;
  pauseLive(true);
  if (C.stream) { C.stream.getTracks().forEach((t) => t.stop()); C.stream = null; }
  $('#camera-video').srcObject = null;
  const was = C.active;
  C.active = false;
  if (restore || was) setCameraUI(false);
  if (restore && was && !S.last) showEmptyResult();
}
function startLive() {
  const C = S.cam;
  if (!C.active || C.live) return;
  C.live = true;
  $('#btn-live').classList.add('is-on');
  $('#btn-live').innerHTML = `${icon('pause')}<span>暂停</span>`;
  $('#cam-hud').textContent = '实时识别';
  $('.hud .rec').style.display = '';
  scheduleLive(60);
}
function pauseLive(silent = false) {
  const C = S.cam;
  C.live = false;
  if (C.timer) { clearTimeout(C.timer); C.timer = null; }
  $('#btn-live').classList.remove('is-on');
  $('#btn-live').innerHTML = `${icon('play')}<span>继续</span>`;
  if (!silent && C.active) { $('#cam-hud').textContent = '已暂停'; $('.hud .rec').style.display = 'none'; }
}
function scheduleLive(ms = 220) {
  const C = S.cam;
  if (!C.live || !C.active) return;
  clearTimeout(C.timer);
  C.timer = setTimeout(liveTick, ms);
}
function captureFrame(maxSide = 640, q = 0.86) {
  const video = $('#camera-video');
  if (!video || video.readyState < 2 || !video.videoWidth) return null;
  const s = Math.min(1, maxSide / Math.max(video.videoWidth, video.videoHeight));
  const c = $('#camera-canvas');
  c.width = Math.max(1, Math.round(video.videoWidth * s));
  c.height = Math.max(1, Math.round(video.videoHeight * s));
  c.getContext('2d').drawImage(video, 0, 0, c.width, c.height);
  return c.toDataURL('image/jpeg', q);
}
async function liveTick() {
  const C = S.cam;
  if (!C.live || !C.active) return;
  if (C.inflight) { scheduleLive(120); return; }
  const frame = captureFrame();
  if (!frame) { scheduleLive(180); return; }
  C.inflight = true;
  try {
    const resp = await fetch('/v1/identify', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        image_b64: frame, filename: 'camera_live.jpg', dataset: $('#dataset').value,
        use_vlm: false, force_vlm: false, run_qc: $('#run-qc').checked, include_refs: true,
      }),
    });
    if (!resp.ok || !C.active) return;
    const data = await resp.json();
    if (C.active) renderLive(data, frame);
  } catch (e) {
    if (C.active) $('#cam-hud').textContent = '帧请求异常';
  } finally {
    C.inflight = false;
    if (C.live && C.active) scheduleLive(220);
  }
}
function updateStability(n) {
  $$('#stab-bar span').forEach((s, i) => s.classList.toggle('on', i < Math.min(5, n)));
  $('#reticle').classList.toggle('locked', n >= 3);
}
function renderLive(data, frame) {
  const C = S.cam;
  S.liveFrame = frame;
  S.vlmCalled = false;
  $('#cam-latency').textContent = fmtMs(data.total_latency_ms);
  if (data.decision_state === 'RETAKE_IMAGE') {
    C.lastId = null; C.stable = 0; updateStability(0);
    $('#cam-name').textContent = '画面待调整';
    $('#cam-score').textContent = '请对焦或改善光线';
    setStep('l0', 'fail', '未过'); ['l2', 'triage', 'vlm'].forEach((k) => setStep(k, 'skip')); setStep('l4', 'done', fmtMs(data.total_latency_ms));
    renderVerdict({ kicker: '实时 · 图像质控', name: '画面待调整', score: 0, scoreLabel: '综合得分', decision: 'RETAKE_IMAGE', latency: fmtMs(data.total_latency_ms) });
    renderReason(data.reason, 'RETAKE_IMAGE');
    return;
  }
  const top = data.candidates?.[0];
  if (top && top.herb_id === C.lastId) C.stable += 1;
  else { C.lastId = top?.herb_id || null; C.stable = top ? 1 : 0; }
  updateStability(C.stable);
  $('#cam-name').textContent = top ? top.name_zh : '无候选';
  $('#cam-score').textContent = top ? `${pct(top.fused_score)}% · ${C.stable >= 3 ? '已稳定锁定' : `连续 ${C.stable} 帧`}` : '';

  setStep('l0', 'done', '通过'); setStep('l2', 'done', fmtMs(data.vision_latency_ms));
  setStep('triage', 'done', '实时'); setStep('vlm', 'skip', '免检'); setStep('l4', 'done', fmtMs(data.total_latency_ms));
  if (top) {
    const nc = normCand(top, 'final');
    renderVerdict({
      kicker: '实时摄像头 · 纯视觉', name: nc.name, id: nc.id, part: nc.part, risk: nc.risk,
      score: nc.score, scoreLabel: '综合得分', decision: data.decision_state,
      latency: `视觉 ${fmtMs(data.vision_latency_ms)} · 总计 ${fmtMs(data.total_latency_ms)}`,
    });
  }
  renderReason(data.reason, data.decision_state);
  S.visionRank = {};
  renderCandidates(data.candidates, 'final');
  if (data.nearest_references?.length && C.refsId !== top?.herb_id) {
    C.refsId = top?.herb_id || null;
    renderRefs(data.nearest_references);
  }
  $('#log').innerHTML = '';
  addLog('实时鉴别', `首选「${esc(top?.name_zh || '—')}」，最近邻距离 <span class="mono">${Number(data.min_cosine_dist ?? 0).toFixed(3)}</span>，连续稳定 ${C.stable} 帧。点「抓拍 · 完整核验」可触发五层完整复核。`, fmtMs(data.total_latency_ms));
  $('#feedback').classList.add('hidden');
}
async function snapshotVerify() {
  if (!S.cam.active) return;
  const snap = captureFrame(1280, 0.92);
  if (!snap) { toast('尚未获取到有效画面，请稍候', 'err'); return; }
  stopCamera(false);
  setImage(snap, 'camera_snapshot.jpg');
  await runIdentify();
}
async function switchCamera() {
  const C = S.cam;
  if (!C.active) return;
  if (C.devices.length > 1) { C.idx = (C.idx + 1) % C.devices.length; await startCamera(C.devices[C.idx].deviceId); }
  else { C.facing = C.facing === 'environment' ? 'user' : 'environment'; await startCamera(null); }
}
$('#btn-camera').addEventListener('click', () => startCamera());
$('#btn-close-cam').addEventListener('click', () => stopCamera());
$('#btn-live').addEventListener('click', () => (S.cam.live ? pauseLive() : startLive()));
$('#btn-switch-cam').addEventListener('click', switchCamera);
$('#snap-btn').addEventListener('click', snapshotVerify);

/* ================================================================ ATLAS */
function ensureAtlas() {
  const A = S.atlas;
  if (A.loaded) return Promise.resolve();
  if (A.loading) return A.loading;
  A.loading = fetch('/v1/kb/search?all=1&dedup=1')
    .then((r) => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json(); })
    .then((data) => {
      A.rawTotal = data.raw_total || (data.items || []).length;
      A.items = (data.items || []).map((it) => {
        const traitVals = Object.values(it.traits || {}).flat().filter((v) => v && v !== 'unknown');
        const at = it.atlas || null;
        const sec = at?.sections || {};
        // 有药材来源图则以来源图为主图，否则回退饮片实拍图
        it._thumb = at?.plate_img || at?.decoction_img || null;
        it._group = PART_TO_GROUP[it.part_code] || 'others';
        const specNames = (it.specs || []).map((s) => `${s.name_zh} ${s.processing_method}`);
        it._hay = [
          it.name_zh, it.herb_id, ...(it.alias_ids || []), ...(it.aliases || []),
          it.processing_method, it.processing_summary, it.part_category, ...specNames,
          at?.latin_name, sec.nature_flavor, sec.functions, sec.source,
          ...traitVals, ...(it.confusable_with || []),
        ].filter(Boolean).join(' ').toLowerCase();
        return it;
      });
      A.byId = new Map();
      A.byName = new Map();
      const dlNames = [];
      A.items.forEach((it) => {
        A.byId.set(it.herb_id, it);
        (it.alias_ids || []).forEach((aid) => A.byId.set(aid, it));
        A.byName.set(it.name_zh, it);
        dlNames.push(it.name_zh);
        (it.aliases || []).forEach((an) => { if (!A.byName.has(an)) A.byName.set(an, it); });
      });
      A.loaded = true;
      $('#herb-names').innerHTML = dlNames.map((n) => `<option value="${esc(n)}">`).join('');
      renderStats();
    })
    .catch((err) => {
      A.loading = null;
      toast(`药典数据加载失败：${err.message}`, 'err');
      throw err;
    });
  return A.loading;
}
function renderStats() {
  const A = S.atlas;
  const sub = $('#atlas-sub');
  if (sub) sub.textContent = `共收录 ${A.items.length} 味`;
}
function tokens() { return S.atlas.q.toLowerCase().split(/\s+/).filter(Boolean); }
function hl(text, toks) {
  let out = esc(text);
  if (!toks.length) return out;
  const pattern = toks.map((t) => esc(t).replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|');
  return out.replace(new RegExp(`(${pattern})`, 'gi'), '<mark>$1</mark>');
}
function atlasBaseFilter() {
  const A = S.atlas, toks = tokens();
  return A.items.filter((it) =>
    (!A.risk || it.risk_level === A.risk) &&
    toks.every((t) => it._hay.includes(t)));
}
function renderParts(base) {
  const A = S.atlas;
  const counts = {};
  base.forEach((it) => { counts[it._group] = (counts[it._group] || 0) + 1; });
  $('#parts').innerHTML = `<div class="eyebrow">分类浏览</div>
    <button class="part-btn" data-part="" aria-pressed="${A.part === ''}"><span class="pc">全部</span><span class="n">${base.length}</span></button>` +
    GROUPS.map(([gid, name]) => `<button class="part-btn" data-part="${gid}" aria-pressed="${A.part === gid}" ${counts[gid] ? '' : 'disabled'}>
      <span class="pc">${name}</span><span class="n">${counts[gid] || 0}</span></button>`).join('');
}
function previewTraits(it, toks) {
  const vals = [];
  const t = it.traits || {};
  const all = PREVIEW_TRAITS.flatMap((k) => (Array.isArray(t[k]) ? t[k] : t[k] ? [t[k]] : []));
  if (toks.length) all.filter((v) => toks.some((q) => String(v).toLowerCase().includes(q))).forEach((v) => vals.push(v));
  all.forEach((v) => { if (!vals.includes(v)) vals.push(v); });
  return vals.slice(0, 3);
}
function herbCard(it, toks) {
  const riskPin = it.risk_level !== 'NORMAL' ? `<span class="herb-risk-pin">${riskBadge(it.risk_level)}</span>` : '';
  const hasPlate = !!(it.atlas && it.atlas.plate_img);
  const imgTag = it._thumb
    ? `<span class="herb-img-tag">${hasPlate ? '图鉴' : '饮片'}</span>`
    : '';
  const thumbHTML = it._thumb
    ? `<div class="herb-thumb"><img src="${esc(it._thumb)}" alt="${esc(it.name_zh)}" loading="lazy" />${imgTag}${riskPin}</div>`
    : `<div class="herb-thumb herb-thumb-empty"><span class="glyph">${esc(it.name_zh.charAt(0))}</span>${riskPin}</div>`;
  const latin = (it.atlas && it.atlas.latin_name) ? it.atlas.latin_name : '';
  const nSpecs = (it.specs || []).length;
  const procTxt = it.processing_summary || it.processing_method || it.part_category || '—';
  const metaTxt = nSpecs > 1 ? `${procTxt} · ${nSpecs} 规格` : procTxt;
  const traits = previewTraits(it, toks);
  const traitsHTML = traits.length
    ? `<div class="herb-traits">${traits.map((v) => `<span>${hl(String(v), toks)}</span>`).join('')}</div>`
    : '';
  const nConf = (it.confusable_with || []).length;
  const confHTML = nConf > 0
    ? `<span class="conf"><svg><use href="#i-swap"/></svg>易混 ${nConf}</span>`
    : `<span class="conf">无易混记录</span>`;
  return `<button class="herb" data-open-herb="${esc(it.herb_id)}">
    ${thumbHTML}
    <div class="herb-body">
      <div class="herb-top">
        <div class="herb-name">${hl(it.name_zh, toks)}</div>
        <div class="herb-id">${hl(it.herb_id, toks)}</div>
      </div>
      ${latin ? `<div class="herb-latin">${hl(latin, toks)}</div>` : ''}
      <div class="herb-meta">${hl(metaTxt, toks)}</div>
      ${traitsHTML}
      <div class="herb-foot">
        ${confHTML}
        <svg class="arrow"><use href="#i-arrow"/></svg>
      </div>
    </div>
  </button>`;
}
function traitsInline(traits, toks) {
  return Object.entries(traits || {})
    .filter(([, v]) => v && v !== 'unknown' && (!Array.isArray(v) || v.length))
    .map(([k, v]) => `<b>${esc(TRAIT_LABELS[k] || k)}</b> ${hl(Array.isArray(v) ? v.join('、') : String(v), toks)}`)
    .join('　');
}
function renderAtlas() {
  const A = S.atlas;
  if (!A.loaded) return;
  const toks = tokens();
  const base = atlasBaseFilter();
  renderParts(base);
  const items = A.part ? base.filter((it) => it._group === A.part) : base;
  $('#atlas-count').innerHTML = `共 <b>${items.length}</b> 味`;
  const body = $('#atlas-body');

  if (!items.length) {
    body.innerHTML = `<div class="atlas-empty"><h3>未找到匹配的饮片</h3><p>尝试更换关键词，或清除部位、风险与图鉴筛选。</p></div>`;
    return;
  }
  if (A.view === 'table') {
    body.innerHTML = `<div class="table-wrap"><table class="tbl"><thead><tr>
      <th>图鉴</th><th>编码</th><th>品名</th><th>药用部位</th><th>炮制与规格</th><th>风险</th><th>易混对照</th><th>客观视觉性状</th></tr></thead><tbody>
      ${items.map((it) => `<tr data-open-herb="${esc(it.herb_id)}">
        <td>${it._thumb ? `<div class="tbl-thumb"><img src="${esc(it._thumb)}" alt="${esc(it.name_zh)}" loading="lazy" /></div>` : `<div class="tbl-thumb empty">${esc(it.name_zh.charAt(0))}</div>`}</td>
        <td><span class="code">${hl(it.herb_id, toks)}</span></td>
        <td class="nm">${hl(it.name_zh, toks)}</td>
        <td>${esc(it.part_category)}</td>
        <td>${hl(it.processing_summary || it.processing_method || '—', toks)}</td>
        <td>${riskBadge(it.risk_level)}</td>
        <td>${(it.confusable_with || []).map((n) => hl(n, toks)).join('、') || '<span class="muted">—</span>'}</td>
        <td class="tr">${traitsInline(it.traits, toks) || '<span class="muted">—</span>'}</td>
      </tr>`).join('')}</tbody></table></div>`;
    return;
  }
  const groups = A.part ? GROUPS.filter((g) => g[0] === A.part) : GROUPS;
  body.innerHTML = groups.map(([gid, name]) => {
    const list = items.filter((it) => it._group === gid);
    if (!list.length) return '';
    return `<section class="group">
      <div class="group-head"><h2>${name}</h2><span class="n">${list.length} 味</span></div>
      <div class="grid">${list.map((it) => herbCard(it, toks)).join('')}</div>
    </section>`;
  }).join('');
}

const atlasQ = $('#atlas-q');
const onAtlasInput = debounce(() => { S.atlas.q = atlasQ.value.trim(); renderAtlas(); }, 120);
atlasQ.addEventListener('input', () => {
  $('#atlas-clear').classList.toggle('hidden', !atlasQ.value);
  $('#atlas-kbd').classList.toggle('hidden', !!atlasQ.value);
  onAtlasInput();
});
$('#atlas-clear').addEventListener('click', () => {
  atlasQ.value = ''; S.atlas.q = '';
  $('#atlas-clear').classList.add('hidden'); $('#atlas-kbd').classList.remove('hidden');
  renderAtlas(); atlasQ.focus();
});
$('#risk-seg').addEventListener('click', (e) => {
  const b = e.target.closest('button'); if (!b) return;
  S.atlas.risk = b.dataset.risk;
  $$('#risk-seg button').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
  renderAtlas();
});
$('#view-seg').addEventListener('click', (e) => {
  const b = e.target.closest('button'); if (!b) return;
  S.atlas.view = b.dataset.view;
  $$('#view-seg button').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
  renderAtlas();
});
$('#parts').addEventListener('click', (e) => {
  const b = e.target.closest('.part-btn'); if (!b || b.disabled) return;
  S.atlas.part = b.dataset.part;
  renderAtlas();
  const top = $('#view-atlas .atlas').getBoundingClientRect().top + window.scrollY - 140;
  if (window.scrollY > top) window.scrollTo({ top, behavior: 'smooth' });
});

/* --------------------------------------------------------------- drawer */
const MONO_CORE = [
  ['source', '来源'], ['nature_flavor', '性味归经'], ['functions', '功能主治'],
  ['appearance', '性状详述'], ['dosage', '用量用法'], ['storage', '贮藏'],
];
const MONO_MORE = [
  ['plant_morphology', '原植物形态'], ['chemistry', '化学成分'], ['assay', '含测指标'], ['pharmacology', '药理作用'],
];

function openLightbox(src, cap) {
  if (!src) return;
  $('#lb-img').src = src;
  $('#lb-cap').textContent = cap || '';
  const m = $('#img-lightbox');
  m.classList.add('open'); m.setAttribute('aria-hidden', 'false');
}
function closeLightbox() {
  const m = $('#img-lightbox');
  m.classList.remove('open'); m.setAttribute('aria-hidden', 'true');
}
$('#lb-close').addEventListener('click', closeLightbox);
$('#img-lightbox').addEventListener('click', (e) => { if (e.target.id === 'img-lightbox') closeLightbox(); });

function buildTraitRows(t) {
  return TRAIT_ORDER.filter((k) => t[k] && (!Array.isArray(t[k]) || t[k].length))
    .concat(Object.keys(t).filter((k) => !TRAIT_ORDER.includes(k)))
    .map((k) => {
      const v = Array.isArray(t[k]) ? t[k] : [t[k]];
      return `<dt>${esc(TRAIT_LABELS[k] || k)}</dt><dd><div class="chips">${v.map((x) => `<span class="chip">${esc(x)}</span>`).join('')}</div></dd>`;
    }).join('');
}

let drawerReturnFocus = null;
async function openHerb(id) {
  try { await ensureAtlas(); } catch (e) { return; }
  const it = S.atlas.byId.get(id) || S.atlas.byName.get(id);
  if (!it) { toast(`药典中未找到「${id}」`, 'err'); return; }
  const specs = (it.specs && it.specs.length) ? it.specs : [{
    herb_id: it.herb_id, name_zh: it.name_zh, processing_method: it.processing_method,
    risk_level: it.risk_level, traits: it.traits || {},
  }];
  // 若通过特定炮制品编码/名称跳转，默认高亮该规格
  let activeSpecIdx = specs.findIndex((s) => s.herb_id === id || s.name_zh === id);
  if (activeSpecIdx < 0) activeSpecIdx = 0;
  const activeSpec = specs[activeSpecIdx];

  const at = it.atlas || null;
  const sec = at?.sections || {};
  const conf = (it.confusable_with || []).map((n) => {
    const target = S.atlas.byName.get(n);
    return `<button class="conf-chip" ${target ? `data-open-herb="${esc(target.herb_id)}"` : 'disabled'}>${esc(n)}${target ? icon('link') : ''}</button>`;
  }).join('');

  // 有药材来源图则以来源图为主图，可切换至全部饮片实拍图与附加图
  const imgs = [];
  if (at?.plate_img) imgs.push({ label: at.plate_label ? `来源 · ${at.plate_label}` : '药材来源图', src: at.plate_img });
  if (at?.decoction_img) imgs.push({ label: at.decoction_label ? `饮片 · ${at.decoction_label}` : '饮片实拍图', src: at.decoction_img });
  (at?.extra_images || []).forEach((ex) => {
    const prefix = ex.slot === 'plate' ? '来源' : '饮片';
    imgs.push({ label: ex.label ? `${prefix} · ${ex.label}` : `${prefix}图`, src: ex.url });
  });
  const srcCite = at?.vol ? `《中国药典中药材及饮片彩色图鉴》第 ${at.vol} 卷${at.plate_page ? ` · P.${at.plate_page}` : ''}` : '';
  const galleryHTML = imgs.length ? `
    <div class="d-sec">
      <div class="d-gallery" id="d-gallery">
        <div class="d-gallery-stage" id="d-gallery-stage" title="点击放大查看">
          <img id="d-gallery-img" src="${esc(imgs[0].src)}" alt="${esc(it.name_zh)} ${esc(imgs[0].label)}" />
        </div>
        <div class="d-gallery-bar">
          ${imgs.length > 1
            ? `<div class="d-gallery-tabs">${imgs.map((g, idx) => `<button type="button" class="${idx === 0 ? 'on' : ''}" data-g-src="${esc(g.src)}" data-g-lbl="${esc(it.name_zh)} · ${esc(g.label)}">${esc(g.label)}</button>`).join('')}</div>`
            : `<span style="font-size:11.5px;color:var(--ink-2)">${esc(imgs[0].label)}</span>`}
          <span class="d-gallery-src">${esc(srcCite)}</span>
        </div>
      </div>
    </div>` : '';

  const coreMono = MONO_CORE.filter(([k]) => sec[k]).map(([k, lbl]) => `<dt>${lbl}</dt><dd>${esc(sec[k])}</dd>`).join('');
  const moreMono = MONO_MORE.filter(([k]) => sec[k]).map(([k, lbl]) => `<dt>${lbl}</dt><dd>${esc(sec[k])}</dd>`).join('');
  const monoHTML = (coreMono || moreMono) ? `
    <div class="d-sec"><h4>药典详录</h4>
      ${coreMono ? `<dl class="kv">${coreMono}</dl>` : ''}
      ${moreMono ? `<details class="d-more"><summary>展开原植物形态、化学成分与药理作用</summary><dl class="kv">${moreMono}</dl></details>` : ''}
    </div>` : '';

  const specsHTML = specs.length > 1 ? `
    <div class="d-sec"><h4>收录饮片与炮制规格（${specs.length} 项）</h4>
      <div class="chips" id="d-specs" style="gap:6px">
        ${specs.map((s, idx) => `<button type="button" class="rel-chip${idx === activeSpecIdx ? ' on' : ''}" data-spec-idx="${idx}"><b>${esc(s.name_zh)}</b><span class="pm">${esc(s.processing_method || '生品')}</span></button>`).join('')}
      </div>
    </div>` : '';

  $('#drawer-head').innerHTML = `
    <button class="icon-btn close" id="drawer-close" aria-label="关闭">${icon('x')}</button>
    <span class="wm">${esc(it.name_zh.charAt(0))}</span>
    <span class="eyebrow">${esc(it.part_code)} · ${esc(it.part_category)}</span>
    <div class="big">${esc(it.name_zh)}</div>
    ${at?.latin_name ? `<div class="latin">${esc(at.latin_name)}</div>` : ''}
    <div class="verdict-meta">${riskBadge(it.risk_level)}<span class="code" id="d-spec-code">${esc(activeSpec.herb_id)}</span>${specs.length > 1 ? `<span class="badge">${specs.length} 项规格</span>` : ''}</div>`;
  $('#drawer-body').innerHTML = `
    ${galleryHTML}
    ${specsHTML}
    ${it.risk_level === 'TOXIC' ? `<div class="d-sec"><div class="d-warn">${icon('alert')}<span>本品为法定毒性品种，系统识别结果一律转交执业药师人工复核。</span></div></div>` : ''}
    ${it.risk_level === 'HIGH' ? `<div class="d-sec"><div class="d-warn" style="background:var(--amber-soft);color:var(--amber)">${icon('alert')}<span>本品为高风险易混品种，鉴别时请重点比对易混对照。</span></div></div>` : ''}
    <div class="d-sec"><h4>基本属性</h4>
      <dl class="kv">
        <dt>统一编码</dt><dd class="mono" id="d-kv-id">${esc(activeSpec.herb_id)}</dd>
        <dt>炮制规格</dt><dd id="d-kv-pm">${esc(activeSpec.processing_method || '—')}</dd>
        <dt>药用部位</dt><dd>${esc(it.part_category)}</dd>
      </dl>
    </div>
    <div class="d-sec"><h4>客观视觉性状</h4>
      <div id="d-traits-wrap">${buildTraitRows(activeSpec.traits || {}) ? `<dl class="kv">${buildTraitRows(activeSpec.traits || {})}</dl>` : '<p class="muted">暂无细化视觉性状记录。</p>'}</div>
    </div>
    ${monoHTML}
    ${conf ? `<div class="d-sec"><h4>易混品种对照</h4><div class="chips" style="gap:8px">${conf}</div></div>` : ''}`;

  const gStage = $('#d-gallery-stage');
  if (gStage) {
    let curCap = `${it.name_zh} · ${imgs[0].label}${srcCite ? `（${srcCite}）` : ''}`;
    gStage.addEventListener('click', () => openLightbox($('#d-gallery-img')?.src, curCap));
    $$('#d-gallery .d-gallery-tabs button').forEach((btn) => {
      btn.addEventListener('click', () => {
        $$('#d-gallery .d-gallery-tabs button').forEach((x) => x.classList.remove('on'));
        btn.classList.add('on');
        $('#d-gallery-img').src = btn.dataset.gSrc;
        curCap = `${btn.dataset.gLbl}${srcCite ? `（${srcCite}）` : ''}`;
      });
    });
  }
  $$('#d-specs button').forEach((btn) => {
    btn.addEventListener('click', () => {
      const sp = specs[+btn.dataset.specIdx];
      if (!sp) return;
      $$('#d-specs button').forEach((x) => x.classList.remove('on'));
      btn.classList.add('on');
      $('#d-spec-code').textContent = sp.herb_id;
      $('#d-kv-id').textContent = sp.herb_id;
      $('#d-kv-pm').textContent = sp.processing_method || '—';
      const rowsHtml = buildTraitRows(sp.traits || {});
      $('#d-traits-wrap').innerHTML = rowsHtml ? `<dl class="kv">${rowsHtml}</dl>` : '<p class="muted">暂无细化视觉性状记录。</p>';
    });
  });
  $('#drawer-body').scrollTop = 0;
  if (!$('#drawer').classList.contains('open')) drawerReturnFocus = document.activeElement;
  $('#drawer').classList.add('open');
  $('#drawer').setAttribute('aria-hidden', 'false');
  $('#scrim').classList.add('open');
  setTimeout(() => $('#drawer-close')?.focus({ preventScroll: true }), 50);
}
function closeDrawer() {
  $('#drawer').classList.remove('open');
  $('#drawer').setAttribute('aria-hidden', 'true');
  $('#scrim').classList.remove('open');
  drawerReturnFocus?.focus?.({ preventScroll: true });
}
$('#scrim').addEventListener('click', closeDrawer);
$('#drawer').addEventListener('click', (e) => { if (e.target.closest('#drawer-close')) closeDrawer(); });

// 全局：任何 data-open-herb 元素打开药典条目
document.addEventListener('click', (e) => {
  const el = e.target.closest('[data-open-herb]');
  if (el && !el.disabled) { e.preventDefault(); openHerb(el.dataset.openHerb); }
});

/* ============================================================ keyboard */
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    if ($('#img-lightbox').classList.contains('open')) { closeLightbox(); return; }
    if ($('#cmp-modal').classList.contains('open')) { closeCompare(); return; }
    if ($('#drawer').classList.contains('open')) { closeDrawer(); return; }
    if (document.activeElement === atlasQ) { atlasQ.blur(); return; }
  }
  if ($('#cmp-modal').classList.contains('open') && S.refs.length > 1 && (e.key === 'ArrowRight' || e.key === 'ArrowLeft')) {
    openCompare((S.cmpIdx + (e.key === 'ArrowRight' ? 1 : -1) + S.refs.length) % S.refs.length);
    return;
  }
  if ((e.metaKey || e.ctrlKey) && e.key === 'Enter' && S.route === 'identify') {
    e.preventDefault();
    if (S.cam.active) snapshotVerify(); else runIdentify();
    return;
  }
  if (e.key === '/' && S.route === 'atlas' && !isTyping(document.activeElement)) {
    e.preventDefault(); atlasQ.focus(); atlasQ.select();
  }
});

/* ================================================================ boot */
if (!IS_MAC) {
  $('#run-kbd').textContent = 'Ctrl ↵';
  const t2 = $('.stage-empty .t2');
  if (t2) t2.innerHTML = '点击选择 · 拖入照片 · <kbd>Ctrl</kbd><kbd>V</kbd> 粘贴';
}
setRoute(routeFromHash());
(document.fonts?.ready || Promise.resolve()).then(placeNavPill);
loadHealth().then(() => {
  // 空闲时预载药典，用于风险标注、品名联想与条目跳转
  const idle = window.requestIdleCallback || ((fn) => setTimeout(fn, 300));
  idle(() => ensureAtlas().then(() => { if (S.route === 'atlas') renderAtlas(); }).catch(() => {}));
});
