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
// 小于 0.1% 的概率显示为 <0.1，避免一串 0.0% 的伪精确
const pctS = (v) => { const n = Number(v || 0); return n > 0 && n < 0.001 ? '<0.1' : pct(n); };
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
  REJECT_TO_PHARMACIST: { stamp: '建议复核',     text: '建议复核',     cls: 'stop' },
};
const ROUTE = {
  FAST_PATH_VISION:       '快通道 · 视觉直出',
  SLOW_PATH_VLM_DECISION: '慢通道 · 性状融合',
};
const VOL_ZH = ['', '卷一', '卷二', '卷三', '卷四', '卷五', '卷六'];
function routeText(route, vlmCalled) {
  if (route === 'SLOW_PATH_VLM_DECISION' && !vlmCalled) return '融合裁决 · 纯视觉';
  return ROUTE[route] || route || '审方完成';
}
// 后端裁决原因码 → 可读解释（原始码仍以小字保留，便于审计溯源）
const REASON_TEXT = {
  FAST_PATH_VISION_HIGH_CONF: '视觉分类高置信，且与次选候选拉开显著分差；未命中药典易混对与法定毒性规则，直接采纳视觉结论。',
  SLOW_PATH_HIGH_CONF_NO_FATAL_CONFLICT: '经多模态性状核验与药典规则融合，首选候选综合置信度达标，未发现致命性状冲突。',
  LOW_CONFIDENCE_OR_MARGIN_REJECT: '融合后综合置信度不足，或前两名候选分差过小；系统不作自动结论，建议执业药师人工复核。',
  NO_VISION_CANDIDATES: '视觉模型未产生有效候选，请确认图像内容为中药饮片后重新采集。',
  TOXIC_HARD_BLOCK: '首选候选属法定毒性饮片，依安全规则强制转交执业药师人工复核。',
  FATAL_TRAIT_CONFLICT: '客观可见性状与药典记载存在致命冲突，系统拒绝自动结论。',
};
function humanReason(raw, vlmCalled = S.vlmCalled) {
  const s = String(raw || '').trim();
  const m = s.match(/^([A-Z][A-Z0-9_]+)\s*(?::\s*(.+)|\((.+)\))?$/s);
  if (!m || !REASON_TEXT[m[1]]) return { text: s, code: '' };
  let text = REASON_TEXT[m[1]];
  const detail = (m[2] || m[3] || '').trim();
  if (m[1] === 'SLOW_PATH_HIGH_CONF_NO_FATAL_CONFLICT' && !vlmCalled) {
    text = '已按高风险或易混规则进入融合裁决（未启用多模态性状核验），首选候选综合置信度达标，未见规则冲突。';
  }
  if (m[1] === 'FATAL_TRAIT_CONFLICT' && detail) text += `冲突项：${detail}`;
  if (m[1] === 'TOXIC_HARD_BLOCK' && detail) text = `「${detail.split(/\s/)[0]}」` + text.replace(/^首选候选/, '');
  return { text, code: m[1] };
}
// 分类由知识库的部位表提供。
const GROUPS = [];
const MODEL_NAMES = {
  'herbid_v5.2_dinov3b_320_439cls': 'HerbID V5.2 · DINOv3-B · 439类（推荐）',
  'herbid_v5.1_dinov3b_320_423cls': 'HerbID V5.1 · DINOv3-B · 423类',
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
  loupeZoom: 2.4,
  running: false,
  mode: 'vision',
  vlmCalled: false,
  vlmTraitVals: new Set(),
  cands: [],
  sel: 0,
  visionRank: {},
  barWidths: new Map(),
  evKey: null,
  verdictName: null,
  refs: [],
  cmpItems: [],
  cmpMode: 'side',
  last: null,
  vlmTimer: null,
  cmpIdx: 0,
  cam: {
    stream: null, active: false, live: false, inflight: false, timer: null,
    facing: 'environment', devices: [], idx: 0, lastId: null, stable: 0, refsId: null,
    history: [], dataset: null,
  },
  atlas: {
    loaded: false, loading: null, items: [], rawTotal: 0, byId: new Map(), byKbId: new Map(), byName: new Map(),
    q: '', risk: '', onlyConf: false, part: '', view: 'grid', imgMode: 'plate',
  },
};

/* ================================================================ toast */
function toast(msg, type = 'info', ms = 3200) {
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  el.style.setProperty('--toast-ms', `${ms}ms`);
  el.innerHTML = `${icon(type === 'err' ? 'alert' : type === 'ok' ? 'check' : 'info')}<span>${esc(msg)}</span>`;
  $('#toasts').appendChild(el);
  setTimeout(() => { el.classList.add('out'); setTimeout(() => el.remove(), 300); }, ms);
}

/* ======================================================= sliding pills */
function placeSlidingPill(container, activeSel, { pillCls = 'seg-pill', hasCls = 'has-pill', axis = 'x', instant = false } = {}) {
  if (!container) return;
  let pill = container.querySelector(`:scope > .${pillCls}`);
  if (!pill) {
    pill = document.createElement('span');
    pill.className = `${pillCls} no-anim`;
    pill.setAttribute('aria-hidden', 'true');
    container.prepend(pill);
    container.classList.add(hasCls);
    instant = true;
  }
  const active = container.querySelector(activeSel);
  if (!active || !active.offsetWidth || !active.offsetHeight) { pill.style.opacity = '0'; return; }
  if (instant) pill.classList.add('no-anim');
  if (axis === 'x') {
    pill.style.width = `${active.offsetWidth}px`;
    pill.style.transform = `translate3d(${active.offsetLeft}px, 0, 0)`;
  } else if (axis === 'y') {
    pill.style.height = `${active.offsetHeight}px`;
    pill.style.transform = `translate3d(0, ${active.offsetTop}px, 0)`;
  } else {
    pill.style.width = `${active.offsetWidth}px`;
    pill.style.height = `${active.offsetHeight}px`;
    pill.style.transform = `translate3d(${active.offsetLeft - 6}px, ${active.offsetTop}px, 0)`;
  }
  pill.style.opacity = '1';
  if (instant) requestAnimationFrame(() => pill.classList.remove('no-anim'));
}
function syncAtlasSegs(instant = false) {
  placeSlidingPill($('#risk-seg'), 'button[aria-pressed="true"]', { instant });
  placeSlidingPill($('#img-seg'), 'button[aria-pressed="true"]', { instant });
  placeSlidingPill($('#view-seg'), 'button[aria-pressed="true"]', { instant });
}

/* ================================================================ theme */
function applyThemeIcon() {
  const dark = document.documentElement.getAttribute('data-theme') === 'dark';
  $('#theme-btn use').setAttribute('href', dark ? '#i-sun' : '#i-moon');
}
$('#theme-btn').addEventListener('click', (e) => {
  const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
  const apply = () => {
    document.documentElement.setAttribute('data-theme', next);
    try { localStorage.setItem('herbid.theme', next); } catch (_) {}
    applyThemeIcon();
  };
  // 从按钮处以圆形墨晕扩散切换明暗
  if (!document.startViewTransition || matchMedia('(prefers-reduced-motion: reduce)').matches) { apply(); return; }
  const r = e.currentTarget.getBoundingClientRect();
  const x = r.left + r.width / 2, y = r.top + r.height / 2;
  const R = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
  document.documentElement.style.setProperty('--vt-x', `${x}px`);
  const vt = document.startViewTransition(apply);
  vt.ready.then(() => {
    document.documentElement.animate(
      { clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${R}px at ${x}px ${y}px)`] },
      { duration: 620, easing: 'cubic-bezier(.2,.8,.2,1)', pseudoElement: '::view-transition-new(root)' },
    );
  }).catch(() => {});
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
  if (route === 'atlas') ensureAtlas().then(() => { renderAtlas(); requestAnimationFrame(() => syncAtlasSegs(true)); }).catch(() => {});
  window.scrollTo(0, 0);
}
function routeFromHash() { return (location.hash.match(/^#\/(\w+)/) || [])[1] || 'identify'; }
$$('.nav-seg button').forEach((b) => b.addEventListener('click', () => { location.hash = `#/${b.dataset.route}`; }));
window.addEventListener('hashchange', () => setRoute(routeFromHash()));
window.addEventListener('resize', debounce(() => {
  placeNavPill();
  if (S.route === 'atlas') { syncAtlasSegs(true); placeSlidingPill($('#parts'), '.part-btn[aria-pressed="true"]', { pillCls: 'part-pill', axis: 'xy', instant: true }); }
  if (S.cands.length) placeSlidingPill($('#cand-list'), '.cand.sel', { pillCls: 'cand-slider', hasCls: 'has-slider', axis: 'y', instant: true });
}, 80));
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
    $('#chip-kb-text').textContent = `药材 ${s.total_herbs ?? '—'} 味`;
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
$('#chip-kb').addEventListener('click', () => { location.hash = '#/atlas'; });
const stage = $('#stage');
const preview = $('#preview');
const loupe = $('#loupe');
const LOUPE_R = 68;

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
  // 尺寸与体积角标
  const meta = $('#photo-meta');
  const kb = Math.round((dataUrl.length - dataUrl.indexOf(',') - 1) * 0.75 / 1024);
  const probe = new Image();
  probe.onload = () => {
    if (S.image !== dataUrl) return;
    meta.textContent = `${probe.naturalWidth} × ${probe.naturalHeight} · ${kb >= 1024 ? (kb / 1024).toFixed(1) + ' MB' : kb + ' KB'}`;
    meta.classList.remove('hidden');
  };
  probe.src = dataUrl;
}
function clearImage() {
  S.image = null;
  preview.removeAttribute('src');
  hideLoupe();
  $('#photo').classList.add('hidden');
  $('#photo-meta').classList.add('hidden');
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

// loupe — GPU 平滑插值跟随 + 滚轮无级调节放大倍率（1.6× ~ 5.0×）
const loupeState = { open: false, raf: 0, tx: 0, ty: 0, cx: 0, cy: 0, bx: 0, by: 0, bw: 0, bh: 0 };
function hideLoupe() {
  loupeState.open = false;
  cancelAnimationFrame(loupeState.raf);
  loupeState.raf = 0;
  loupe.classList.remove('is-open', 'is-moving');
}
function tickLoupe() {
  if (!loupeState.open) { loupeState.raf = 0; return; }
  loupeState.cx += (loupeState.tx - loupeState.cx) * 0.36;
  loupeState.cy += (loupeState.ty - loupeState.cy) * 0.36;
  loupe.style.setProperty('--lx', `${loupeState.cx.toFixed(1)}px`);
  loupe.style.setProperty('--ly', `${loupeState.cy.toFixed(1)}px`);
  loupe.style.backgroundSize = `${loupeState.bw}px ${loupeState.bh}px`;
  loupe.style.backgroundPosition = `${loupeState.bx}px ${loupeState.by}px`;
  if (Math.hypot(loupeState.tx - loupeState.cx, loupeState.ty - loupeState.cy) > 0.35) {
    loupeState.raf = requestAnimationFrame(tickLoupe);
  } else {
    loupeState.cx = loupeState.tx; loupeState.cy = loupeState.ty;
    loupe.style.setProperty('--lx', `${loupeState.cx.toFixed(1)}px`);
    loupe.style.setProperty('--ly', `${loupeState.cy.toFixed(1)}px`);
    loupeState.raf = 0;
  }
}
function updateLoupe(e) {
  if (!S.loupe || !S.image || S.cam.active || !e) { hideLoupe(); return; }
  const r = preview.getBoundingClientRect();
  const x = e.clientX - r.left, y = e.clientY - r.top;
  if (x < 0 || y < 0 || x > r.width || y > r.height) { hideLoupe(); return; }
  const sr = stage.getBoundingClientRect();
  const z = S.loupeZoom;
  const nx = e.clientX - sr.left - LOUPE_R;
  const ny = e.clientY - sr.top - LOUPE_R;
  loupeState.tx = nx; loupeState.ty = ny;
  loupeState.bw = r.width * z; loupeState.bh = r.height * z;
  loupeState.bx = -(x * z - LOUPE_R); loupeState.by = -(y * z - LOUPE_R);
  $('#loupe-zoom').textContent = `${z.toFixed(1)}×`;
  if (!loupeState.open) {
    loupeState.open = true;
    loupeState.cx = nx; loupeState.cy = ny;
    loupe.style.setProperty('--lx', `${nx.toFixed(1)}px`);
    loupe.style.setProperty('--ly', `${ny.toFixed(1)}px`);
    loupe.style.backgroundSize = `${loupeState.bw}px ${loupeState.bh}px`;
    loupe.style.backgroundPosition = `${loupeState.bx}px ${loupeState.by}px`;
    loupe.classList.remove('is-moving');
    void loupe.offsetWidth;
    loupe.classList.add('is-open');
    setTimeout(() => { if (loupeState.open) loupe.classList.add('is-moving'); }, 220);
  } else if (!loupeState.raf) {
    loupeState.raf = requestAnimationFrame(tickLoupe);
  }
}
$('#btn-loupe').addEventListener('click', (e) => {
  S.loupe = !S.loupe;
  e.currentTarget.classList.toggle('is-on', S.loupe);
  e.currentTarget.setAttribute('aria-pressed', String(S.loupe));
  if (!S.loupe) hideLoupe();
});
stage.addEventListener('mousemove', (e) => updateLoupe(e));
stage.addEventListener('wheel', (e) => {
  if (!S.loupe || !S.image || S.cam.active || !loupeState.open) return;
  e.preventDefault();
  S.loupeZoom = Math.max(1.6, Math.min(5.0, +(S.loupeZoom + (e.deltaY < 0 ? 0.4 : -0.4)).toFixed(1)));
  updateLoupe(e);
  const zb = $('#loupe-zoom');
  zb.classList.remove('bump'); void zb.offsetWidth; zb.classList.add('bump');
  clearTimeout(zb._t); zb._t = setTimeout(() => zb.classList.remove('bump'), 200);
}, { passive: false });
stage.addEventListener('mouseleave', hideLoupe);

// rotate — 真实旋转像素，送检图像与预览一致
$('#btn-rotate').addEventListener('click', (e) => {
  if (!S.image) return;
  const b = e.currentTarget;
  b.classList.remove('spinning'); void b.offsetWidth; b.classList.add('spinning');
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
function resetRail() { ['l2', 'triage', 'vlm', 'l4'].forEach((k) => setStep(k, '')); }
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
  renderRecent();
}
function prepareResult() {
  const wasHidden = $('#result').classList.contains('hidden');
  $('#result-empty').classList.add('hidden');
  $('#result').classList.remove('hidden');
  if (wasHidden) {
    const res = $('#result');
    res.classList.remove('entering'); void res.offsetWidth; res.classList.add('entering');
    clearTimeout(res._et); res._et = setTimeout(() => res.classList.remove('entering'), 800);
  }
  S.cands = []; S.sel = 0; S.visionRank = {}; S.last = null; S.refs = [];
  S.evKey = null; S.verdictName = null; S.barWidths.clear(); S.vlmCalled = false; S.vlmTraitVals = new Set();

  $('#verdict-kicker').textContent = '正在执行鉴别';
  $('#verdict-actions').classList.add('hidden');
  $('#verdict-name').innerHTML = '<span class="skel" style="display:inline-block;width:180px;height:48px;vertical-align:middle"></span>';
  $('#verdict-meta').innerHTML = '';
  $('#verdict').dataset.mark = '';
  $('#verdict').dataset.state = '';
  setRing(0, '综合得分', '');
  setStamp(null);
  $('#reason').classList.add('hidden');
  $('#cand-title').textContent = '视觉候选';
  $('#cand-list').innerHTML = Array.from({ length: 5 }, () => '<div class="skel" style="height:50px;border-radius:12px;margin-bottom:4px"></div>').join('');
  $('#evidence').innerHTML = '<div class="skel" style="height:34px;width:60%;margin-bottom:18px"></div>' +
    Array.from({ length: 4 }, () => '<div class="skel" style="height:22px;margin-bottom:16px"></div>').join('');
  $('#refs-card').classList.add('hidden');
  $('#traits-card').classList.add('hidden');
  $('#kb-card').classList.add('hidden');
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
function setStamp(stateKey, reasonRaw = '') {
  const el = $('#stamp');
  const icoOk = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><path class="vp-draw" d="M20 6 9 17l-5-5"/></svg>';
  const icoWarn = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round"><path class="vp-draw" d="M12 6.5v7"/><circle cx="12" cy="17.5" r="1.2" fill="currentColor" stroke="none"/></svg>';
  const icoSpin = '<span class="vp-spin" aria-hidden="true"></span>';
  if (!stateKey) {
    el.className = 'verdict-pill pending';
    el.innerHTML = `<span class="vp-ico">${icoSpin}</span><span class="vp-text">正在核验</span>`;
    el.dataset.k = ''; $('#verdict').dataset.state = '';
    return;
  }
  if (stateKey === 'VISION') {
    el.className = 'verdict-pill pending';
    el.innerHTML = `<span class="vp-ico">${icoSpin}</span><span class="vp-text">视觉初判</span>`;
    el.dataset.k = 'VISION'; $('#verdict').dataset.state = '';
    return;
  }
  const d = DECISION[stateKey] || { stamp: stateKey, cls: 'info' };
  const isToxicBlock = stateKey === 'REJECT_TO_PHARMACIST' && /^TOXIC_HARD_BLOCK/.test(String(reasonRaw || ''));
  const txt = isToxicBlock ? '毒性复核' : (d.text || d.stamp);
  const stampId = `${stateKey}:${txt}`;
  const changed = el.dataset.k !== stampId;
  el.dataset.k = stampId;
  el.className = `verdict-pill ${d.cls}`;
  el.innerHTML = `<span class="vp-ico">${d.cls === 'ok' ? icoOk : icoWarn}</span><span class="vp-text">${esc(txt)}</span>`;
  el.title = isToxicBlock ? '法定毒性饮片 · 强制复核' : txt;
  $('#verdict').dataset.state = d.cls || '';
  if (changed && !S.cam.active) {
    void el.offsetWidth; el.classList.add('pop');
  }
}
function riskOf(id, fallback) {
  if (fallback) return fallback;
  const h = S.atlas.byKbId.get(id);
  return h?.specs?.find((sp) => sp.herb_id === id || sp.legacy_ids?.includes(id))?.risk_level ?? h?.risk_level ?? null;
}
function riskBadge(level) {
  const r = RISK[level];
  return r ? `<span class="badge ${r.cls}"><span class="dot"></span>${r.label}</span>` : '';
}
function formBadge(formType) {
  const f = FORM_META[formType];
  return f ? `<span class="badge ${f.cls}">${f.label}</span>` : '';
}

function renderVerdict({ kicker, name, id, part, risk, score, scoreLabel, decision, latency, lead, reasonRaw }) {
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
  const toxNote = id ? S.atlas.byKbId.get(id)?.toxicity_note : '';
  if (toxNote) meta.push(`<span class="badge toxic" title="药典毒性标注">${esc(toxNote)}</span>`);
  if (lead != null && isFinite(lead)) meta.push(`<span class="badge" title="首选与次选得分之差">领先次选 <span class="mono">${(lead * 100).toFixed(1)}</span></span>`);
  if (latency) meta.push(`<span class="mono muted" style="font-size:12px">${esc(latency)}</span>`);
  if (id && S.atlas.byKbId.has(id)) meta.push(`<button class="link-btn" data-open-herb="${esc(id)}">药典条目${icon('arrow')}</button>`);
  $('#verdict-meta').innerHTML = meta.join('');
  const cls = decision && DECISION[decision] ? DECISION[decision].cls : '';
  setRing(score, scoreLabel, cls);
  setStamp(decision || 'VISION', reasonRaw);
}
function renderReason(text, decision) {
  const el = $('#reason');
  if (!text) { el.classList.add('hidden'); return; }
  const cls = DECISION[decision]?.cls || '';
  el.className = 'reason ' + (cls === 'info' ? '' : cls);
  $('use', el).setAttribute('href', cls === 'ok' ? '#i-check' : cls ? '#i-alert' : '#i-info');
  const h = humanReason(text);
  $('#reason-text').textContent = h.text;
  $('#reason-code').textContent = h.code;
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
    part: c.part_category && c.part_category !== 'unknown' ? c.part_category : (S.atlas.byKbId.get(c.herb_id)?.part_category || ''),
    score: final ? c.fused_score : c.fused_prob,
    vision: final ? c.vision_prob : c.classifier_prob,
    retrieval: c.retrieval_prob || 0,
    traits, knowledge, neutral,
    diffBonus: eb && eb.differential_bonus != null ? Number(eb.differential_bonus) : 0,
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

  const top1Kb = S.cands[0] ? (S.atlas.byKbId.get(S.cands[0].id) || S.atlas.byName.get(S.cands[0].name)) : null;
  const top1Conf = new Set(top1Kb?.confusable_with || []);
  box.innerHTML = S.cands.map((c, i) => {
    let dl = '';
    if (mode === 'final') {
      const old = S.visionRank[c.id];
      if (old && old > i + 1) dl = `<span class="dl up">↑${old - i - 1}</span>`;
      else if (old && old < i + 1) dl = `<span class="dl down">↓${i + 1 - old}</span>`;
      else if (!old && Object.keys(S.visionRank).length) dl = '<span class="dl up">新</span>';
    }
    const cKb = S.atlas.byKbId.get(c.id) || S.atlas.byName.get(c.name);
    const isConfPair = i > 0 && (
      top1Conf.has(c.name) ||
      (cKb && top1Kb && (top1Conf.has(cKb.name_zh) || (cKb.confusable_with || []).includes(top1Kb.name_zh)))
    );
    const w0 = prevW.has(c.id) ? prevW.get(c.id) : 0;
    return `<button class="cand${i === S.sel ? ' sel' : ''}${clamp01(c.score) < 0.01 ? ' faint' : ''}" data-id="${esc(c.id)}" data-idx="${i}" role="option" aria-selected="${i === S.sel}">
      <span class="rk">${i + 1}</span>
      <span style="min-width:0">
        <span class="nm"><span>${esc(c.name)}</span>${c.risk === 'TOXIC' ? '<span class="tox" title="法定毒性"></span>' : ''}${isConfPair ? '<span class="conf-tag" title="与首选互为药典易混品种">易混</span>' : ''}</span>
        <span class="bar"><i style="width:${w0}%"></i></span>
      </span>
      <span class="sc">${pctS(c.score)}%</span>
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
  requestAnimationFrame(() => placeSlidingPill(box, '.cand.sel', { pillCls: 'cand-slider', hasCls: 'has-slider', axis: 'y', instant: true }));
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
  placeSlidingPill($('#cand-list'), '.cand.sel', { pillCls: 'cand-slider', hasCls: 'has-slider', axis: 'y' });
  renderEvidence(i);
}

function meter(cls, label, v, pendingText) {
  const has = v !== null && v !== undefined;
  const w = has ? (clamp01(v) * 100).toFixed(1) : 0;
  return `<div class="meter ${cls}">
    <div class="meter-top"><span>${label}</span>${has ? `<b>${pctS(v)}%</b>` : `<span class="pend">${pendingText}</span>`}</div>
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
  else if (c.diffBonus > 0) note = `<div class="ev-note ok">药典性状一致，且 Top-2 三联图视觉对照倾向该候选（加权 +${(c.diffBonus * 100).toFixed(1)}%）。</div>`;
  else note = `<div class="ev-note ok">药典性状核验一致，未见明显外观冲突。</div>`;

  box.innerHTML = `
    <div class="ev-head">
      <div style="min-width:0">
        <div class="eyebrow">第 ${i + 1} 候选 · 证据拆解</div>
        <div class="ev-name">${esc(c.name)}</div>
        <div class="ev-sub"><span class="code">${esc(c.id)}</span>${c.part ? `<span class="badge">${esc(c.part)}</span>` : ''}${riskBadge(c.risk)}</div>
      </div>
      <div class="ev-total"><b>${pctS(c.score)}<small style="font-size:14px;opacity:.6">%</small></b><span>${final ? '融合得分' : '视觉得分'}</span></div>
    </div>
    <div class="meters">
      ${meter('m-vis', '视觉分类', c.vision)}
      ${meter('m-ret', '图库检索', c.retrieval)}
      ${meter('m-tr', '性状匹配', tv, traitsPend)}
      ${meter('m-kb', '药典一致', kv, traitsPend)}
    </div>
    ${note}
    ${S.atlas.byKbId.has(c.id) ? `<div class="ev-foot"><button class="link-btn" data-open-herb="${esc(c.id)}">在药典图录中查看${icon('arrow')}</button></div>` : ''}`;

  const bars = $$('.meter .bar i', box);
  if (animate) {
    box.classList.remove('ev-swap'); void box.offsetWidth; box.classList.add('ev-swap');
    const scoreEl = $('.ev-total b', box);
    if (scoreEl && clamp01(c.score) >= 0.001) { scoreEl.dataset.v = '0'; countUp(scoreEl, clamp01(c.score) * 100); }
    requestAnimationFrame(() => requestAnimationFrame(() => bars.forEach((b) => { b.style.width = b.dataset.w + '%'; })));
  } else {
    bars.forEach((b) => { b.style.transition = 'none'; b.style.width = b.dataset.w + '%'; });
  }
  renderKbQuick(c);
}

/* 随选中候选实时联动的药典性状速查卡 */
function renderKbQuick(c) {
  const card = $('#kb-card');
  const it = c && (S.atlas.byKbId.get(c.id) || S.atlas.byName.get(c.name));
  if (!it) { card.classList.add('hidden'); syncExtras(); return; }
  const at = it.atlas || null;
  const sec = at?.sections || {};
  const decImg = at?.decoction_img || null;
  const plateImg = at?.plate_img || null;
  const plateCaption = at?.provenance?.label || (at?.plate_pending ? '来源图 · 出处待核' : '药材来源图');
  const primaryImg = decImg || plateImg;
  const hasBoth = !!(decImg && plateImg);
  const top5Names = new Set(S.cands.map((x) => x.name));
  const current = it.specs?.find((sp) => sp.herb_id === c.id) || it;
  const traits = PREVIEW_TRAITS.flatMap((k) => {
    const v = current.traits?.[k];
    return Array.isArray(v) ? v : (v && v !== 'unknown' ? [v] : []);
  }).slice(0, 7);
  const conf = (it.confusable_with || []).slice(0, 6).map((n) => {
    const target = S.atlas.byName.get(n);
    const inTop5 = top5Names.has(n);
    return `<button type="button" class="${inTop5 ? 'in-top5' : ''}" ${target ? `data-open-herb="${esc(target.herb_id)}"` : 'disabled'} title="${inTop5 ? '此易混品种出现在当前前五候选中' : '点击查阅药典条目'}">${esc(n)}</button>`;
  }).join('');
  const volTxt = at?.provenance?.diagram ? '性状示意图 · 非实拍' : at?.vol ? `药典彩鉴 · ${VOL_ZH[at.vol] || `卷${at.vol}`}` : (at?.provenance?.status || '药材知识库');

  card.classList.remove('hidden');
  card.innerHTML = `
    <div class="panel-title">
      <h3>药典性状速查 · ${esc(current.name_zh)}</h3>
      <button type="button" class="link-btn" data-open-herb="${esc(current.herb_id)}">${esc(volTxt)}${icon('arrow')}</button>
    </div>
    <div class="kb-mini">
      <div class="kb-mini-media">
        ${primaryImg
          ? `<div class="kb-mini-img" id="kb-mini-img" title="点击高清放大"><img src="${esc(primaryImg)}" alt="${esc(plateCaption)}" /></div>`
          : `<div class="kb-mini-img" style="cursor:default"><span class="serif muted" style="font-size:34px;opacity:.3">${esc(it.name_zh.charAt(0))}</span></div>`}
        ${hasBoth ? `<div class="kb-mini-tabs" id="kb-mini-tabs">
          <button type="button" class="on" data-src="${esc(decImg)}" data-lbl="饮片标准图">饮片</button>
          <button type="button" data-src="${esc(plateImg)}" data-lbl="${esc(plateCaption)}">来源</button>
        </div>` : ''}
      </div>
      <div class="kb-mini-body">
        ${at?.match_mode === 'supplement' ? `<div class="kb-mini-dim">${esc(plateCaption)} · 仅供展示</div>` : ''}
        ${sec.nature_flavor ? `<div class="kb-mini-nature">${esc(sec.nature_flavor)}</div>` : ''}
        ${(it.medicinal_part || it.dimensions_text) ? `<div class="kb-mini-dim">${it.medicinal_part ? `<b>药用部位</b> ${esc(it.medicinal_part)}` : ''}${it.medicinal_part && it.dimensions_text ? '　' : ''}${it.dimensions_text ? `<b>尺度</b> ${esc(it.dimensions_text)}` : ''}</div>` : ''}
        ${traits.length ? `<div class="kb-mini-traits">${traits.map((t) => `<span class="${S.vlmTraitVals.has(String(t)) ? 'hit' : ''}">${esc(t)}</span>`).join('')}</div>` : ''}
        ${conf ? `<div class="kb-mini-conf"><span>易混对照</span>${conf}</div>` : ''}
      </div>
    </div>`;

  let curLbl = decImg ? '饮片标准图' : plateCaption;
  $('#kb-mini-img', card)?.addEventListener('click', () => {
    const src = $('#kb-mini-img img', card)?.src;
    if (src) openLightbox(src, `${it.name_zh} · ${curLbl}`);
  });
  $$('#kb-mini-tabs button', card).forEach((btn) => {
    btn.addEventListener('click', () => {
      $$('#kb-mini-tabs button', card).forEach((x) => x.classList.remove('on'));
      btn.classList.add('on');
      const img = $('#kb-mini-img img', card);
      if (img) img.src = btn.dataset.src;
      curLbl = btn.dataset.lbl;
    });
  });
  syncExtras();
}

function renderRefs(refs) {
  S.refs = (refs || []).filter(Boolean);
  const card = $('#refs-card');
  if (!S.refs.length) { card.classList.add('hidden'); syncExtras(); return; }
  card.classList.remove('hidden');
  $('#refs').innerHTML = S.refs.map((r, i) => `
    <button class="ref" data-idx="${i}" title="与「${esc(r.label)}」并排比对">
      <div class="img">${r.thumbnail ? `<img src="${r.thumbnail}" alt="${esc(r.label)}" loading="lazy" />` : '<span class="noimg">无图</span>'}<span class="rank">${i + 1}</span><span class="sim">${pct(r.similarity)}%</span></div>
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
  S.vlmTraitVals = new Set(Object.values(merged).flat().filter((v) => v && v !== 'unknown').map(String));
  const rows = Object.entries(merged)
    .filter(([, v]) => v !== null && v !== undefined && v !== 'unknown' && !(Array.isArray(v) && !v.length))
    .sort((a, b) => (TRAIT_ORDER.indexOf(a[0]) + 99) % 99 - (TRAIT_ORDER.indexOf(b[0]) + 99) % 99);
  const dc = payload?.differential_comparison;
  const extraRows = [];
  if (dc && typeof dc === 'object') {
    const closerMap = { A: '更接近参考图 A（首选）', B: '更接近参考图 B（次选）', UNCERTAIN: '暂难区分（保守）' };
    if (dc.closer_reference) {
      extraRows.push(['三联图对照', closerMap[dc.closer_reference] || String(dc.closer_reference)]);
    }
    if (Array.isArray(dc.key_diff_observations) && dc.key_diff_observations.length) {
      extraRows.push(['关键差异观察', dc.key_diff_observations.join('；')]);
    }
    if (dc.visual_rationale) {
      extraRows.push(['视觉对照说明', String(dc.visual_rationale)]);
    }
  }
  if (!rows.length && !extraRows.length) { card.classList.add('hidden'); syncExtras(); return; }
  card.classList.remove('hidden');
  $('#traits').innerHTML = [
    ...extraRows.map(([k, v]) => `<div class="trait-row"><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`),
    ...rows.map(([k, v]) => `<div class="trait-row"><dt>${esc(TRAIT_LABELS[k] || k)}</dt><dd>${esc(fmtTraitVal(v))}</dd></div>`),
  ].join('');
  if (S.cands[S.sel]) renderKbQuick(S.cands[S.sel]);
  syncExtras();
}
function syncExtras() {
  const visible = ['#refs-card', '#traits-card', '#kb-card'].filter((s) => !$(s).classList.contains('hidden')).length;
  $('#extras').classList.toggle('single', visible === 1);
  $('#extras').classList.toggle('triple', visible >= 3);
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
  setStep('l2', 'running');
  setRouteTag('正在执行审方流程', 'on');

  const body = {
    image_b64: S.image,
    filename: S.filename,
    dataset: $('#dataset').value,
    use_vlm: !$('#use-vlm').disabled && $('#use-vlm').checked,
    force_vlm: !$('#force-vlm').disabled && $('#force-vlm').checked,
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
      for (const line of lines) if (line.trim()) handleEvent(JSON.parse(line));
    }
    if (buf.trim()) handleEvent(JSON.parse(buf));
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

function handleEvent(ev) {
  switch (ev.event) {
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
          part: S.atlas.byKbId.get(top.herb_id)?.part_category, risk: riskOf(top.herb_id),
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
        const li = addLog('导诊分流', `进入慢通道：${esc(ev.reason)}。正在调用多模态模型执行客观性状与 Top-2 对照核验…`, '0.0 s');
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
        const dc = ev.extracted_traits?.differential_comparison;
        if (ev.mode === 'differential_triptych' && dc) {
          const closerLabel = { A: '参考图 A（首选）', B: '参考图 B（次选）', UNCERTAIN: '暂难区分' }[dc.closer_reference] || String(dc.closer_reference || '—');
          const rat = dc.visual_rationale ? ` — ${esc(dc.visual_rationale)}` : '';
          addLog('三联图核验', `已完成 Top-2 匿名对照核验（倾向：${esc(closerLabel)}）${rat}`, fmtMs(ev.ms));
        } else {
          addLog('性状核验', '已完成客观可见性状的结构化记录（不作药名猜测）', fmtMs(ev.ms));
        }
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
        st.className = 'verdict-pill stop';
        st.innerHTML = `<span class="vp-ico">${icon('alert')}</span><span class="vp-text">流程中断</span>`;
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

  setStep('l4', 'done', fmtMs(ev.total_latency_ms));
  const rText = routeText(ev.route, S.vlmCalled);
  setRouteTag(rText, d.cls === 'ok' ? 'on' : d.cls === 'stop' ? 'err' : '');
  addLog('药典裁决', `结论「${esc(d.text)}」— ${esc(humanReason(ev.reason, S.vlmCalled).text)}`, fmtMs(ev.total_latency_ms));
  $('#log-total').textContent = `总计 ${fmtMs(ev.total_latency_ms)}`;

  const top = ev.candidates?.[0];
  if (!top) {
    S.verdictName = null;
    renderVerdict({
      kicker: '裁决结果', name: '无推荐结果',
      score: 0, scoreLabel: '综合得分', decision: ev.decision_state, latency: `总计 ${fmtMs(ev.total_latency_ms)}`,
      reasonRaw: ev.reason,
    });
    renderCandidates([], 'final');
  } else {
    const nc = normCand(top, 'final');
    const second = ev.candidates?.[1];
    renderVerdict({
      kicker: `${rText} · 首选`, name: nc.name, id: nc.id, part: nc.part, risk: nc.risk,
      score: nc.score, scoreLabel: '融合得分', decision: ev.decision_state,
      latency: `视觉 ${fmtMs(ev.vision_latency_ms)} · 总计 ${fmtMs(ev.total_latency_ms)}`,
      lead: second ? Number(top.fused_score || 0) - Number(second.fused_score || 0) : null,
      reasonRaw: ev.reason,
    });
    $('#verdict-actions').classList.remove('hidden');
    S.sel = 0;
    renderCandidates(ev.candidates, 'final');
    pushRecent(nc, ev);
  }
  renderReason(ev.reason, ev.decision_state);
  if (ev.nearest_references && !S.refs.length) renderRefs(ev.nearest_references);
  if (top) $('#feedback').classList.remove('hidden');
}

/* 复制核验摘要 / 打印审方核验单 */
function flashCopied(btn, doneLabel) {
  if (!btn) return;
  if (!btn._origHtml) btn._origHtml = btn.innerHTML;
  btn.classList.add('copied');
  btn.innerHTML = doneLabel ? `${icon('check')}<span>${doneLabel}</span>` : icon('check');
  clearTimeout(btn._ct);
  btn._ct = setTimeout(() => { btn.classList.remove('copied'); btn.innerHTML = btn._origHtml; }, 1600);
}
function copyText(text, okMsg = '已复制到剪贴板', btn = null, doneLabel = '') {
  const done = () => { toast(okMsg, 'ok', 1800); flashCopied(btn, doneLabel); };
  if (navigator.clipboard?.writeText) {
    navigator.clipboard.writeText(text).then(done).catch(() => fallbackCopy(text, okMsg, btn, doneLabel));
  } else fallbackCopy(text, okMsg, btn, doneLabel);
}
function fallbackCopy(text, okMsg, btn = null, doneLabel = '') {
  const ta = document.createElement('textarea');
  ta.value = text; ta.style.cssText = 'position:fixed;opacity:0';
  document.body.appendChild(ta); ta.select();
  try { document.execCommand('copy'); toast(okMsg, 'ok', 1800); flashCopied(btn, doneLabel); } catch (_) { toast('复制失败，请手动选取', 'err'); }
  ta.remove();
}
$('#btn-copy-verdict').addEventListener('click', (e) => {
  const ev = S.last; const top = S.cands[0];
  if (!ev || !top) return;
  const d = DECISION[ev.decision_state]?.text || ev.decision_state;
  const lines = [
    `【本草验真 · 中药饮片辅助鉴别报告】`,
    `首选品名：${top.name}（${top.id}）`,
    `综合得分：${pctS(top.score)}%  |  裁决建议：${d}`,
    `风险等级：${RISK[top.risk]?.label || '常规'}  |  鉴别路径：${routeText(ev.route, S.vlmCalled)}`,
    `裁决依据：${humanReason(ev.reason, S.vlmCalled).text}`,
    `候选排序：${S.cands.map((c, i) => `${i + 1}. ${c.name}(${pctS(c.score)}%)`).join('  ')}`,
    `耗时统计：视觉 ${fmtMs(ev.vision_latency_ms)} / 总计 ${fmtMs(ev.total_latency_ms)}  |  文件：${S.filename}`,
  ];
  copyText(lines.join('\n'), '已复制鉴别结论摘要', e.currentTarget, '已复制');
});
$('#btn-print-verdict').addEventListener('click', () => window.print());

/* ============================================================ recent */
const RECENT_KEY = 'herbid.recent.v1';
function loadRecent() { try { return JSON.parse(localStorage.getItem(RECENT_KEY) || '[]'); } catch (_) { return []; } }
function saveRecent(list) {
  // 遇到配额不足时逐条丢弃最旧记录
  while (list.length) {
    try { localStorage.setItem(RECENT_KEY, JSON.stringify(list)); return; } catch (_) { list.pop(); }
  }
  try { localStorage.removeItem(RECENT_KEY); } catch (_) {}
}
function downscale(dataUrl, maxSide = 512, q = 0.82) {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const s = Math.min(1, maxSide / Math.max(img.naturalWidth, img.naturalHeight));
      const c = document.createElement('canvas');
      c.width = Math.max(1, Math.round(img.naturalWidth * s));
      c.height = Math.max(1, Math.round(img.naturalHeight * s));
      c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
      resolve(c.toDataURL('image/jpeg', q));
    };
    img.onerror = () => resolve(null);
    img.src = dataUrl;
  });
}
async function pushRecent(nc, ev) {
  if (!S.image) return;
  const img = await downscale(S.image);
  if (!img) return;
  const list = loadRecent().filter((r) => r.img !== img);
  list.unshift({
    t: Date.now(), name: nc.name, id: nc.id, score: nc.score, risk: nc.risk || null,
    decision: ev.decision_state, file: S.filename, img,
  });
  saveRecent(list.slice(0, 8));
}
function timeAgo(t) {
  const s = Math.max(0, (Date.now() - t) / 1000);
  if (s < 60) return '刚刚';
  if (s < 3600) return `${Math.floor(s / 60)} 分钟前`;
  if (s < 86400) return `${Math.floor(s / 3600)} 小时前`;
  const d = new Date(t);
  return `${d.getMonth() + 1}/${d.getDate()}`;
}
function renderRecent() {
  const list = loadRecent();
  const box = $('#recent');
  if (!list.length) { box.classList.add('hidden'); return; }
  box.classList.remove('hidden');
  $('#recent-list').innerHTML = list.map((r, i) => {
    const cls = DECISION[r.decision]?.cls;
    const dot = cls === 'ok' ? 'on' : cls === 'stop' ? 'err' : '';
    return `<button class="rec-item" data-rec="${i}" style="animation-delay:${i * 40}ms" title="重新载入并鉴别 · ${esc(r.file || '')}">
      <img src="${r.img}" alt="" loading="lazy" />
      <span style="min-width:0">
        <span class="nm"><span class="dot ${dot}"></span>${esc(r.name)}</span>
        <span class="mt">${pctS(r.score)}% · ${timeAgo(r.t)}</span>
      </span>
    </button>`;
  }).join('');
}
$('#recent-list').addEventListener('click', (e) => {
  const b = e.target.closest('.rec-item'); if (!b) return;
  const r = loadRecent()[+b.dataset.rec]; if (!r) return;
  if (S.cam.active) stopCamera(false);
  setImage(r.img, r.file || 'history.jpg');
  runIdentify();
});
$('#recent-clear').addEventListener('click', () => {
  try { localStorage.removeItem(RECENT_KEY); } catch (_) {}
  renderRecent();
  toast('已清空本地鉴别记录', 'ok', 1600);
});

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
        corrected_herb_id: name ? (S.atlas.byName.get(name)?.linked_herbs?.find((h) => h.name_zh === name)?.herb_id || S.atlas.byName.get(name)?.herb_id || '') : '',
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
function buildCompareItems() {
  const items = S.refs.map((r) => ({
    label: r.label,
    navLabel: `${esc(r.label)} · <span class="mono">${pct(r.similarity)}%</span>`,
    sub: `相似度 ${pct(r.similarity)}%`,
    src: r.thumbnail || '',
    herbName: r.label,
    isPlate: false,
  }));
  const cur = S.cands[S.sel] || S.cands[0];
  const kb = cur && (S.atlas.byKbId.get(cur.id) || S.atlas.byName.get(cur.name));
  const stdSrc = kb?.atlas?.decoction_img || (kb?.atlas?.provenance?.label ? null : kb?.atlas?.plate_img);
  if (stdSrc) {
    const kind = kb.atlas.decoction_img ? '药典饮片图' : '药典来源图';
    items.push({
      label: `${kb.name_zh}（${kind}）`,
      navLabel: `${esc(kb.name_zh)} · ${kind}`,
      sub: kb.atlas.vol ? `《中国药典彩色图鉴》${VOL_ZH[kb.atlas.vol] || ''}` : kind,
      src: stdSrc,
      herbName: kb.name_zh,
      isPlate: true,
    });
  }
  return items;
}
function setCompareMode(mode, instant = false) {
  const prev = S.cmpMode;
  S.cmpMode = mode;
  $$('#cmp-mode-seg button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.cmpMode === mode)));
  placeSlidingPill($('#cmp-mode-seg'), 'button[aria-pressed="true"]', { instant });
  $('#cmp-side').classList.toggle('hidden', mode !== 'side');
  $('#cmp-split').classList.toggle('hidden', mode !== 'split');
  // 首次切入卷帘模式时轻柔滑动一次，直观暗示可左右拖拽
  if (mode === 'split' && prev !== 'split') {
    const box = $('#cmp-split');
    box.classList.add('is-intro');
    box.style.setProperty('--pos', '38%');
    requestAnimationFrame(() => requestAnimationFrame(() => { box.style.setProperty('--pos', '50%'); }));
    setTimeout(() => box.classList.remove('is-intro'), 820);
  }
}
function openCompare(idx) {
  S.cmpItems = buildCompareItems();
  if (!S.cmpItems.length) return;
  S.cmpIdx = Math.max(0, Math.min(idx, S.cmpItems.length - 1));
  const qSrc = (S.cam.active && S.liveFrame) || S.image || '';
  $('#cmp-q').src = qSrc;
  $('#cmp-split-q').src = qSrc;
  $('#cmp-nav').innerHTML = S.cmpItems.length > 1 ? S.cmpItems.map((r, i) =>
    `<button class="btn sm${i === S.cmpIdx ? ' on' : ''}" data-idx="${i}">${r.navLabel}</button>`).join('') : '';
  const r = S.cmpItems[S.cmpIdx];
  $('#cmp-r').src = r.src;
  $('#cmp-split-r').src = r.src;
  $('#cmp-r-wrap').classList.toggle('is-plate', !!r.isPlate);
  $('#cmp-split-r-wrap').classList.toggle('is-plate', !!r.isPlate);
  $('#cmp-ref-name').textContent = r.label;
  $('#cmp-ref-sim').textContent = r.sub;
  $('#cmp-split-r-lbl').textContent = r.label;
  $('#cmp-title').textContent = `标本对照 · ${r.label}`;
  setCompareMode(S.cmpMode);

  // 附带药典鉴别要点，方便边比对边核验断面与表面特征
  const kb = S.atlas.byName.get(r.herbName);
  const trBox = $('#cmp-traits');
  if (kb) {
    const keys = ['shape', 'surface_color', 'surface_texture', 'cross_section_pattern', 'special_structures'];
    const chips = keys.flatMap((k) => {
      const v = kb.traits?.[k];
      if (!v || v === 'unknown' || (Array.isArray(v) && !v.length)) return [];
      return [`<span class="chip"><b>${esc(TRAIT_LABELS[k])}</b>${esc(Array.isArray(v) ? v.join('、') : v)}</span>`];
    });
    if (chips.length) {
      trBox.innerHTML = `<span class="eyebrow">核验要点</span>${chips.join('')}`;
      trBox.classList.remove('hidden');
    } else trBox.classList.add('hidden');
  } else trBox.classList.add('hidden');

  const m = $('#cmp-modal');
  m.classList.add('open'); m.setAttribute('aria-hidden', 'false');
  requestAnimationFrame(() => placeSlidingPill($('#cmp-mode-seg'), 'button[aria-pressed="true"]', { instant: true }));
}
function closeCompare() { const m = $('#cmp-modal'); m.classList.remove('open'); m.setAttribute('aria-hidden', 'true'); }
$('#cmp-close').addEventListener('click', closeCompare);
$('#cmp-modal').addEventListener('click', (e) => { if (e.target.id === 'cmp-modal') closeCompare(); });
$('#cmp-nav').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) openCompare(+b.dataset.idx); });
$('#cmp-mode-seg').addEventListener('click', (e) => {
  const b = e.target.closest('button'); if (b) setCompareMode(b.dataset.cmpMode);
});
// 并排核对：双侧悬停同步瞄准点
(() => {
  const pairs = [
    [$('#cmp-q-wrap'), $('#cmp-dot-q'), $('#cmp-r-wrap'), $('#cmp-dot-r')],
    [$('#cmp-r-wrap'), $('#cmp-dot-r'), $('#cmp-q-wrap'), $('#cmp-dot-q')],
  ];
  const hide = () => { $('#cmp-dot-q')?.classList.remove('on'); $('#cmp-dot-r')?.classList.remove('on'); };
  pairs.forEach(([src, srcDot, dst, dstDot]) => {
    src?.addEventListener('mousemove', (e) => {
      const r = src.getBoundingClientRect();
      const u = clamp01((e.clientX - r.left) / r.width);
      const v = clamp01((e.clientY - r.top) / r.height);
      const dr = dst.getBoundingClientRect();
      srcDot.style.transform = `translate3d(${(u * r.width).toFixed(1)}px, ${(v * r.height).toFixed(1)}px, 0)`;
      dstDot.style.transform = `translate3d(${(u * dr.width).toFixed(1)}px, ${(v * dr.height).toFixed(1)}px, 0)`;
      srcDot.classList.add('on'); dstDot.classList.add('on');
    });
    src?.addEventListener('mouseleave', hide);
  });
})();
// 卷帘分割线拖拽与键盘微调
(() => {
  const st = $('#cmp-split-stage');
  const box = $('#cmp-split');
  let dragging = false;
  const setPos = (p) => {
    const v = Math.max(4, Math.min(96, p));
    box.style.setProperty('--pos', `${v.toFixed(1)}%`);
    st.setAttribute('aria-valuenow', String(Math.round(v)));
  };
  const move = (e) => {
    const r = st.getBoundingClientRect();
    setPos(((e.clientX - r.left) / r.width) * 100);
  };
  st.addEventListener('pointerdown', (e) => { dragging = true; box.classList.remove('is-intro'); st.classList.add('is-dragging'); st.setPointerCapture(e.pointerId); move(e); });
  st.addEventListener('pointermove', (e) => { if (dragging) move(e); });
  const end = () => { dragging = false; st.classList.remove('is-dragging'); };
  st.addEventListener('pointerup', end);
  st.addEventListener('pointercancel', end);
  st.addEventListener('keydown', (e) => {
    const cur = parseFloat(box.style.getPropertyValue('--pos')) || 50;
    if (e.key === 'ArrowLeft') { e.preventDefault(); e.stopPropagation(); setPos(cur - 5); }
    else if (e.key === 'ArrowRight') { e.preventDefault(); e.stopPropagation(); setPos(cur + 5); }
  });
})();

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
    hideLoupe();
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
    C.active = true; C.lastId = null; C.stable = 0; C.refsId = null; C.history = []; C.dataset = $('#dataset').value;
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
  C.history = [];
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
        use_vlm: false, force_vlm: false, include_refs: true,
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
function fuseLiveTemporal(cands, dataset) {
  const C = S.cam;
  const curTop = cands?.[0];
  const prevTop = C.history.length ? C.history[C.history.length - 1]?.[0] : null;
  // Reset window immediately on dataset switch or confident herb switch to avoid lag
  if (C.dataset !== dataset || (curTop && prevTop && curTop.herb_id !== prevTop.herb_id && Number(curTop.fused_score || 0) >= 0.85)) {
    C.history = [];
    C.dataset = dataset;
  }
  C.history.push(cands || []);
  if (C.history.length > 3) C.history.shift();
  const n = C.history.length;
  if (n <= 1) return { fused: cands || [], frames: n };

  // Exponentially weighted multi-frame score fusion (snappy 3-frame window)
  const decay = 0.55;
  let wSum = 0;
  const acc = new Map();
  for (let i = 0; i < n; i++) {
    const w = Math.pow(decay, n - 1 - i);
    wSum += w;
    for (const c of C.history[i]) {
      const prev = acc.get(c.herb_id);
      if (!prev) {
        acc.set(c.herb_id, {
          ...c,
          _wScore: w * Number(c.fused_score || 0),
          _wVis: w * Number(c.vision_prob || 0),
          _wRet: w * Number(c.retrieval_prob || 0),
          _latest: i,
        });
      } else {
        prev._wScore += w * Number(c.fused_score || 0);
        prev._wVis += w * Number(c.vision_prob || 0);
        prev._wRet += w * Number(c.retrieval_prob || 0);
        if (i >= prev._latest) {
          prev.evidence_breakdown = c.evidence_breakdown;
          prev.conflicts = c.conflicts;
          prev.risk_level = c.risk_level;
          prev._latest = i;
        }
      }
    }
  }
  const fused = Array.from(acc.values())
    .map((x) => ({
      ...x,
      fused_score: Number((x._wScore / wSum).toFixed(4)),
      vision_prob: Number((x._wVis / wSum).toFixed(4)),
      retrieval_prob: Number((x._wRet / wSum).toFixed(4)),
    }))
    .sort((a, b) => b.fused_score - a.fused_score)
    .slice(0, 5);
  return { fused, frames: n };
}
function renderLive(data, frame) {
  const C = S.cam;
  S.liveFrame = frame;
  S.vlmCalled = false;
  $('#cam-latency').textContent = fmtMs(data.total_latency_ms);
  const { fused: liveCands, frames } = fuseLiveTemporal(data.candidates, data.dataset);
  const top = liveCands[0];
  if (top && top.herb_id === C.lastId) C.stable += 1;
  else { C.lastId = top?.herb_id || null; C.stable = top ? 1 : 0; }
  updateStability(C.stable);
  $('#cam-name').textContent = top ? top.name_zh : '无候选';
  $('#cam-score').textContent = top ? `${pct(top.fused_score)}% · ${C.stable >= 3 ? `多帧锁定(${frames}帧)` : `融合 ${frames} 帧`}` : '';

  setStep('l2', 'done', fmtMs(data.vision_latency_ms));
  setStep('triage', 'done', '实时'); setStep('vlm', 'skip', '免检'); setStep('l4', 'done', fmtMs(data.total_latency_ms));
  if (top) {
    const nc = normCand(top, 'final');
    renderVerdict({
      kicker: `实时摄像头 · 多帧融合(${frames}帧)`, name: nc.name, id: nc.id, part: nc.part, risk: nc.risk,
      score: nc.score, scoreLabel: '融合得分', decision: data.decision_state,
      latency: `视觉 ${fmtMs(data.vision_latency_ms)} · 总计 ${fmtMs(data.total_latency_ms)}`,
    });
  }
  renderReason(data.reason, data.decision_state);
  S.visionRank = {};
  renderCandidates(liveCands, 'final');
  if (data.nearest_references?.length && C.refsId !== top?.herb_id) {
    C.refsId = top?.herb_id || null;
    renderRefs(data.nearest_references);
  }
  $('#log').innerHTML = '';
  addLog('实时鉴别', `多帧时序融合（近 ${frames} 帧）首选「${esc(top?.name_zh || '—')}」，最近邻距离 <span class="mono">${Number(data.min_cosine_dist ?? 0).toFixed(3)}</span>，连续稳定 ${C.stable} 帧。点「抓拍 · 完整核验」可触发四层完整复核。`, fmtMs(data.total_latency_ms));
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
        it._group = it.group_code;
        const specNames = (it.specs || []).map((s) => `${s.name_zh} ${s.processing_method}`);
        const riskKw = RISK[it.risk_level]?.label || '';
        it._hay = [
          it.name_zh, it.herb_id, ...(it.alias_ids || []), ...(it.legacy_ids || []), ...(it.aliases || []),
          it.processing_method, it.processing_summary, it.part_category, it.medicinal_part,
          riskKw, it.toxicity_note, ...specNames,
          at?.latin_name, sec.nature_flavor, sec.functions, sec.source,
          ...traitVals, ...(it.confusable_with || []),
        ].filter(Boolean).join(' ').toLowerCase();
        return it;
      });
      if (typeof GROUPS !== 'undefined') {
        const groups = new Map(A.items.map((it) => [it.group_code, it.group_name]));
        GROUPS.splice(0, GROUPS.length, ...[...groups].sort(([a], [b]) => a.localeCompare(b)));
      }
      A.byId = new Map();
      A.byKbId = new Map();
      A.byName = new Map();
      const dlNames = [];
      A.items.forEach((it) => {
        A.byId.set(it.herb_id, it);
        // 旧服务的 alias_ids 首位是独立的图录编号，可能与其他药的知识库编号重名。
        const ids = it.linked_herbs?.map((h) => h.herb_id) ?? it.alias_ids?.slice(1) ?? [];
        [...ids, ...(it.legacy_ids || [])].forEach((aid) => A.byKbId.set(aid, it));
        A.byName.set(it.name_zh, it);
        dlNames.push(it.name_zh, ...(it.specs || []).map((sp) => sp.name_zh).filter((n) => n !== it.name_zh));
        (it.aliases || []).forEach((an) => { if (!A.byName.has(an)) A.byName.set(an, it); });
      });
      A.loaded = true;
      $('#herb-names').innerHTML = dlNames.map((n) => `<option value="${esc(n)}">`).join('');
      renderStats();
      if (S.cands[S.sel]) renderKbQuick(S.cands[S.sel]);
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
  const plates = A.items.filter((it) => it._thumb).length;
  const both = A.items.filter((it) => it.atlas?.plate_img && it.atlas?.decoction_img).length;
  if (sub) sub.textContent = `${A.items.length} 个主条目 · ${A.rawTotal} 个规格 · ${A.items.filter((it) => it.has_monograph).length} 篇图鉴专论 · ${A.items.filter((it) => it.atlas?.match_mode === 'supplement').length} 条补录 · ${plates} 个条目配图（${both} 个双图）`;
  const n = (lvl) => A.items.filter((it) => it.specs?.some((sp) => sp.risk_level === lvl) ?? it.risk_level === lvl).length;
  const nConf = A.items.filter((it) => (it.confusable_with || []).length > 0).length;
  $('#atlas-stats').innerHTML = `
    <div class="stat"><b>${A.items.length}</b><span>收录品种</span></div>
    <button class="stat jade" data-stat-conf="1" aria-pressed="${A.onlyConf}" title="筛选含药典易混对照的品种"><b>${nConf}</b><span>易混条目</span></button>
    <button class="stat toxic" data-stat-risk="TOXIC" aria-pressed="${A.risk === 'TOXIC'}" title="筛选法定毒性品种"><b>${n('TOXIC')}</b><span>法定毒性</span></button>
    <button class="stat high" data-stat-risk="HIGH" aria-pressed="${A.risk === 'HIGH'}" title="筛选高风险易混品种"><b>${n('HIGH')}</b><span>高风险</span></button>`;
}
function setAtlasRisk(risk) {
  S.atlas.risk = risk;
  $$('#risk-seg button').forEach((x) => x.setAttribute('aria-pressed', String(x.dataset.risk === risk)));
  $$('#atlas-stats [data-stat-risk]').forEach((x) => x.setAttribute('aria-pressed', String(x.dataset.statRisk === risk)));
  placeSlidingPill($('#risk-seg'), 'button[aria-pressed="true"]');
  renderAtlas();
}
$('#atlas-stats').addEventListener('click', (e) => {
  const bc = e.target.closest('[data-stat-conf]');
  if (bc) {
    S.atlas.onlyConf = !S.atlas.onlyConf;
    bc.setAttribute('aria-pressed', String(S.atlas.onlyConf));
    renderAtlas();
    return;
  }
  const b = e.target.closest('[data-stat-risk]'); if (!b) return;
  setAtlasRisk(S.atlas.risk === b.dataset.statRisk ? '' : b.dataset.statRisk);
});
function tokens() { return S.atlas.q.toLowerCase().split(/\s+/).filter(Boolean); }
function hl(text, toks) {
  let out = esc(text);
  if (!toks.length) return out;
  const pattern = toks.map((t) => esc(t).replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|');
  return out.replace(new RegExp(`(${pattern})`, 'gi'), '<mark>$1</mark>');
}
function atlasBaseFilter() {
  const A = S.atlas, toks = tokens();
  return A.items.map((it) => displaySpec(it, A.q, A.risk)).filter((it) =>
    it && (!A.risk || it.risk_level === A.risk) &&
    (!A.onlyConf || (it.confusable_with || []).length > 0) &&
    toks.every((t) => it._hay.includes(t)));
}
function renderParts(base) {
  const A = S.atlas;
  const counts = {};
  base.forEach((it) => { counts[it._group] = (counts[it._group] || 0) + 1; });
  const nav = $('#parts');
  const prevPill = nav.querySelector(':scope > .part-pill');
  const prevTransform = prevPill?.style.transform || '';
  const prevW = prevPill?.style.width || '';
  const prevH = prevPill?.style.height || '';
  nav.innerHTML = `<div class="eyebrow">分类浏览</div>
    <button class="part-btn" data-part="" aria-pressed="${A.part === ''}"><span class="pc">全部</span><span class="n">${base.length}</span></button>` +
    GROUPS.map(([gid, name]) => `<button class="part-btn" data-part="${gid}" aria-pressed="${A.part === gid}" ${counts[gid] ? '' : 'disabled'}>
      <span class="pc">${name}</span><span class="n">${counts[gid] || 0}</span></button>`).join('');
  if (prevTransform) {
    const p = document.createElement('span');
    p.className = 'part-pill'; p.setAttribute('aria-hidden', 'true');
    p.style.transform = prevTransform; p.style.width = prevW; p.style.height = prevH; p.style.opacity = '1';
    nav.prepend(p); nav.classList.add('has-pill');
    requestAnimationFrame(() => placeSlidingPill(nav, '.part-btn[aria-pressed="true"]', { pillCls: 'part-pill', axis: 'xy' }));
  } else {
    requestAnimationFrame(() => placeSlidingPill(nav, '.part-btn[aria-pressed="true"]', { pillCls: 'part-pill', axis: 'xy', instant: true }));
  }
}
function previewTraits(it, toks) {
  const vals = [];
  const t = it.traits || {};
  const all = PREVIEW_TRAITS.flatMap((k) => (Array.isArray(t[k]) ? t[k] : t[k] ? [t[k]] : []));
  if (toks.length) all.filter((v) => toks.some((q) => String(v).toLowerCase().includes(q))).forEach((v) => vals.push(v));
  all.forEach((v) => { if (!vals.includes(v)) vals.push(v); });
  return vals.slice(0, 3);
}
function pickCardThumb(it) {
  const at = it.atlas || null;
  if (S.atlas.imgMode === 'decoction') {
    if (at?.decoction_img) return { src: at.decoction_img, kind: '饮片', fallback: false };
    if (at?.plate_img) return { src: at.plate_img, kind: '来源图', fallback: true };
    return { src: null, kind: '', fallback: false };
  }
  if (at?.plate_img) return { src: at.plate_img, kind: '来源图', fallback: false };
  if (at?.decoction_img) return { src: at.decoction_img, kind: '饮片', fallback: true };
  return { src: null, kind: '', fallback: false };
}
function displaySpec(it, query, risk = '') {
  const id = selectedHerbId(it, query);
  let spec = it.specs?.find((sp) => sp.herb_id === id);
  if (risk && spec && spec.risk_level !== risk) {
    const exact = it.specs.some((sp) => [sp.herb_id, sp.name_zh, ...(sp.legacy_ids || [])]
      .some((v) => v.toLowerCase() === query.trim().toLowerCase()));
    if (exact) return null;
    spec = it.specs.find((sp) => sp.risk_level === risk);
    if (!spec) return null;
  }
  if (!spec || spec.herb_id === it.herb_id) return it;
  return { ...it, ...spec, processing_summary: spec.processing_method };
}
function selectedHerbId(it, query) {
  const q = query.trim().toLowerCase();
  const match = it.specs?.find((sp) => [sp.herb_id, sp.name_zh, ...(sp.legacy_ids || [])]
    .some((v) => v.toLowerCase() === q));
  return match?.herb_id || it.herb_id;
}
function herbCard(it, toks) {
  const riskPin = it.risk_level !== 'NORMAL' ? `<span class="herb-risk-pin">${riskBadge(it.risk_level)}</span>` : '';
  const at = it.atlas || null;
  const pick = pickCardThumb(it);
  const volTag = at?.provenance?.label && pick.src === at.plate_img ? (at.provenance.kind || '基原照') : at?.vol ? (VOL_ZH[at.vol] || `卷${at.vol}`) : '';
  const hasBoth = !!(at?.plate_img && at?.decoction_img);
  const subTag = at?.provenance?.status === '待核' ? '待核' : at?.provenance?.diagram ? '非实拍' : at?.plate_pending && pick.src === at.plate_img ? '出处待核' : pick.fallback ? pick.kind : (hasBoth ? '双图' : (S.atlas.imgMode === 'decoction' ? '饮片' : ''));
  const imgTag = pick.src && (volTag || subTag)
    ? `<span class="herb-img-tag">${volTag ? `<span>${volTag}</span>` : ''}${subTag ? `<span class="${volTag ? 'sub' : ''}">${subTag}</span>` : ''}</span>`
    : '';
  const thumbHTML = pick.src
    ? `<div class="herb-thumb"><img src="${esc(pick.src)}" alt="${esc(it.name_zh)}" loading="lazy" />${imgTag}${riskPin}</div>`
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
  return `<button class="herb" data-open-herb="${esc(selectedHerbId(it, S.atlas.q))}">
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
  // 与屏幕呈现顺序一致，供抽屉前后翻阅
  A.lastItems = A.view === 'table' ? items.map((it) => it.herb_id)
    : (A.part ? GROUPS.filter((g) => g[0] === A.part) : GROUPS).flatMap(([gid]) => items.filter((it) => it._group === gid).map((it) => it.herb_id));
  $('#atlas-count').innerHTML = `共 <b>${items.length}</b> 味`;
  const body = $('#atlas-body');

  if (!items.length) {
    body.innerHTML = `<div class="atlas-empty"><h3>未找到匹配的饮片</h3><p>尝试更换关键词，或清除部位、风险与图鉴筛选。</p></div>`;
    return;
  }
  if (A.view === 'table') {
    body.innerHTML = `<div class="table-wrap"><table class="tbl"><thead><tr>
      <th>图鉴</th><th>编码</th><th>品名</th><th>药用部位</th><th>炮制与规格</th><th>风险</th><th>易混对照</th><th>客观视觉性状</th></tr></thead><tbody>
      ${items.map((it) => { const p = pickCardThumb(it); return `<tr data-open-herb="${esc(selectedHerbId(it, A.q))}">
        <td>${p.src ? `<div class="tbl-thumb"><img src="${esc(p.src)}" alt="${esc(it.name_zh)}" loading="lazy" /></div>` : `<div class="tbl-thumb empty">${esc(it.name_zh.charAt(0))}</div>`}</td>
        <td><span class="code">${hl(it.herb_id, toks)}</span></td>
        <td class="nm">${hl(it.name_zh, toks)}</td>
        <td>${esc(it.part_category)}</td>
        <td>${hl(it.processing_summary || it.processing_method || '—', toks)}</td>
        <td>${riskBadge(it.risk_level)}</td>
        <td>${(it.confusable_with || []).map((n) => hl(n, toks)).join('、') || '<span class="muted">—</span>'}</td>
        <td class="tr">${traitsInline(it.traits, toks) || '<span class="muted">—</span>'}</td>
      </tr>`; }).join('')}</tbody></table></div>`;
    return;
  }
  const groups = A.part ? GROUPS.filter((g) => g[0] === A.part) : GROUPS;
  body.innerHTML = groups.map(([gid, name]) => {
    const list = items.filter((it) => it._group === gid);
    if (!list.length) return '';
    return `<section class="group">
      <div class="group-head"><h2>${esc(name)}</h2><span class="n">${list.length} 味</span></div>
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
  setAtlasRisk(b.dataset.risk);
});
$('#img-seg').addEventListener('click', (e) => {
  const b = e.target.closest('button'); if (!b) return;
  if (S.atlas.imgMode === b.dataset.img) return;
  S.atlas.imgMode = b.dataset.img;
  $$('#img-seg button').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
  placeSlidingPill($('#img-seg'), 'button[aria-pressed="true"]');
  const ab = $('#atlas-body');
  ab.classList.add('atlas-flip');
  renderAtlas();
  clearTimeout(ab._ft); ab._ft = setTimeout(() => ab.classList.remove('atlas-flip'), 420);
});
$('#view-seg').addEventListener('click', (e) => {
  const b = e.target.closest('button'); if (!b) return;
  S.atlas.view = b.dataset.view;
  $$('#view-seg button').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
  placeSlidingPill($('#view-seg'), 'button[aria-pressed="true"]');
  renderAtlas();
});
// 图录卡片微光追踪（单一事件委托，零额外 DOM）
$('#atlas-body').addEventListener('pointermove', (e) => {
  const card = e.target.closest('.herb'); if (!card) return;
  const r = card.getBoundingClientRect();
  card.style.setProperty('--mx', `${(e.clientX - r.left).toFixed(0)}px`);
  card.style.setProperty('--my', `${(e.clientY - r.top).toFixed(0)}px`);
}, { passive: true });
$('#parts').addEventListener('click', (e) => {
  const b = e.target.closest('.part-btn'); if (!b || b.disabled) return;
  S.atlas.part = b.dataset.part;
  renderAtlas();
  const top = $('#view-atlas .atlas').getBoundingClientRect().top + window.scrollY - 140;
  if (window.scrollY > top) window.scrollTo({ top, behavior: 'smooth' });
});

/* --------------------------------------------------------------- drawer */
const MONO_CORE = [
  ['source', '来源'], ['harvest', '采收加工'], ['comparison', '外观对照'], ['nature_flavor', '性味归经'], ['functions', '功能主治'],
  ['appearance', '性状详述'], ['dosage', '用量用法'], ['storage', '贮藏'],
];
const MONO_MORE = [
  ['plant_morphology', '原植物形态'], ['chemistry', '化学成分'], ['assay', '含测指标'], ['pharmacology', '药理作用'],
];

function atlasCredits(p) {
  if (!p?.sources?.length) return '';
  const link = (label, url) => {
    if (!url?.startsWith('https://')) return esc(label);
    return `<a class="link-btn" target="_blank" rel="noopener noreferrer" href="${esc(url)}">${esc(label)} ↗</a>`;
  };
  const photo = p.photo_url || p.local_path
    ? `<p>${link(p.label, p.photo_url)} · ${esc(p.credit)} · ${link(p.license, p.license_url)}</p>`
    : '';
  return `<div class="d-sec"><h4>补充资料与图源</h4>
    ${p.note ? `<p>${esc(p.note)}</p>` : ''}${photo}
    ${p.local_path ? `<p style="overflow-wrap:anywhere">原图文件 · ${esc(p.local_path)}</p>` : ''}
    ${p.sources.map(([name, url]) => `<div>${link(name, url)}</div>`).join('')}
  </div>`;
}

function openLightbox(src, cap) {
  if (!src) return;
  const st = $('#lb-stage');
  st.classList.remove('is-zoomed', 'is-panning');
  st.style.setProperty('--ox', '50%'); st.style.setProperty('--oy', '50%');
  $('#lb-hint').textContent = '点击图像可放大至 2.2×';
  $('#lb-img').src = src;
  $('#lb-cap').textContent = cap || '';
  const m = $('#img-lightbox');
  m.classList.add('open'); m.setAttribute('aria-hidden', 'false');
}
function closeLightbox() {
  const m = $('#img-lightbox');
  m.classList.remove('open'); m.setAttribute('aria-hidden', 'true');
  $('#lb-stage').classList.remove('is-zoomed', 'is-panning');
}
$('#lb-stage').addEventListener('click', (e) => {
  const st = e.currentTarget;
  const r = st.getBoundingClientRect();
  st.style.setProperty('--ox', `${(((e.clientX - r.left) / r.width) * 100).toFixed(1)}%`);
  st.style.setProperty('--oy', `${(((e.clientY - r.top) / r.height) * 100).toFixed(1)}%`);
  const z = st.classList.toggle('is-zoomed');
  st.classList.remove('is-panning');
  $('#lb-hint').textContent = z ? '移动鼠标平移细节 · 再次点击还原' : '点击图像可放大至 2.2×';
});
$('#lb-stage').addEventListener('mousemove', (e) => {
  const st = e.currentTarget;
  if (!st.classList.contains('is-zoomed')) return;
  const r = st.getBoundingClientRect();
  st.classList.add('is-panning');
  st.style.setProperty('--ox', `${(clamp01((e.clientX - r.left) / r.width) * 100).toFixed(1)}%`);
  st.style.setProperty('--oy', `${(clamp01((e.clientY - r.top) / r.height) * 100).toFixed(1)}%`);
});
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
const VIEWED_KEY = 'herbid.viewed.v2';
function trackViewed(id) {
  try {
    const v = JSON.parse(localStorage.getItem(VIEWED_KEY) || '[]').filter((x) => x !== id);
    v.unshift(id); localStorage.setItem(VIEWED_KEY, JSON.stringify(v.slice(0, 8)));
  } catch (_) {}
}
function drawerSiblings(herbId) {
  const list = S.atlas.lastItems || [];
  const i = list.indexOf(herbId);
  return i < 0 ? null : { list, i };
}
async function openHerb(id, dir = 1) {
  try { await ensureAtlas(); } catch (e) { return; }
  const it = S.atlas.byId.get(id) || S.atlas.byKbId.get(id) || S.atlas.byName.get(id);
  if (!it) { toast(`药典中未找到「${id}」`, 'err'); return; }

  const wasOpen = $('#drawer').classList.contains('open');
  const sib = drawerSiblings(S.atlas.lastItems?.includes(id) ? id : it.herb_id);
  const specs = (it.specs && it.specs.length) ? it.specs : [{
    herb_id: it.herb_id, name_zh: it.name_zh, processing_method: it.processing_method,
    risk_level: it.risk_level, traits: it.traits || {},
  }];
  // 若通过特定炮制品编码/名称跳转，默认高亮该规格
  let activeSpecIdx = specs.findIndex((s) => s.herb_id === id || s.name_zh === id || s.legacy_ids?.includes(id));
  if (activeSpecIdx < 0) activeSpecIdx = 0;
  let activeSpec = specs[activeSpecIdx];
  trackViewed(activeSpec.herb_id);

  const at = it.atlas || null;
  const sec = at?.sections || {};
  const conf = (it.confusable_with || []).map((n) => {
    const target = S.atlas.byName.get(n);
    return `<button class="conf-chip" ${target ? `data-open-herb="${esc(target.herb_id)}"` : 'disabled'}>${esc(n)}${target ? icon('link') : ''}</button>`;
  }).join('');

  // 随当前图录视角优先展示对应图像（饮片模式先看饮片图，原植物模式先看来源图）
  const imgs = [];
  const plateItem = at?.plate_img ? { label: at.provenance?.diagram ? '性状示意图 · 非实拍' : at.plate_label ? `来源 · ${at.plate_label}` : '药材来源图', src: at.plate_img } : null;
  const decItem = at?.decoction_img ? { label: at.decoction_label ? `饮片 · ${at.decoction_label}` : '饮片实拍图', src: at.decoction_img } : null;
  if (S.atlas.imgMode === 'decoction') {
    if (decItem) imgs.push(decItem);
    if (plateItem) imgs.push(plateItem);
  } else {
    if (plateItem) imgs.push(plateItem);
    if (decItem) imgs.push(decItem);
  }
  (at?.extra_images || []).forEach((ex) => {
    const prefix = ex.slot === 'plate' ? '来源' : '饮片';
    imgs.push({ label: ex.label ? `${prefix} · ${ex.label}` : `${prefix}图`, src: ex.url });
  });
  const linked = (it.linked_herbs || []).filter((h) => h.name_zh !== it.name_zh);
  const srcCiteFull = at?.provenance?.label ? (at.provenance.credit || '图源见补充资料') : at?.vol ? `《中国药典中药材及饮片彩色图鉴》第 ${at.vol} 卷${at.text_page ? ` · 正文 PDF 第 ${at.text_page} 页` : at.text_pending ? ' · 正文待核' : ' · 图版'}` : '';
  const srcCiteShort = at?.provenance?.label ? '图源见下方' : at?.vol ? `药典彩鉴 · ${VOL_ZH[at.vol] || `卷${at.vol}`}${at.text_page ? ` · 正文 PDF ${at.text_page}` : ''}` : '';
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
          <span class="d-gallery-src" title="${esc(srcCiteFull)}">${esc(srcCiteShort)}</span>
        </div>
      </div>
    </div>` : '';

  const coreMono = MONO_CORE.filter(([k]) => k !== 'nature_flavor' && sec[k]).map(([k, lbl]) => `<dt>${lbl}</dt><dd>${esc(sec[k])}</dd>`).join('');
  const moreMono = MONO_MORE.filter(([k]) => sec[k]).map(([k, lbl]) => `<dt>${lbl}</dt><dd>${esc(sec[k])}</dd>`).join('');
  const natureHTML = sec.nature_flavor ? `<div class="d-sec"><div class="d-nature"><span class="lbl">性味与归经</span><div class="txt">${esc(sec.nature_flavor)}</div></div></div>` : '';
  const monoHTML = (coreMono || moreMono) ? `
    <div class="d-sec"><h4>${at?.match_mode === 'supplement' ? '补充介绍' : '图鉴专论'} · ${esc(it.name_zh)}</h4>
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
    <div class="drawer-nav">
      <button class="icon-btn" id="drawer-copy" aria-label="复制药典摘要" title="复制药典条目摘要">${icon('copy')}</button>
      ${sib ? `<button class="icon-btn prev" data-drawer-step="-1" aria-label="上一条" title="上一条 (←)" ${sib.i === 0 ? 'disabled' : ''}>${icon('chev')}</button>
      <span class="pos">${sib.i + 1} / ${sib.list.length}</span>
      <button class="icon-btn next" data-drawer-step="1" aria-label="下一条" title="下一条 (→)" ${sib.i === sib.list.length - 1 ? 'disabled' : ''}>${icon('chev')}</button>` : ''}
    </div>
    <span class="wm">${esc(it.name_zh.charAt(0))}</span>
    <span class="eyebrow">${esc(it.part_code)} · ${esc(it.part_category)}</span>
    <div class="big" id="d-name">${esc(activeSpec.herb_id === it.herb_id ? it.name_zh : activeSpec.name_zh)}</div>
    ${at?.latin_name ? `<div class="latin">${esc(at.latin_name)}</div>` : ''}
    <div class="verdict-meta"><span id="d-spec-risk">${riskBadge(activeSpec.risk_level)}</span>${it.toxicity_note ? `<span class="badge toxic">${esc(it.toxicity_note)}</span>` : ''}<span class="code" id="d-spec-code">${esc(activeSpec.herb_id)}</span>${specs.length > 1 ? `<span class="badge">${specs.length} 项规格</span>` : ''}</div>`;
  $('#drawer-body').innerHTML = `
    ${at?.match_mode === 'supplement' ? `<p class="muted">六卷图鉴外补录 · ${esc(at.provenance.status)} · ${esc(at.provenance.kind)}</p>` : ''}
    ${!at ? '<p class="muted">知识库条目 · 暂无图文资料</p>' : ''}
    ${galleryHTML}
    ${atlasCredits(at?.provenance)}
    ${at?.plate_pending ? '<p class="muted">来源图的原始出处待核对。</p>' : ''}
    ${at?.text_pending ? '<p class="muted">本卷扫描件仅找到图版，以下文字尚未与原书正文核对。</p>' : ''}
    ${natureHTML}
    ${specsHTML}
    ${it.risk_level === 'TOXIC' ? `<div class="d-sec"><div class="d-warn">${icon('alert')}<span>主条目「${esc(it.name_zh)}」标记为法定毒性品种${it.toxicity_note ? `（药典标注：${esc(it.toxicity_note)}）` : ''}，系统识别结果一律转交执业药师人工复核。</span></div></div>` : ''}
    ${it.risk_level === 'HIGH' ? `<div class="d-sec"><div class="d-warn" style="background:var(--amber-soft);color:var(--amber)">${icon('alert')}<span>主条目「${esc(it.name_zh)}」标记为高风险易混品种，鉴别时请重点比对易混对照。</span></div></div>` : ''}
    <div class="d-sec"><h4>基本属性</h4>
      <dl class="kv">
        ${specs.length > 1 ? `<dt>所属主条目</dt><dd>${esc(it.name_zh)} · ${esc(it.herb_id)}</dd>` : ''}
        <dt>统一编码</dt><dd class="mono" id="d-kv-id">${esc(activeSpec.herb_id)}</dd>
        ${linked.length && specs.length === 1 ? `<dt>关联品名与编号</dt><dd>${linked.map((h) => `${esc(h.name_zh)} <span class="mono">${esc(h.herb_id)}</span>`).join('<br>')}</dd>` : ''}
        <dt>炮制规格</dt><dd id="d-kv-pm">${esc(activeSpec.processing_method || '—')}</dd>
        <dt>药用部位</dt><dd>${esc(it.medicinal_part ? `${it.part_category}（${it.medicinal_part}）` : it.part_category)}</dd>
        ${it.dimensions_text ? `<dt>典载尺度</dt><dd>${esc(it.dimensions_text)}</dd>` : ''}
      </dl>
    </div>
    <div class="d-sec"><h4>客观视觉性状</h4>
      <div id="d-traits-wrap">${buildTraitRows(activeSpec.traits || {}) ? `<dl class="kv">${buildTraitRows(activeSpec.traits || {})}</dl>` : '<p class="muted">暂无细化视觉性状记录。</p>'}</div>
    </div>
    ${monoHTML}
    ${conf ? `<div class="d-sec"><h4>易混品种对照</h4><div class="chips" style="gap:8px">${conf}</div></div>` : ''}`;

  const gStage = $('#d-gallery-stage');
  if (gStage) {
    const caption = (src, label) => {
      const credit = at?.provenance?.plate && src !== at.plate_img ? '六卷图鉴' : srcCiteFull;
      return `${label}${credit ? `（${credit}）` : ''}`;
    };
    let curCap = caption(imgs[0].src, `${it.name_zh} · ${imgs[0].label}`);
    gStage.addEventListener('click', () => openLightbox($('#d-gallery-img')?.src, curCap));
    $$('#d-gallery .d-gallery-tabs button').forEach((btn) => {
      btn.addEventListener('click', () => {
        $$('#d-gallery .d-gallery-tabs button').forEach((x) => x.classList.remove('on'));
        btn.classList.add('on');
        const gImg = $('#d-gallery-img');
        gImg.src = btn.dataset.gSrc;
        gImg.classList.remove('fade'); void gImg.offsetWidth; gImg.classList.add('fade');
        curCap = caption(btn.dataset.gSrc, btn.dataset.gLbl);
        gImg.alt = btn.dataset.gLbl;
      });
    });
  }
  $('#drawer-copy')?.addEventListener('click', (e) => {
    const lines = [
      `${activeSpec.name_zh} [${activeSpec.herb_id}] · 主条目 ${it.name_zh}`,
      `分类：${it.part_category}${it.medicinal_part ? ` · ${it.medicinal_part}` : ''} | 风险：${RISK[activeSpec.risk_level]?.label || '常规'}${it.toxicity_note ? `（${it.toxicity_note}）` : ''}`,
      ...(at?.match_mode === 'supplement' ? [at.provenance.status, sec.source, sec.appearance,
        ...at.provenance.sources.map(([name, url]) => [name, url].filter(Boolean).join(' ')),
        [at.provenance.label, at.provenance.credit, at.provenance.photo_url || at.provenance.local_path].join(' ')] : []),
      sec.nature_flavor ? `性味归经：${sec.nature_flavor}` : '',
      sec.functions ? `功能主治：${sec.functions}` : '',
      (it.confusable_with || []).length ? `易混对照：${it.confusable_with.join('、')}` : '',
    ].filter(Boolean);
    copyText(lines.join('\n'), `已复制「${it.name_zh}」药典摘要`, e.currentTarget);
  });
  $$('#d-specs button').forEach((btn) => {
    btn.addEventListener('click', () => {
      const sp = specs[+btn.dataset.specIdx];
      if (!sp) return;
      activeSpec = sp;
      trackViewed(sp.herb_id);
      $('#d-name').textContent = sp.herb_id === it.herb_id ? it.name_zh : sp.name_zh;
      $('#d-spec-risk').innerHTML = riskBadge(sp.risk_level);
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
  if (wasOpen) {
    const db = $('#drawer-body');
    const cls = dir < 0 ? 'swap-prev' : 'swap-next';
    db.classList.remove('swap-next', 'swap-prev'); void db.offsetWidth; db.classList.add(cls);
  }
  if (!wasOpen) drawerReturnFocus = document.activeElement;
  $('#drawer').classList.add('open');
  $('#drawer').setAttribute('aria-hidden', 'false');
  $('#scrim').classList.add('open');
  S.drawerId = it.herb_id;
  setTimeout(() => $('#drawer')?.focus({ preventScroll: true }), 50);
}
function stepDrawer(d) {
  const sib = drawerSiblings(S.drawerId);
  if (!sib) return;
  const j = sib.i + d;
  if (j >= 0 && j < sib.list.length) openHerb(sib.list[j], d);
}
function closeDrawer() {
  $('#drawer').classList.remove('open');
  $('#drawer').setAttribute('aria-hidden', 'true');
  $('#scrim').classList.remove('open');
  drawerReturnFocus?.focus?.({ preventScroll: true });
}
$('#scrim').addEventListener('click', closeDrawer);
$('#drawer').addEventListener('click', (e) => {
  if (e.target.closest('#drawer-close')) closeDrawer();
  const st = e.target.closest('[data-drawer-step]');
  if (st && !st.disabled) stepDrawer(+st.dataset.drawerStep);
});

/* ====================================================== command palette */
const CK = { open: false, sel: 0, rows: [], returnFocus: null };
const CK_ACTIONS = [
  { _act: 'identify', title: '前往饮片鉴别工作台', sub: '上传单图或开启摄像头实时核验', ico: 'scan', kw: '鉴别 识别 工作台 上传 摄像头 identify' },
  { _act: 'atlas', title: '前往药典图录（饮片实拍视角）', sub: '以《中国药典》标准饮片切面图浏览全部品种', ico: 'slice', kw: '图录 饮片 切面 实拍 atlas' },
  { _act: 'toxic', title: '筛选全部法定毒性品种', sub: '跳转至药典图录并聚焦毒性饮片名录', ico: 'alert', kw: '毒性 法定毒性 剧毒 toxic' },
  { _act: 'theme', title: '切换明暗主题', sub: '在宣纸浅色与墨砚深色模式之间切换', ico: 'moon', kw: '主题 暗色 浅色 深色 夜间 theme dark light' },
];
function runCkAction(act) {
  if (act === 'identify') { location.hash = '#/identify'; return; }
  if (act === 'atlas') {
    S.atlas.imgMode = 'decoction';
    $$('#img-seg button').forEach((x) => x.setAttribute('aria-pressed', String(x.dataset.img === 'decoction')));
    location.hash = '#/atlas';
    if (S.atlas.loaded) renderAtlas();
    return;
  }
  if (act === 'toxic') {
    location.hash = '#/atlas';
    ensureAtlas().then(() => setAtlasRisk('TOXIC')).catch(() => {});
    return;
  }
  if (act === 'theme') { $('#theme-btn').click(); }
}
function ckScore(it, q) {
  const name = it.name_zh || '';
  if (name === q) return 1000;
  if (name.startsWith(q)) return 800 - name.length;
  if (name.includes(q)) return 600 - name.length;
  if ((it.aliases || []).some((a) => a === q)) return 560;
  if ((it.aliases || []).some((a) => a.includes(q))) return 420;
  if (selectedHerbId(it, q) !== it.herb_id || it.herb_id.toLowerCase().includes(q)) return 380;
  if ((it.atlas?.latin_name || '').toLowerCase().includes(q)) return 300;
  return 0;
}
function ckSearch(raw) {
  const A = S.atlas;
  const q = raw.trim().toLowerCase();
  if (!q) {
    let viewed = [];
    try { viewed = JSON.parse(localStorage.getItem(VIEWED_KEY) || '[]'); } catch (_) {}
    const recent = [...new Set(viewed.map((id) => A.byId.get(id) || A.byKbId.get(id)).filter(Boolean))];
    const toxic = A.items.filter((it) => it.risk_level === 'TOXIC' && !recent.includes(it)).slice(0, 6);
    return [
      { sec: '快捷指令' }, ...CK_ACTIONS,
      ...(recent.length ? [{ sec: '最近查看' }, ...recent] : []),
      ...(toxic.length ? [{ sec: '法定毒性 · 重点关注' }, ...toxic] : []),
    ];
  }
  const toks = q.split(/\s+/).filter(Boolean);
  const acts = CK_ACTIONS.filter((a) => toks.every((t) => `${a.title} ${a.kw}`.toLowerCase().includes(t)));
  const herbs = A.items
    .map((it) => {
      if (!toks.every((t) => it._hay.includes(t))) return null;
      return { it, s: Math.max(...toks.map((t) => ckScore(it, t))) + (it._thumb ? 1 : 0) };
    })
    .filter(Boolean)
    .sort((a, b) => b.s - a.s)
    .slice(0, 60)
    .map((x) => displaySpec(x.it, q));
  return [
    ...(acts.length ? [{ sec: '快捷指令' }, ...acts] : []),
    ...(herbs.length && acts.length ? [{ sec: '药典条目' }, ...herbs] : herbs),
  ];
}
function ckRender() {
  const q = $('#cmdk-q').value;
  const toks = q.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const rows = S.atlas.loaded ? ckSearch(q) : [];
  CK.rows = rows.filter((r) => !r.sec);
  if (CK.sel >= CK.rows.length) CK.sel = 0;
  const list = $('#cmdk-list');
  if (!S.atlas.loaded) { list.innerHTML = '<div class="cmdk-empty">正在加载药典数据…</div>'; return; }
  if (!CK.rows.length) {
    list.innerHTML = `<div class="cmdk-empty">未找到与「${esc(q)}」匹配的条目</div>`;
    $('#cmdk-count').textContent = '';
    return;
  }
  let k = -1;
  list.innerHTML = rows.map((r) => {
    if (r.sec) return `<div class="cmdk-sec">${esc(r.sec)}</div>`;
    k += 1;
    if (r._act) {
      return `<button class="cmdk-item" role="option" data-k="${k}" aria-selected="${k === CK.sel}">
        <span class="th is-act">${icon(r.ico)}</span>
        <span style="min-width:0">
          <span class="t1"><b>${hl(r.title, toks)}</b></span>
          <span class="t2" style="display:block">${esc(r.sub)}</span>
        </span>
        <span class="rt"><span class="badge">指令</span></span>
      </button>`;
    }
    const latin = r.atlas?.latin_name || '';
    const sub = [r.part_category, r.processing_summary || r.processing_method, (r.aliases || []).slice(0, 2).join('、')].filter(Boolean).join(' · ');
    return `<button class="cmdk-item" role="option" data-k="${k}" aria-selected="${k === CK.sel}">
      <span class="th">${r._thumb ? `<img src="${esc(r._thumb)}" alt="" loading="lazy" />` : esc(r.name_zh.charAt(0))}</span>
      <span style="min-width:0">
        <span class="t1"><b>${hl(r.name_zh, toks)}</b>${latin ? `<i>${hl(latin, toks)}</i>` : ''}</span>
        <span class="t2" style="display:block">${hl(sub || '—', toks)}</span>
      </span>
      <span class="rt">${r.risk_level !== 'NORMAL' ? riskBadge(r.risk_level) : ''}<span class="code">${hl(r.herb_id, toks)}</span></span>
    </button>`;
  }).join('');
  $('#cmdk-count').textContent = q.trim() ? `${CK.rows.length}${CK.rows.length >= 60 ? '+' : ''} 条结果` : '';
  requestAnimationFrame(() => placeSlidingPill(list, '.cmdk-item[aria-selected="true"]', { pillCls: 'cmdk-slider', hasCls: 'has-slider', axis: 'y', instant: true }));
}
function ckMove(d) {
  if (!CK.rows.length) return;
  CK.sel = (CK.sel + d + CK.rows.length) % CK.rows.length;
  $$('#cmdk-list .cmdk-item').forEach((el) => el.setAttribute('aria-selected', String(+el.dataset.k === CK.sel)));
  const active = $(`#cmdk-list .cmdk-item[data-k="${CK.sel}"]`);
  active?.scrollIntoView({ block: 'nearest' });
  placeSlidingPill($('#cmdk-list'), '.cmdk-item[aria-selected="true"]', { pillCls: 'cmdk-slider', hasCls: 'has-slider', axis: 'y' });
}
function openPalette() {
  if (CK.open) return;
  CK.open = true; CK.sel = 0; CK.returnFocus = document.activeElement;
  const m = $('#cmdk');
  m.classList.add('open'); m.setAttribute('aria-hidden', 'false');
  const q = $('#cmdk-q'); q.value = ''; ckRender();
  setTimeout(() => q.focus(), 30);
  if (!S.atlas.loaded) ensureAtlas().then(() => { if (CK.open) ckRender(); }).catch(() => {});
}
function closePalette() {
  if (!CK.open) return;
  CK.open = false;
  const m = $('#cmdk');
  m.classList.remove('open'); m.setAttribute('aria-hidden', 'true');
  $('#cmdk-q').blur();
}
function ckPick(k) {
  const it = CK.rows[k]; if (!it) return;
  closePalette();
  if (it._act) { runCkAction(it._act); return; }
  openHerb(selectedHerbId(it, $('#cmdk-q').value));
}
$('#cmdk-btn').addEventListener('click', openPalette);
$('#cmdk').addEventListener('click', (e) => {
  if (e.target.id === 'cmdk') { closePalette(); return; }
  const b = e.target.closest('.cmdk-item'); if (b) ckPick(+b.dataset.k);
});
$('#cmdk-list').addEventListener('mousemove', (e) => {
  const b = e.target.closest('.cmdk-item'); if (!b || +b.dataset.k === CK.sel) return;
  CK.sel = +b.dataset.k;
  $$('#cmdk-list .cmdk-item').forEach((el) => el.setAttribute('aria-selected', String(el === b)));
  placeSlidingPill($('#cmdk-list'), '.cmdk-item[aria-selected="true"]', { pillCls: 'cmdk-slider', hasCls: 'has-slider', axis: 'y' });
});
$('#cmdk-q').addEventListener('input', debounce(() => { CK.sel = 0; ckRender(); $('#cmdk-list').scrollTop = 0; }, 60));
$('#cmdk-q').addEventListener('keydown', (e) => {
  if (e.key === 'ArrowDown') { e.preventDefault(); ckMove(1); }
  else if (e.key === 'ArrowUp') { e.preventDefault(); ckMove(-1); }
  else if (e.key === 'Enter' && !e.isComposing) { e.preventDefault(); ckPick(CK.sel); }
});

// 全局：任何 data-open-herb 元素打开药典条目
document.addEventListener('click', (e) => {
  const el = e.target.closest('[data-open-herb]');
  if (el && !el.disabled) { e.preventDefault(); openHerb(el.dataset.openHerb); }
});

/* ============================================================ keyboard */
document.addEventListener('keydown', (e) => {
  if ((e.metaKey || e.ctrlKey) && (e.key === 'k' || e.key === 'K')) {
    e.preventDefault();
    CK.open ? closePalette() : openPalette();
    return;
  }
  if (e.key === 'Escape') {
    if (CK.open) { closePalette(); return; }
    if ($('#img-lightbox').classList.contains('open')) { closeLightbox(); return; }
    if ($('#cmp-modal').classList.contains('open')) { closeCompare(); return; }
    if ($('#drawer').classList.contains('open')) { closeDrawer(); return; }
    if (document.activeElement === atlasQ) { atlasQ.blur(); return; }
  }
  if (CK.open) return;
  if ($('#drawer').classList.contains('open') && !$('#img-lightbox').classList.contains('open') &&
      !isTyping(document.activeElement) && (e.key === 'ArrowRight' || e.key === 'ArrowLeft')) {
    e.preventDefault();
    stepDrawer(e.key === 'ArrowRight' ? 1 : -1);
    return;
  }
  if ($('#cmp-modal').classList.contains('open') && S.cmpItems.length > 1 && (e.key === 'ArrowRight' || e.key === 'ArrowLeft')) {
    openCompare((S.cmpIdx + (e.key === 'ArrowRight' ? 1 : -1) + S.cmpItems.length) % S.cmpItems.length);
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

/* 回到顶部浮动胶囊 */
const backTopBtn = $('#back-top');
window.addEventListener('scroll', () => {
  backTopBtn.classList.toggle('hidden', window.scrollY < 560);
}, { passive: true });
backTopBtn.addEventListener('click', () => window.scrollTo({ top: 0, behavior: 'smooth' }));

/* ================================================================ boot */
if (!IS_MAC) {
  $('#run-kbd').textContent = 'Ctrl ↵';
  $('#cmdk-kbd').textContent = 'Ctrl K';
  $('#howto-kbd').textContent = 'Ctrl↵';
  const t2 = $('.stage-empty .t2');
  if (t2) t2.innerHTML = '点击选择 · 拖入照片 · <kbd>Ctrl</kbd><kbd>V</kbd> 粘贴';
}
setStamp(null);
renderRecent();
setRoute(routeFromHash());
(document.fonts?.ready || Promise.resolve()).then(placeNavPill);
loadHealth().then(() => {
  // 空闲时预载药典，用于风险标注、品名联想与条目跳转
  const idle = window.requestIdleCallback || ((fn) => setTimeout(fn, 300));
  idle(() => ensureAtlas().then(() => { if (S.route === 'atlas') renderAtlas(); }).catch(() => {}));
});
