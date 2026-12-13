'use strict';

const byId = id => document.getElementById(id);
const missing = '—';
const publicLabel = value => typeof value === 'string' && /^[\w. +:-]{1,96}$/.test(value) ? value : missing;
const state = {
  snapshot: {}, model: {}, history: [], events: [], pending: new Set(),
  centered: true, cursor: null, detail: null,
  skew: 0, lastContact: null, lastSocket: null, connected: false, requestId: 0,
};
const now = () => Date.now() + state.skew;
const valid = Number.isFinite;
const probability = value => valid(value) && value >= 0 && value <= 1;
const percent = value => probability(value) ? (100 * value).toFixed(1) + '%' : missing;
const count = value => valid(value) ? value.toLocaleString() : missing;
const age = timestamp => valid(timestamp) ? Math.max(0, now() - timestamp) : null;
const since = ms => ms == null ? missing : ms < 1000 ? '<1 s' :
  ms < 60000 ? Math.floor(ms / 1000) + ' s' : Math.floor(ms / 60000) + ' min';
const text = (id, value, tone = '') => {
  const element = byId(id);
  const label = String(value ?? missing);
  if (element.textContent !== label) element.textContent = label;
  if (element.dataset.tone !== tone) element.dataset.tone = tone;
};

function latency(id, value) {
  const label = !valid(value) ? missing : value > 0 && value < .01 ? '<0.01' :
    Number(value.toFixed(value < 1 ? 2 : 1)).toString();
  const target = byId(id);
  if (target.dataset.value === label) return;
  target.dataset.value = label;
  target.textContent = label;
  if (valid(value)) {
    const unit = document.createElement('small');
    unit.textContent = 'ms';
    target.append(unit);
  }
}

function shortId(id) {
  return typeof id !== 'string' || !id ? missing :
    id.length > 16 ? id.slice(0, 6) + '…' + id.slice(-7) : id;
}

const EDGES = [
  ['nose', 'left_eye'], ['nose', 'right_eye'], ['left_eye', 'left_ear'], ['right_eye', 'right_ear'],
  ['left_shoulder', 'right_shoulder'], ['left_shoulder', 'left_elbow'], ['left_elbow', 'left_wrist'],
  ['right_shoulder', 'right_elbow'], ['right_elbow', 'right_wrist'], ['left_shoulder', 'left_hip'],
  ['right_shoulder', 'right_hip'], ['left_hip', 'right_hip'], ['left_hip', 'left_knee'],
  ['left_knee', 'left_ankle'], ['right_hip', 'right_knee'], ['right_knee', 'right_ankle'],
];

function canvasContext(id) {
  const canvas = byId(id);
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  const scale = window.devicePixelRatio || 1;
  const w = Math.round(width * scale), h = Math.round(height * scale);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return {ctx, width, height};
}

function drawPose(pose, stale) {
  const {ctx, width, height} = canvasContext('skeletonCanvas');
  const points = new Map();
  if (!stale && pose?.detected !== false && Array.isArray(pose?.keypoints)) {
    const sourceW = pose.frame_width || width, sourceH = pose.frame_height || height;
    const visible = pose.keypoints.filter(kp =>
      valid(kp?.x) && valid(kp.y) && valid(kp.conf) && kp.conf >= .2);
    let midX = sourceW / 2, midY = sourceH / 2;
    let scale = Math.min((width - 24) / sourceW, (height - 32) / sourceH);
    if (state.centered && visible.length >= 4) {
      const xs = visible.map(p => p.x), ys = visible.map(p => p.y);
      midX = (Math.max(...xs) + Math.min(...xs)) / 2;
      midY = (Math.max(...ys) + Math.min(...ys)) / 2;
      scale = Math.min(4 * scale, (width - 74) / Math.max(1, Math.max(...xs) - Math.min(...xs)),
                       (height - 64) / Math.max(1, Math.max(...ys) - Math.min(...ys)));
    }
    for (const kp of visible) {
      points.set(kp.name, [width / 2 + (kp.x - midX) * scale, height / 2 + (kp.y - midY) * scale]);
    }
  }
  byId('canvasEmpty').hidden = points.size > 0;
  if (!points.size) {
    text('canvasEmpty', stale ? 'Pose stream stale' : !pose ? 'Waiting for pose frames…' :
      pose.detected ? 'No reliable keypoints' : 'No person detected');
    return;
  }
  ctx.save();
  ctx.shadowColor = '#23f8c466';
  ctx.shadowBlur = 10;
  ctx.strokeStyle = '#66e8c8';
  ctx.lineWidth = 3;
  ctx.lineCap = 'round';
  ctx.beginPath();
  for (const [a, b] of EDGES) {
    if (!points.has(a) || !points.has(b)) continue;
    ctx.moveTo(...points.get(a));
    ctx.lineTo(...points.get(b));
  }
  ctx.stroke();
  ctx.restore();
  ctx.fillStyle = '#edfff9';
  ctx.strokeStyle = '#168f80';
  ctx.lineWidth = 1.5;
  for (const point of points.values()) {
    ctx.beginPath();
    ctx.arc(...point, 3.8, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
  }
}

// Each window is an observation, including consecutive windows with the same score.
function recordWindow(result) {
  if (!probability(result?.fall_probability)) return;
  const last = state.history.at(-1);
  if (last && result.ts_ms < last.ts_ms) return;
  if (last && (last.segment_id !== result.segment_id || last.camera_id !== result.camera_id)) {
    state.history = [];
    state.cursor = null;
  } else if (last && result.window_index === last.window_index && result.ts_ms === last.ts_ms) {
    return;
  }
  const {ts_ms, camera_id, segment_id, window_index, fall_probability} = result;
  state.history.push({ts_ms, camera_id, segment_id, window_index, fall_probability});
  if (state.history.length > 80) state.history.shift();
}

function drawChart(threshold) {
  const {ctx, width, height} = canvasContext('probabilityCanvas');
  const values = state.history;
  byId('chartEmpty').hidden = values.length > 0;
  text('historyLabel', values.length ? values.length + (values.length === 1 ? ' window' : ' windows') : 'Recent windows');
  text('thresholdLabel', 'Threshold ' + percent(threshold));
  const tip = byId('chartTip');
  tip.hidden = true;
  if (!values.length) return;
  const style = getComputedStyle(document.documentElement);
  const color = key => style.getPropertyValue(key).trim();
  const line = color('--line');
  const left = 43, right = width - 8;
  const x = i => values.length === 1 ? right : left + (right - left) * i / (values.length - 1);
  const y = v => 10 + (height - 20) * (1 - v);
  ctx.font = '11px system-ui, sans-serif';
  ctx.fillStyle = color('--muted');
  ctx.textBaseline = 'middle';
  ctx.strokeStyle = color('--stroke');
  ctx.lineWidth = 1;
  for (const level of [0, .25, .5, .75, 1]) {
    ctx.fillText(100 * level + '%', 0, y(level));
    ctx.beginPath();
    ctx.moveTo(left, y(level));
    ctx.lineTo(right, y(level));
    ctx.stroke();
  }
  const gradient = ctx.createLinearGradient(0, 0, 0, height);
  gradient.addColorStop(0, '#00aa892e');
  gradient.addColorStop(1, '#00aa8905');
  ctx.beginPath();
  values.forEach((v, i) => ctx.lineTo(x(i), y(v.fall_probability)));
  ctx.lineWidth = 2.4;
  ctx.lineJoin = 'round';
  ctx.strokeStyle = line;
  ctx.stroke();
  ctx.lineTo(right, y(0));
  ctx.lineTo(x(0), y(0));
  ctx.closePath();
  ctx.fillStyle = gradient;
  ctx.fill();
  if (probability(threshold)) {
    ctx.beginPath();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = color('--threshold');
    ctx.lineWidth = 1.5;
    ctx.moveTo(left, y(threshold));
    ctx.lineTo(right, y(threshold));
    ctx.stroke();
    ctx.setLineDash([]);
  }
  const index = state.cursor == null ? -1 : Math.round(state.cursor * (values.length - 1));
  if (index >= 0) {
    const selected = values[index];
    ctx.strokeStyle = color('--muted');
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x(index), 10);
    ctx.lineTo(x(index), height - 10);
    ctx.stroke();
    tip.textContent = 'Window ' + count(selected.window_index) + ' · ' + percent(selected.fall_probability);
    tip.hidden = false;
    tip.style.left = Math.max(0, Math.min(width - tip.offsetWidth, x(index) - tip.offsetWidth / 2)) + 'px';
    tip.style.top = (selected.fall_probability > .5 ? height - 38 : 5) + 'px';
  }
  for (let i = 0; i < values.length; i++) {
    const focus = i === index || i === values.length - 1;
    if (!focus && values.length > 14) continue;
    ctx.beginPath();
    ctx.arc(x(i), y(values[i].fall_probability), focus ? 4.7 : 3, 0, 2 * Math.PI);
    ctx.fillStyle = line;
    ctx.strokeStyle = color('--paper');
    ctx.lineWidth = 1.5;
    ctx.fill();
    ctx.stroke();
  }
}

function setCursor(position) {
  state.cursor = position == null ? null : Math.min(1, Math.max(0, position));
  drawChart(state.snapshot.latest_inference?.threshold ?? state.model.threshold);
}

const chart = byId('probabilityCanvas');
chart.addEventListener('pointermove', event => setCursor((event.offsetX - 43) / Math.max(1, chart.clientWidth - 51)));
chart.addEventListener('pointerleave', () => setCursor(null));
chart.addEventListener('blur', () => setCursor(null));
chart.addEventListener('keydown', event => {
  if (event.key === 'Escape') return setCursor(null);
  if (!['ArrowRight', 'ArrowLeft'].includes(event.key)) return;
  event.preventDefault();
  const step = 1 / Math.max(1, state.history.length - 1);
  setCursor((state.cursor ?? 1) + (event.key === 'ArrowRight' ? step : -step));
});

function depth(id, size, capacity) {
  const el = byId(id);
  const measured = valid(size) && capacity > 0;
  text(id, measured ? count(size) + ' / ' + count(capacity) : count(size),
       measured && size / capacity >= .8 ? 'warn' : '');
  el.classList.toggle('meter', measured);
  if (measured) el.style.setProperty('--load', (100 * Math.min(1, size / capacity)) + '%');
}

function renderHealth(s, expired, poseOnly) {
  const w = s.inference_worker ?? {};
  const model = state.model;
  text('runtimeValue', poseOnly ? 'Pose only' : publicLabel(w.runtime ?? model.runtime));
  text('modelVersion', poseOnly ? missing : publicLabel(w.model_version ?? model.model_version));
  const sha = w.model_sha256 ?? model.model_sha256;
  text('modelSha', !poseOnly && /^[a-f\d]{8,64}$/i.test(sha) ? sha.slice(0, 10) : missing);
  const status = (id, ready, off = false) => {
    if (expired || ready == null) text(id, missing);
    else if (off) text(id, 'Off');
    else text(id, ready ? 'Ready' : 'Not ready', ready ? 'good' : 'warn');
  };
  status('readyValue', s.ready);
  status('inferenceReadyValue', s.inference_ready, poseOnly);
  status('eventReadyValue', s.event_ready);
  const drops = [s.camera?.queue_drops, s.pose_worker?.queue_drops, s.inference_input_drops, w.queue_drops];
  ['frameDrops', 'poseDrops', 'inputDrops', 'outputDrops'].forEach((id, i) =>
    text(id, count(drops[i]), drops[i] > 0 ? 'warn' : ''));
  const total = drops.some(valid) ? drops.filter(valid).reduce((a, b) => a + b, 0) : null;
  text('queueDrops', count(total), total > 0 ? 'warn' : '');
  const caps = s.queue_capacities ?? {};
  depth('frameQueueValue', s.frame_queue_size, caps.frames);
  depth('poseQueueValue', s.pose_queue_size, caps.poses);
  depth('inferenceInQueueValue', s.inference_input_queue_size, caps.inference_input);
  depth('inferenceOutQueueValue', s.inference_output_queue_size, caps.inference_output);
  text('predictionCount', count(w.predictions_emitted));
  text('errorCount', count(w.errors_total), w.errors_total > 0 ? 'bad' : '');
  latency('modelLatency', w.last_model_ms);
  latency('featureLatency', w.last_feature_ms);
  latency('frameAge', w.last_frame_age_ms);
  // Worker exception strings and source locations can contain private file paths.
  const failed = [s, s.camera, s.pose_worker, w, s.alert_service].some(worker => worker?.last_error);
  text('lastErrorValue', failed ? 'A worker reported an error. Check the backend logs.' : '', 'bad');
}

// Pose frames can arrive much faster than model windows or health snapshots.
// Coalesce paints and keep the chart out of the high-frequency update path.
let posePaint = null;
function renderPose() {
  posePaint = null;
  const s = state.snapshot;
  const pose = s.latest_pose;
  const poseAge = age(s.last_pose_received_at_ms ?? pose?.ts_ms);
  const stalePose = state.lastContact != null && Date.now() - state.lastContact > 6500 || poseAge > 5000;
  const camera = publicLabel(pose?.camera_id ?? s.camera?.camera_id);
  text('cameraIdPill', camera);
  text('sourceType', Number.isInteger(s.camera?.device_index) ? 'Local camera' :
    s.camera?.preserve_frames != null ? 'Video replay' : 'Pose stream');
  text('frameIdPill', 'Frame ' + count(pose?.frame_id));
  text('poseDetectedValue', stalePose ? 'Stale' : !pose ? missing : pose.detected ? 'Detected' : 'None');
  text('poseConfValue', stalePose ? missing : percent(pose?.pose_conf));
  text('poseFpsValue', valid(pose?.source_fps) ? pose.source_fps.toFixed(1) + ' fps' : missing);
  text('poseAgeValue', since(poseAge), stalePose ? 'warn' : '');
  drawPose(pose, stalePose);
}

function render() {
  const s = state.snapshot;
  const pose = s.latest_pose, result = s.latest_inference;
  const worker = s.inference_worker ?? {}, manager = s.event_manager ?? {};
  const poseOnly = !worker.model_name && !worker.runtime && !result && state.model.enabled === false;
  const expired = state.lastContact != null && Date.now() - state.lastContact > 6500;
  const poseAge = age(s.last_pose_received_at_ms ?? pose?.ts_ms);
  const predictionAge = age(s.last_inference_received_at_ms ?? result?.ts_ms);
  const stalePose = expired || poseAge > 5000, staleResult = expired || predictionAge > 10000;
  const streaming = state.connected && state.lastSocket && Date.now() - state.lastSocket < 6500;
  if (expired) text('connectionBadge', 'Disconnected', 'bad');
  else if (streaming) text('connectionBadge', 'Connected', 'good');
  else text('connectionBadge', state.lastContact ? 'Polling' : 'Connecting');
  if (expired || stalePose || staleResult) text('pipelineReadyPill', 'Stale data', 'warn');
  else if (s.ready) text('pipelineReadyPill', 'Pipeline ready', 'good');
  else text('pipelineReadyPill', s.ready === false ? 'Not ready' : 'Checking pipeline', 'warn');

  if (posePaint !== null) cancelAnimationFrame(posePaint);
  renderPose();
  const cooldown = manager.cooldown_until_ms - now();
  const label = {NORMAL: cooldown > 0 ? 'Cooldown' : 'Monitoring', SUSPECTED: 'Suspected', VERIFYING: 'Verifying', CONFIRMED: 'Confirmed'}[manager.state];
  const waiting = poseOnly || !result || staleResult;
  text('chartEmpty', poseOnly ? 'Pose-only mode' : 'Waiting for predictions…');
  text('eventStateBadge', poseOnly ? 'Pose only' : staleResult ? 'Stale' : waiting ? 'Waiting' : label ?? 'Unavailable',
    waiting ? '' : manager.state === 'NORMAL' && !(cooldown > 0) ? 'good' : manager.state === 'CONFIRMED' ? 'bad' : 'warn');
  text('probabilityValue', waiting ? missing : percent(result.fall_probability));
  text('predictionLabel', poseOnly ? 'Inference disabled' : staleResult ? 'Last prediction stale' :
    !result ? 'Awaiting inference' : result.predicted_label === 1 ? 'Above threshold' :
    result.predicted_label === 0 ? 'Below threshold' : publicLabel(result.predicted_label_name));
  text('windowLabel', 'Window ' + count(result?.window_index));
  text('eventPeakValue', percent(manager.current_event?.peak_probability ?? s.latest_event?.peak_probability));
  text('currentEventValue', shortId(manager.current_event_id));
  byId('currentEventValue').title = manager.current_event_id || '';
  text('cooldownValue', s.event_ready ? cooldown > 0 ? Math.ceil(cooldown / 1000) + ' s' : 'Inactive' : missing);
  drawChart(result?.threshold ?? worker.threshold ?? state.model.threshold);
  renderHealth(s, expired, poseOnly);
}

function renderEvents() {
  const pending = state.events.filter(e => e.ack_status === 'PENDING');
  const rows = byId('pendingOnly').checked ? pending : state.events;
  text('pendingCount', pending.length, pending.length ? 'warn' : '');
  if (byId('eventDetail').open) renderDetail();
  text('eventCount', pending.length + ' pending · ' + state.events.length + ' recent');
  byId('eventsEmpty').hidden = rows.length > 0;
  text('eventsEmpty', rows.length ? '' : state.events.length ? 'No pending events.' : 'No confirmed events yet.');
  const fragment = document.createDocumentFragment();
  for (const event of rows) {
    const tr = document.createElement('tr');
    const cell = value => {
      const td = tr.insertCell();
      td.textContent = value;
      return td;
    };
    const id = event.event_id;
    const link = document.createElement('button');
    link.className = 'event-link mono';
    link.type = 'button';
    link.textContent = shortId(id);
    link.title = 'Review ' + id;
    link.setAttribute('aria-haspopup', 'dialog');
    link.addEventListener('click', () => openDetail(event));
    cell('').append(link);
    const time = event.confirmed_at_ts_ms;
    cell(valid(time) ? new Date(time).toLocaleString(undefined, {
      month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', second: '2-digit',
    }) : missing);
    cell(percent(event.peak_probability));
    const waiting = event.ack_status === 'PENDING';
    const reviewed = event.ack_status === 'ACKNOWLEDGED';
    const reviewCell = cell(waiting ? 'Pending' : reviewed ? 'Reviewed' : event.ack_status === 'DISMISSED' ? 'Dismissed' : missing);
    reviewCell.dataset.tone = waiting ? 'warn' : reviewed ? 'good' : '';
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'primary';
    button.disabled = !waiting || state.pending.has(id) || typeof id !== 'string' || !id || id === '.' || id === '..';
    button.textContent = state.pending.has(id) ? 'Saving…' : waiting ? 'Acknowledge' : reviewed ? 'Acknowledged' : 'Dismissed';
    button.setAttribute('aria-label', button.textContent + ' ' + shortId(id));
    button.addEventListener('click', () => review(id, 'ack'));
    cell('').append(button);
    fragment.append(tr);
  }
  byId('eventsTableBody').replaceChildren(fragment);
}

async function request(path, method = 'GET') {
  const res = await fetch(path, {method, cache: 'no-store', signal: AbortSignal.timeout(6000)});
  if (!res.ok) throw new Error('Request failed');
  return res.json();
}

async function review(id, action) {
  const dismissing = action === 'dismiss';
  if (state.pending.has(id) || !id || id === '.' || id === '..') return;
  state.pending.add(id);
  renderEvents();
  try {
    const updated = await request('/api/v1/events/' + encodeURIComponent(id) + '/' + action, 'POST');
    if (updated.event_id !== id || updated.ack_status !== (dismissing ? 'DISMISSED' : 'ACKNOWLEDGED')) throw new Error('Review failed');
    state.events = state.events.map(event => event.event_id === id ? updated : event);
    if (state.detail?.event_id === id) byId('eventDetail').close();
    text('eventFeedback', (dismissing ? 'Dismissed ' : 'Acknowledged ') + shortId(id) + '.', 'good');
    refreshEvents();
  } catch {
    const where = state.detail?.event_id === id ? 'detailFeedback' : 'eventFeedback';
    text(where, (dismissing ? 'Dismissal' : 'Acknowledgment') + ' failed. Refresh the queue or try again.', 'bad');
  } finally {
    state.pending.delete(id);
    renderEvents();
  }
}

async function refreshEvents() {
  const id = ++state.requestId;
  byId('refreshEventsBtn').disabled = true;
  try {
    const {items} = await request('/api/v1/events?limit=50');
    if (id !== state.requestId || !Array.isArray(items)) return;
    const events = items.filter(e => e && typeof e.event_id === 'string');
    if (!state.eventsLoaded || JSON.stringify(events) !== JSON.stringify(state.events)) {
      state.eventsLoaded = true;
      state.events = events;
      renderEvents();
    }
    if (byId('eventFeedback').dataset.tone === 'warn') text('eventFeedback', '');
  } catch {
    if (id !== state.requestId) return;
    text('eventFeedback', 'Event queue unavailable. Refresh to retry.', 'warn');
    if (!state.events.length) {
      state.eventsLoaded = false;
      text('eventsEmpty', '');
    }
  } finally {
    if (id === state.requestId) byId('refreshEventsBtn').disabled = false;
  }
}

function applySnapshot(snapshot) {
  const prev = state.snapshot;
  if (state.lastContact == null || prev.started_at !== snapshot.started_at || !state.requestedModel) {
    state.history = [];
    state.cursor = null;
    state.model = {};
    state.requestedModel = true;
    request('/api/v1/model').then(model => {
      if (state.snapshot.started_at !== snapshot.started_at) return;
      state.model = model;
      render();
    }).catch(() => { /* Worker metadata remains available via status. */ });
  } else {
    // REST responses can arrive after newer frames have already streamed in.
    for (const kind of ['pose', 'inference']) {
      const stamp = 'last_' + kind + '_received_at_ms';
      const key = 'latest_' + kind;
      if (prev[stamp] > snapshot[stamp]) {
        snapshot[key] = prev[key];
        snapshot[stamp] = prev[stamp];
      }
    }
  }
  state.lastContact = Date.now();
  state.snapshot = snapshot;
  recordWindow(snapshot.latest_inference);
  render();
}

async function pollStatus() {
  try {
    applySnapshot(await request('/api/v1/status'));
  } catch {
    if (!state.lastContact) text('connectionBadge', 'Unavailable', 'bad');
  }
}

function handleSocketMessage(payload) {
  const s = state.snapshot, data = payload.data;
  if (!data) return;
  state.lastSocket = state.lastContact = Date.now();
  if (valid(payload.ts_ms)) state.skew = payload.ts_ms - Date.now();
  switch (payload.type) {
    case 'heartbeat':
    case 'hello':
      applySnapshot(data);
      return;
    case 'pose_frame':
      s.latest_pose = data;
      s.last_pose_received_at_ms = payload.ts_ms;
      if (posePaint === null) posePaint = requestAnimationFrame(renderPose);
      return;
    case 'inference_result':
      if (payload.pipeline) {
        const worker = {...s.inference_worker, ...payload.pipeline.inference_worker};
        Object.assign(s, payload.pipeline, {inference_worker: worker});
      }
      s.latest_inference = data;
      s.last_inference_received_at_ms = payload.ts_ms;
      recordWindow(data);
      break;
    case 'fall_event':
      s.latest_event = data.event;
      pollStatus();
      refreshEvents();
      break;
    case 'error':
      s.last_error = true;
      break;
    default: return;
  }
  render();
}

function connect() {
  const socket = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws/status');
  socket.addEventListener('open', () => { state.connected = true; });
  socket.addEventListener('message', event => {
    let payload;
    try { payload = JSON.parse(event.data); } catch { return; }
    if (payload?.type) handleSocketMessage(payload);
  });
  socket.addEventListener('close', () => {
    state.connected = false;
    render();
    setTimeout(connect, 2000);
  });
}

const detail = byId('eventDetail');
const closeDetail = () => detail.close();
byId('closeDetail').addEventListener('click', closeDetail);
detail.addEventListener('close', () => { state.detail = null; });
byId('confirmEvent').addEventListener('click', () => review(state.detail.event_id, 'ack'));
byId('dismissEvent').addEventListener('click', () => {
  if (state.confirmDismiss) return review(state.detail.event_id, 'dismiss');
  state.confirmDismiss = true;
  text('dismissEvent', 'Confirm dismissal', 'bad');
  text('detailFeedback', 'Select Confirm dismissal to continue.', 'warn');
});

function openDetail(event) {
  state.detail = event;
  state.confirmDismiss = false;
  text('dismissEvent', 'Dismiss event');
  text('detailFeedback', '');
  renderDetail();
  detail.showModal();
}

function renderDetail() {
  const event = state.events.find(row => row.event_id === state.detail.event_id) ?? state.detail;
  const info = event.metadata ?? {};
  const pending = event.ack_status === 'PENDING';
  const stamp = ms => valid(ms) ? new Date(ms).toLocaleString() : missing;
  text('detailId', event.event_id);
  text('detailPeak', percent(event.peak_probability));
  text('detailState', pending ? 'Pending review' :
    event.ack_status === 'DISMISSED' ? 'Dismissed' : 'Acknowledged', pending ? 'warn' : 'good');
  const facts = document.createDocumentFragment();
  for (const [label, value] of [
    ['Camera', publicLabel(event.camera_id)],
    ['First evidence', stamp(event.first_seen_ts_ms)],
    ['Confirmed', stamp(event.confirmed_at_ts_ms)],
    ['Closed', stamp(event.closed_at_ts_ms)],
    ['Positive windows', count(event.positive_windows)],
    ['Threshold', percent(event.threshold)],
    ['Model version', publicLabel(info.model_version)],
    ['Runtime', publicLabel(info.runtime)],
    ['SHA-256', /^[a-f0-9]{64}$/i.test(info.model_sha256) ? info.model_sha256 : missing],
    ['Reviewed', stamp(info.ack_updated_at_ts_ms)],
  ]) {
    const dt = document.createElement('dt'), dd = document.createElement('dd');
    dt.textContent = label;
    dd.textContent = value;
    facts.append(dt, dd);
  }
  byId('detailFacts').replaceChildren(facts);
  detail.querySelector('.dialog-actions').hidden = !pending;
  detail.querySelector('.caution').hidden = !pending;
  for (const id of ['dismissEvent', 'confirmEvent']) byId(id).disabled = state.pending.has(event.event_id);
}

byId('focusButton').addEventListener('click', () => {
  state.centered = !state.centered;
  byId('focusButton').setAttribute('aria-pressed', String(state.centered));
  text('viewMode', state.centered ? 'Centered' : 'Full frame');
  renderPose();
});

function setTheme(dark) {
  document.documentElement.dataset.theme = dark ? 'dark' : 'light';
  byId('themeButton').setAttribute('aria-pressed', String(dark));
  byId('themeButton').title = dark ? 'Use light mode' : 'Use dark mode';
}

let dark = matchMedia('(prefers-color-scheme: dark)').matches;
try {
  const saved = localStorage.getItem('poseguard.theme');
  if (saved) dark = saved === 'dark';
} catch { /* Storage is optional. */ }
setTheme(dark);
byId('themeButton').addEventListener('click', () => {
  setTheme(document.documentElement.dataset.theme !== 'dark');
  try { localStorage.setItem('poseguard.theme', document.documentElement.dataset.theme); }
  catch { /* Keep the preference for this page only. */ }
  render();
});

byId('pendingOnly').addEventListener('change', renderEvents);
byId('refreshEventsBtn').addEventListener('click', refreshEvents);
window.addEventListener('resize', render);
pollStatus();
refreshEvents();
connect();
setInterval(render, 1000);
setInterval(pollStatus, 4000);
setInterval(refreshEvents, 10000);
