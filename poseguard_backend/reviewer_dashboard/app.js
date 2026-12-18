'use strict';

const byId = id => document.getElementById(id);
const missing = '—';
// Probability chart margins in CSS pixels, shared by drawing and pointer hit-testing.
const CHART = {left: 54, right: 10};
const publicLabel = value => typeof value === 'string' && /^[\w. +:-]{1,96}$/.test(value) ? value : missing;
const state = {
  snapshot: {}, model: {}, history: [], events: [], pending: new Set(),
  centered: true, cursor: null, keyboard: false, detail: null,
  chartActive: false, statusRequest: 0,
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

// Annunciator tile: the words change with the state, and the tile lights for caution or alarm.
const annunciate = (id, label, level = '') => {
  text(id, label);
  const tile = byId(id).closest('.tile');
  if ((tile.dataset.lit ?? '') === level) return;
  if (level) tile.dataset.lit = level;
  else delete tile.dataset.lit;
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

const traces = [];
let traceEnabled = !matchMedia('(prefers-reduced-motion: reduce)').matches;
byId('trailButton').setAttribute('aria-pressed', String(traceEnabled));
byId('trailButton').addEventListener('click', () => {
  traces.length = 0;
  traceEnabled = !traceEnabled;
  byId('trailButton').setAttribute('aria-pressed', String(traceEnabled));
  renderPose();
});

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
    traces.length = 0;
    // After a while without frames, say what to check instead of waiting silently.
    const waited = performance.now() > 10000;
    text('canvasEmpty', stale ? 'Pose stream stale. Check that the camera or replay is still running.' :
      !pose ? waited ? 'No pose frames yet. Check the backend log and the video source.' : 'Waiting for pose frames…' :
      pose.detected ? 'No reliable keypoints' : 'No person detected');
    return;
  }
  // Retain only screen-space samples for the current view. Replays, dropped
  // frames and a change of projection must never connect unrelated motion.
  const previous = traces.at(-1);
  if (previous && (
    previous.camera !== pose.camera_id || previous.person !== pose.person_id ||
    previous.pass !== pose.replay_id || previous.width !== width || previous.height !== height ||
    previous.frame > pose.frame_id || previous.frame + 1 < pose.frame_id
  )) traces.length = 0;
  if (traceEnabled && traces.at(-1)?.frame !== pose.frame_id) {
    traces.push({points, width, height, camera: pose.camera_id, person: pose.person_id,
      frame: pose.frame_id, pass: pose.replay_id, time: performance.now()});
    if (traces.length > 18) traces.shift();
  }
  while (traces.length && performance.now() - traces[0].time > 580) traces.shift();
  const plate = plateColors();
  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  // Chronophotograph: up to three earlier poses as fading grey ghosts behind the current one.
  const ghosts = traces.length > 3 ? [0, Math.floor(traces.length / 3), Math.floor(2 * traces.length / 3)] : [];
  ghosts.forEach((index, order) => {
    const ghost = traces[index].points;
    ctx.globalAlpha = [.34, .52, .74][order];
    strokeEdges(ctx, ghost, () => plate.ghost, () => [], 1.4);
    for (const [, [x, y]] of ghost) ring(ctx, x, y, 2.2, plate.ghost, plate.viewport, 1);
  });
  ctx.globalAlpha = 1;
  // Recent motion of the extremities as thin grey traces.
  for (const name of ['left_wrist', 'right_wrist', 'left_ankle', 'right_ankle', 'nose']) {
    for (let i = 1; i < traces.length; i++) {
      const start = traces[i - 1].points.get(name), end = traces[i].points.get(name);
      if (!start || !end || Math.hypot(start[0] - end[0], start[1] - end[1]) > height / 4) continue;
      ctx.beginPath();
      ctx.moveTo(...start);
      ctx.lineTo(...end);
      ctx.lineWidth = .6 + 1.2 * i / traces.length;
      ctx.strokeStyle = plate.ghost;
      ctx.globalAlpha = .8 * i / traces.length;
      ctx.stroke();
    }
  }
  ctx.globalAlpha = 1;
  // Current pose: bone white, the left side steel grey and dashed, joints as small rings.
  const left = name => name.startsWith('left_');
  strokeEdges(ctx, points, (a, b) => left(a) && left(b) ? plate.steel : plate.bone,
    (a, b) => left(a) && left(b) ? [6, 4] : [], 2.6);
  for (const [name, [x, y]] of points) {
    const small = name.includes('eye') || name.includes('ear');
    ring(ctx, x, y, small ? 2.4 : 3.8, left(name) ? plate.steel : plate.bone, plate.viewport, 1.6);
  }
  ctx.restore();
}

function plateColors() {
  const style = getComputedStyle(document.documentElement);
  const read = (key, fallback) => style.getPropertyValue(key).trim() || fallback;
  return {
    bone: read('--pg-bone', '#ece8df'), steel: read('--pg-steel', '#8f9aa3'),
    ghost: read('--pg-ghost', '#6d7277'), viewport: read('--pg-viewport', '#0c0e10'),
  };
}

function strokeEdges(ctx, points, color, dash, width) {
  for (const [a, b] of EDGES) {
    if (!points.has(a) || !points.has(b)) continue;
    ctx.beginPath();
    ctx.setLineDash(dash(a, b));
    ctx.moveTo(...points.get(a));
    ctx.lineTo(...points.get(b));
    ctx.strokeStyle = color(a, b);
    ctx.lineWidth = width;
    ctx.stroke();
  }
  ctx.setLineDash([]);
}

function ring(ctx, x, y, radius, stroke, fill, width) {
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, 2 * Math.PI);
  ctx.fillStyle = fill;
  ctx.fill();
  ctx.strokeStyle = stroke;
  ctx.lineWidth = width;
  ctx.stroke();
}

// Each window is an observation, including consecutive windows with the same score.
function recordWindow(result) {
  if (!probability(result?.fall_probability)) return;
  const last = state.history.at(-1);
  const {ts_ms, camera_id, replay_id, segment_id, window_index, fall_probability} = result;
  if (last && (last.segment_id !== segment_id || last.camera_id !== camera_id || last.replay_id !== replay_id)) {
    state.history = [];
    state.cursor = null;
  } else if (last && (ts_ms < last.ts_ms || (window_index === last.window_index && ts_ms === last.ts_ms))) {
    return;
  }
  state.history.push({ts_ms, camera_id, replay_id, segment_id, window_index, fall_probability});
  if (state.history.length > 80) state.history.shift();
}

function visibleWindows() {
  return state.chartActive ? state.history.slice(-Number(byId('historyLimit').value)) : [];
}

function drawChart(threshold) {
  const {ctx, width, height} = canvasContext('probabilityCanvas');
  const values = visibleWindows();
  byId('chartEmpty').hidden = values.length > 0;
  text('historyLabel', values.length ? values.length + (values.length === 1 ? ' window' : ' windows') : 'Recent windows');
  text('thresholdLabel', 'Threshold ' + percent(threshold));
  const tip = byId('chartTip');
  // Selection belongs to a particular observation, even as the live series moves.
  const index = values.indexOf(state.cursor);
  tip.hidden = index < 0;
  if (index < 0) {
    state.cursor = null;
    state.keyboard = false;
    text('chartSelection', '');
  }
  const scores = values.map(v => v.fall_probability);
  const limit = probability(threshold);
  const above = limit ? scores.filter(v => v >= threshold).length : 0;
  text('chartSummary', !values.length ? '' : 'Latest ' + percent(scores.at(-1)) +
    ' · range ' + percent(Math.min(...scores)) + ' to ' + percent(Math.max(...scores)) +
    (limit ? ' · ' + above + ' of ' + values.length + (values.length === 1 ? ' window' : ' windows') +
      ' at or above ' + percent(threshold) : ''));
  if (!values.length) return;
  const style = getComputedStyle(document.documentElement);
  const color = key => style.getPropertyValue(key).trim();
  const ink = color('--pg-ink'), dim = color('--pg-dim'), rule = color('--pg-rule');
  const signal = color('--pg-amber-text'), plate = color('--pg-module');
  const left = CHART.left, right = width - CHART.right, top = 10, bottom = height - 24;
  const x = i => values.length === 1 ? right : left + (right - left) * i / (values.length - 1);
  const y = v => top + (bottom - top) * (1 - v);
  // B612 figures are equal width; its mono cut puts wide gaps after full stops and commas.
  ctx.font = '11px B612, sans-serif';
  ctx.lineWidth = 1;
  // Probability scale.
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'left';
  for (const level of [0, .25, .5, .75, 1]) {
    ctx.fillStyle = dim;
    ctx.fillText(100 * level + '%', 0, y(level));
    ctx.strokeStyle = rule;
    ctx.beginPath();
    ctx.moveTo(left, y(level));
    ctx.lineTo(right, y(level));
    ctx.stroke();
  }
  // Window axis: a tick per window, numbered from the newest backwards wherever a label fits.
  ctx.textBaseline = 'alphabetic';
  ctx.strokeStyle = dim;
  ctx.fillStyle = dim;
  let free = Infinity;
  for (let i = values.length - 1; i >= 0; i--) {
    const label = count(values[i].window_index);
    const size = ctx.measureText(label).width;
    const newest = i === values.length - 1;
    const start = newest ? x(i) + 4 - size : Math.max(left, x(i) - size / 2);
    const labelled = start + size + 10 <= free && start >= left;
    ctx.beginPath();
    ctx.moveTo(x(i), bottom);
    ctx.lineTo(x(i), bottom + (labelled ? 6 : 3));
    ctx.stroke();
    if (!labelled) continue;
    ctx.textAlign = 'left';
    ctx.fillText(label, start, height - 4);
    free = start - 6;
  }
  ctx.textAlign = 'left';
  ctx.fillStyle = dim;
  ctx.fillText('Window', 0, height - 4);
  if (limit) {
    ctx.beginPath();
    ctx.setLineDash([6, 4]);
    ctx.strokeStyle = signal;
    ctx.lineWidth = 1.5;
    ctx.moveTo(left, y(threshold));
    ctx.lineTo(right, y(threshold));
    ctx.stroke();
    ctx.setLineDash([]);
    // Label the line itself, on a plate so the trace never hides it.
    const label = 'Threshold ' + percent(threshold);
    const labelWidth = ctx.measureText(label).width + 10;
    const labelY = threshold > .85 ? y(threshold) + 10 : y(threshold) - 10;
    ctx.fillStyle = plate;
    ctx.fillRect(left + 4, labelY - 8, labelWidth, 16);
    ctx.fillStyle = signal;
    ctx.textBaseline = 'middle';
    ctx.fillText(label, left + 9, labelY);
  }
  ctx.beginPath();
  values.forEach((v, i) => ctx.lineTo(x(i), y(v.fall_probability)));
  ctx.lineWidth = 1.6;
  ctx.lineJoin = 'round';
  ctx.strokeStyle = ink;
  ctx.stroke();
  if (index >= 0) {
    const selected = values[index];
    ctx.strokeStyle = color('--pg-muted');
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x(index), top);
    ctx.lineTo(x(index), bottom);
    ctx.stroke();
    const label = 'Window ' + count(selected.window_index) + ' · ' + percent(selected.fall_probability);
    text('chartTip', label);
    text('chartSelection', state.keyboard ? label : '');
    tip.style.left = Math.max(0, Math.min(width - tip.offsetWidth, x(index) - tip.offsetWidth / 2)) + 'px';
    tip.style.top = (selected.fall_probability > .5 ? bottom - 34 : 4) + 'px';
  }
  // Every window is a point: filled at or above the threshold, a ring below it.
  const small = values.length > 30 ? 2.2 : 3;
  for (let i = 0; i < values.length; i++) {
    const focus = i === index || i === values.length - 1;
    const hit = limit && values[i].fall_probability >= threshold;
    ring(ctx, x(i), y(values[i].fall_probability), focus ? 4.6 : small, ink, hit ? ink : plate, 1.4);
  }
}


function setCursor(observation = null, keyboard = false) {
  state.cursor = observation;
  state.keyboard = keyboard;
  drawChart(state.snapshot.latest_inference?.threshold ?? state.model.threshold);
}

const chart = byId('probabilityCanvas');
byId('historyLimit').addEventListener('change', () => setCursor());
chart.addEventListener('pointermove', event => {
  if (state.keyboard) return;
  const values = visibleWindows();
  const fraction = Math.max(0, Math.min(1, (event.offsetX - CHART.left) /
    Math.max(1, chart.clientWidth - CHART.left - CHART.right)));
  setCursor(values[Math.round(fraction * (values.length - 1))]);
});
chart.addEventListener('pointerleave', () => { if (!state.keyboard) setCursor(); });
chart.addEventListener('blur', () => setCursor());
chart.addEventListener('keydown', event => {
  if (event.key === 'Escape') return setCursor();
  if (!['ArrowRight', 'ArrowLeft', 'Home', 'End'].includes(event.key)) return;
  const values = visibleWindows();
  if (!values.length) return;
  event.preventDefault();
  const last = values.length - 1;
  const index = state.cursor ? values.indexOf(state.cursor) : last;
  const target = event.key === 'Home' ? 0 : event.key === 'End' ? last :
    index + (event.key === 'ArrowRight' ? 1 : -1);
  setCursor(values[Math.max(0, Math.min(last, target))], true);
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
  // Health annunciator: tiles stay dark with a green lamp when normal and light up with words when not.
  const lost = state.lastContact != null && Date.now() - state.lastContact > 6500;
  const status = (id, ready, off = false) => {
    if (id === 'readyValue' && lost) annunciate(id, 'No contact', 'alarm');
    else if (expired || ready == null) annunciate(id, missing);
    else if (off) annunciate(id, 'Off');
    else annunciate(id, ready ? 'Ready' : 'Not ready', ready ? 'ready' : 'caution');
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
  const queues = [
    ['Frames', s.frame_queue_size, caps.frames], ['Poses', s.pose_queue_size, caps.poses],
    ['Inference in', s.inference_input_queue_size, caps.inference_input],
    ['Inference out', s.inference_output_queue_size, caps.inference_output],
  ];
  ['frameQueueValue', 'poseQueueValue', 'inferenceInQueueValue', 'inferenceOutQueueValue']
    .forEach((id, i) => depth(id, queues[i][1], queues[i][2]));
  const full = queues.find(([, size, capacity]) => valid(size) && capacity > 0 && size / capacity >= .8);
  if (lost || !queues.some(([, size]) => valid(size))) annunciate('queueState', missing);
  else if (full) annunciate('queueState', full[0] + ' queue ' + Math.round(100 * full[1] / full[2]) + '% full', 'caution');
  else if (total > 0) annunciate('queueState', count(total) + (total === 1 ? ' item dropped' : ' items dropped'), 'caution');
  else annunciate('queueState', 'Flowing', 'ready');
  text('predictionCount', count(w.predictions_emitted));
  text('errorCount', count(w.errors_total), w.errors_total > 0 ? 'bad' : '');
  const workerFailed = [s, s.camera, s.pose_worker, w, s.alert_service].some(worker => worker?.last_error);
  if (lost || !Object.keys(w).length) annunciate('errorState', missing);
  else if (w.errors_total > 0) annunciate('errorState', count(w.errors_total) + ' inference ' + (w.errors_total === 1 ? 'error' : 'errors'), 'caution');
  else if (workerFailed) annunciate('errorState', 'Reported · see logs', 'caution');
  else annunciate('errorState', 'None', 'ready');
  latency('modelLatency', state.chartActive ? w.last_model_ms : null);
  latency('featureLatency', state.chartActive ? w.last_feature_ms : null);
  latency('frameAge', state.chartActive ? w.last_frame_age_ms : null);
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
  byId('sourceLamp').toggleAttribute('data-on', Boolean(pose) && !stalePose);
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
  const stalePose = expired || poseAge > 5000;
  const staleResult = stalePose || predictionAge > 10000;
  const newSegment = result && (
    (valid(pose?.replay_id) && valid(result.replay_id) && pose.replay_id !== result.replay_id) ||
    (pose?.camera_id && result.camera_id && pose.camera_id !== result.camera_id) ||
    (valid(worker.feature_service?.segment_id) && worker.feature_service.segment_id > result.segment_id)
  );
  const streaming = state.connected && state.lastSocket && Date.now() - state.lastSocket < 6500;
  if (expired) text('connectionBadge', 'Disconnected', 'bad');
  else if (streaming) text('connectionBadge', 'Connected', 'good');
  else text('connectionBadge', state.lastContact ? 'Polling' : 'Connecting');
  if (staleResult) text('pipelineReadyPill', 'Stale data', 'warn');
  else if (s.ready) text('pipelineReadyPill', 'Pipeline ready', 'good');
  else text('pipelineReadyPill', s.ready === false ? 'Not ready' : 'Checking pipeline', 'warn');

  if (posePaint !== null) cancelAnimationFrame(posePaint);
  renderPose();
  const cooldown = manager.cooldown_until_ms - now();
  const label = {NORMAL: cooldown > 0 ? 'Cooldown' : 'Monitoring', SUSPECTED: 'Suspected', VERIFYING: 'Verifying', CONFIRMED: 'Confirmed'}[manager.state];
  const waiting = poseOnly || !probability(result?.fall_probability) || staleResult || newSegment;
  state.chartActive = !waiting;
  if (waiting) state.history = [];
  else recordWindow(result);
  text('chartEmpty', poseOnly ? 'Pose-only mode' : staleResult ? 'No recent predictions' :
    newSegment ? 'Collecting a new window…' : 'Waiting for predictions…');
  text('eventStateBadge', poseOnly ? 'Pose only' : staleResult ? 'Stale' : waiting ? 'Waiting' : label ?? 'Unavailable',
    waiting ? '' : manager.state === 'NORMAL' && !(cooldown > 0) ? 'good' : manager.state === 'CONFIRMED' ? 'bad' : 'warn');
  text('probabilityValue', waiting ? missing : percent(result.fall_probability));
  const limit = result?.threshold ?? worker.threshold ?? state.model.threshold;
  const gauge = byId('scoreGauge');
  gauge.style.setProperty('--level', waiting ? 0 : result.fall_probability);
  if (probability(limit)) gauge.style.setProperty('--limit', 100 * limit + '%');
  gauge.toggleAttribute('data-empty', !probability(limit));
  text('gaugeLimitLabel', 'Threshold ' + percent(limit));
  text('predictionLabel', poseOnly ? 'Inference disabled' : staleResult ? 'Last prediction stale' :
    waiting ? 'Awaiting inference' : result.predicted_label === 1 ? 'At or above threshold' :
    result.predicted_label === 0 ? 'Below threshold' : publicLabel(result.predicted_label_name));
  text('windowLabel', staleResult && predictionAge != null ? 'Last score ' + since(predictionAge) + ' ago' :
    waiting ? '' : 'Window ' + count(result.window_index));
  text('scoreAge', !waiting && predictionAge != null ? since(predictionAge) + ' ago' : '');
  text('eventPeakValue', waiting ? missing : percent(manager.current_event?.peak_probability));
  text('currentEventValue', waiting ? missing : shortId(manager.current_event_id));
  byId('currentEventValue').title = waiting ? '' : manager.current_event_id || '';
  text('cooldownValue', !waiting && s.event_ready ? cooldown > 0 ? Math.ceil(cooldown / 1000) + ' s' : 'Inactive' : missing);
  drawChart(result?.threshold ?? worker.threshold ?? state.model.threshold);
  renderHealth(s, staleResult, poseOnly);
}

// Rows are refreshed asynchronously. Restore focus by ID, never by row number.
function restoreReviewFocus(id, action = false) {
  const body = byId('eventsTableBody');
  const row = [...body.rows].find(item => item.dataset.eventId === id);
  const target = row?.querySelector(action ? '.row-action' : '.event-link') ??
    body.querySelector('tr[data-pending] .row-action') ??
    row?.querySelector('.event-link') ?? byId('refreshEventsBtn');
  target.focus({preventScroll: true});
  target.scrollIntoView({block: 'nearest'});
}

function renderEvents() {
  const body = byId('eventsTableBody');
  const focused = body.contains(document.activeElement) ? document.activeElement : null;
  const focusId = focused?.closest('tr')?.dataset.eventId;
  const pending = state.events.filter(e => e.ack_status === 'PENDING');
  const rows = byId('pendingOnly').checked ? pending : state.events;
  text('pendingCount', pending.length, pending.length ? 'warn' : '');
  const summary = pending.length + ' pending among ' + state.events.length + ' recent events';
  const queueLink = byId('reviewQueue');
  queueLink.title = summary;
  queueLink.setAttribute('aria-label', 'Review queue, ' + summary);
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
    tr.dataset.eventId = id;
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
    if (waiting) tr.dataset.pending = '';
    const reviewCell = cell('');
    const word = document.createElement('span');
    word.className = 'review-state';
    word.textContent = waiting ? 'Pending review' : reviewed ? 'Acknowledged' : event.ack_status === 'DISMISSED' ? 'Dismissed' : missing;
    reviewCell.append(word);
    // Every decision goes through the evidence: the row action opens the event, never acknowledges it.
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'button row-action';
    button.textContent = waiting ? 'Review' : 'Details';
    button.setAttribute('aria-label', button.textContent + ' ' + shortId(id));
    button.setAttribute('aria-haspopup', 'dialog');
    button.addEventListener('click', () => openDetail(event, true));
    cell('').append(button);
    fragment.append(tr);
  }
  body.replaceChildren(fragment);
  renderAlarm(pending);
  if (focusId) restoreReviewFocus(focusId, focused.classList.contains('row-action'));
}

// The top annunciator tile lights red while a confirmed fall waits for a person, and says what is waiting.
function renderAlarm(pending) {
  const review = byId('alarmReview');
  review.hidden = !pending.length;
  if (!state.eventsLoaded) return annunciate('alarmState', state.eventsFailed ? 'Queue unavailable' : 'Checking queue',
    state.eventsFailed ? 'caution' : '');
  if (!pending.length) return annunciate('alarmState', 'None pending review');
  const newest = pending[0];
  annunciate('alarmState', pending.length === 1 ? 'Pending review · ' + shortId(newest.event_id) :
    pending.length + ' pending review', 'alarm');
  review.setAttribute('aria-label', 'Review the newest pending event, ' + shortId(newest.event_id));
}
byId('alarmReview').addEventListener('click', () => {
  const newest = state.events.find(event => event.ack_status === 'PENDING');
  if (newest) openDetail(newest);
});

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
  byId('refreshEventsBtn').setAttribute('aria-busy', 'true');
  try {
    const {items} = await request('/api/v1/events?limit=50');
    if (id !== state.requestId || !Array.isArray(items)) return;
    const events = items.filter(e => e && typeof e.event_id === 'string');
    state.lastEventsAt = Date.now();
    const recovered = state.eventsFailed;
    state.eventsFailed = false;
    byId('eventsError').hidden = true;
    if (recovered || !state.eventsLoaded || JSON.stringify(events) !== JSON.stringify(state.events)) {
      state.eventsLoaded = true;
      state.events = events;
      renderEvents();
    }
    if (byId('eventFeedback').dataset.tone === 'warn') text('eventFeedback', '');
  } catch {
    if (id !== state.requestId) return;
    // A clear fault beside the table, with its own retry. A list loaded earlier stays visible.
    state.eventsFailed = true;
    if (!state.events.length) {
      state.eventsLoaded = false;
      text('eventsEmpty', '');
    }
    text('eventsErrorText', state.events.length ?
      'Showing the list loaded at ' + new Date(state.lastEventsAt).toLocaleTimeString() + '. Check that the backend is running, then retry.' :
      'The list could not be loaded from the backend. Check that it is running, then retry.');
    byId('eventsError').hidden = false;
    renderAlarm(state.events.filter(e => e.ack_status === 'PENDING'));
  } finally {
    if (id === state.requestId) byId('refreshEventsBtn').removeAttribute('aria-busy');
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
  render();
}

async function pollStatus() {
  const requestId = ++state.statusRequest;
  try {
    const data = await request('/api/v1/status');
    if (requestId === state.statusRequest) applySnapshot(data);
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
      state.statusRequest++;
      applySnapshot(data);
      return;
    case 'pose_frame': {
      if (payload.ts_ms < s.last_pose_received_at_ms) return;
      const changed = s.latest_pose?.replay_id !== data.replay_id || s.latest_pose?.camera_id !== data.camera_id;
      s.latest_pose = data;
      s.last_pose_received_at_ms = payload.ts_ms;
      if (changed) render();
      else if (posePaint === null) posePaint = requestAnimationFrame(renderPose);
      return;
    }
    case 'inference_result':
      if (payload.ts_ms < s.last_inference_received_at_ms) return;
      if (payload.pipeline) {
        const worker = {...s.inference_worker, ...payload.pipeline.inference_worker};
        Object.assign(s, payload.pipeline, {inference_worker: worker});
      }
      s.latest_inference = data;
      s.last_inference_received_at_ms = payload.ts_ms;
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
detail.addEventListener('close', () => {
  if (detail.open) return;
  const id = state.detail?.event_id;
  const opener = state.opener;
  state.detail = null;
  state.opener = null;
  // Focus goes back to the control that opened the review if it is still on screen (rows are redrawn on refresh).
  if (opener?.isConnected && !opener.closest('[hidden]')) opener.focus({preventScroll: true});
  else if (id) restoreReviewFocus(id, state.fromAction);
});
byId('confirmEvent').addEventListener('click', () => review(state.detail.event_id, 'ack'));
byId('dismissEvent').addEventListener('click', () => {
  if (state.pending.has(state.detail.event_id)) return;
  if (state.confirmDismiss) return review(state.detail.event_id, 'dismiss');
  state.confirmDismiss = true;
  text('dismissEvent', 'Confirm dismissal', 'bad');
  text('detailFeedback', 'Select Confirm dismissal to continue.', 'warn');
});

function openDetail(event, fromAction = false) {
  state.detail = event;
  state.opener = document.activeElement instanceof HTMLElement && document.activeElement !== document.body ? document.activeElement : null;
  state.fromAction = fromAction;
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
  const actions = detail.querySelector('.dialog-actions');
  if (!pending && actions.contains(document.activeElement)) byId('closeDetail').focus();
  actions.hidden = !pending;
  detail.querySelector('.caution').hidden = !pending;
  for (const id of ['dismissEvent', 'confirmEvent']) {
    byId(id).setAttribute('aria-disabled', String(state.pending.has(event.event_id)));
  }
}

byId('focusButton').addEventListener('click', () => {
  traces.length = 0;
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

let dark = true;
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
byId('retryEvents').addEventListener('click', refreshEvents);
window.addEventListener('resize', render);
pollStatus();
refreshEvents();
connect();
setInterval(render, 1000);
setInterval(pollStatus, 4000);
setInterval(refreshEvents, 10000);
