'use strict';

// Display quantized sample landmarks. Each score is revealed at its source window's end.
const get = id => document.getElementById(id);
const plot = get('plot');
const position = get('position');
const edges = [
  [0, 1], [0, 2], [1, 3], [2, 4], [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
  [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
];
let timer = null;
let trail = true;

function svg(name, attributes) {
  const element = document.createElementNS('http://www.w3.org/2000/svg', name);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  return element;
}

function body(points, opacity) {
  const current = opacity === 1;
  const g = svg('g', {opacity, 'stroke-linecap': 'round'});
  const color = current ? '#81eaff' : '#9a76ff';
  if (current) g.setAttribute('class', 'now');
  for (const [a, b] of edges) {
    if (!points[a] || !points[b]) continue;
    g.append(svg('line', {x1: points[a][0], y1: points[a][1], x2: points[b][0], y2: points[b][1],
      stroke: color, 'stroke-width': current ? 2.6 : 1.5}));
  }
  for (const point of points) {
    if (point) g.append(svg('circle', {cx: point[0], cy: point[1], r: current ? 3.4 : 2.3,
      fill: current ? '#effbff' : '#0b1020', stroke: current ? '#388aa5' : color, 'stroke-width': 1}));
  }
  plot.append(g);
}

function draw() {
  const i = position.valueAsNumber;
  const [frame, points] = sample.frames[i];
  plot.replaceChildren();
  if (trail) {
    for (const [offset, alpha] of [[28, .23], [15, .42], [6, .65]]) {
      if (i >= offset) body(sample.frames[i - offset][1], alpha);
    }
  }
  body(points, 1);
  // A single landmark annotation follows the measured point through the take.
  const shoulder = points[5];
  if (shoulder) {
    const [x, y] = shoulder;
    const labelX = x > 320 ? 464 : 145;
    const labelY = Math.max(120, y - 54);
    const elbow = x > 320 ? x + 26 : x - 26;
    const anchor = x > 320 ? 'end' : 'start';
    plot.append(svg('path', {
      d: 'M' + x + ' ' + y + ' L' + elbow + ' ' + labelY + ' H' + labelX,
      fill: 'none', stroke: '#c0dbe8', 'stroke-width': .55,
    }));
    const label = svg('text', {x: labelX, y: labelY - 6, 'text-anchor': anchor, fill: '#c0dbe8'});
    label.textContent = 'L. SHOULDER';
    plot.append(label);
  }
  position.style.setProperty('--progress', (100 * i / position.max) + '%');
  const score = sample.scores.filter(([end]) => end <= frame).at(-1);
  get('score').textContent = score ? (score[1] * 100).toFixed(1) + '%' : 'Warming up';
  get('frame-id').textContent = 'Frame ' + String(frame).padStart(2, '0');
  get('joints').textContent = points.filter(Boolean).length + ' / 17';
  get('step').textContent = String(i + 1).padStart(2, '0') + ' / ' + sample.frames.length;
  position.setAttribute('aria-valuetext', 'Frame ' + frame + ', ' + get('score').textContent);
}

function pause() {
  clearTimeout(timer);
  timer = null;
  get('play').setAttribute('aria-label', 'Play sequence');
  get('play').querySelector('path').setAttribute('d', 'M6 3.5 16 10 6 16.5Z');
}

function advance() {
  const i = position.valueAsNumber;
  if (i >= sample.frames.length - 1) return pause();
  const gap = sample.frames[i + 1][0] - sample.frames[i][0];
  timer = setTimeout(() => {
    position.valueAsNumber = i + 1;
    draw();
    advance();
  }, 100 * gap);
}

position.max = sample.frames.length - 1;
position.addEventListener('input', () => { pause(); draw(); });
get('play').addEventListener('click', () => {
  if (timer != null) return pause();
  if (position.valueAsNumber === sample.frames.length - 1) position.value = '0';
  get('play').setAttribute('aria-label', 'Pause sequence');
  get('play').querySelector('path').setAttribute('d', 'M6 4h2v12H6zm6 0h2v12h-2Z');
  draw();
  advance();
});
get('trail').addEventListener('click', () => {
  trail = !trail;
  get('trail').setAttribute('aria-pressed', String(trail));
  plot.setAttribute('aria-label', 'Skeleton from the included bed sequence.' +
    (trail ? ' Faded poses show earlier frames.' : ''));
  draw();
});
document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });
draw();

const latency = {
  1: ['11.604', '15.707', '21.275', '0.161', '0.350', '0.605'],
  4: ['93.110', '161.244', '192.917', '0.912', '2.247', '3.030'],
};
const switches = document.querySelectorAll('[data-workers]');
for (const button of switches) {
  button.addEventListener('click', () => {
    for (const option of switches) option.setAttribute('aria-pressed', String(button === option));
    const values = latency[button.dataset.workers];
    get('condition').textContent = 'Latency in milliseconds · ' + button.textContent;
    get('numbers').querySelectorAll('td').forEach((cell, i) => { cell.textContent = values[i]; });
  });
}

get('copy').addEventListener('click', async () => {
  const commands = get('commands');
  try {
    await navigator.clipboard.writeText(commands.textContent);
    get('copy-feedback').textContent = 'Commands copied.';
  } catch {
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(commands);
    selection.removeAllRanges();
    selection.addRange(range);
    get('copy-feedback').textContent = 'Commands selected. Use your device’s Copy action.';
  }
});
