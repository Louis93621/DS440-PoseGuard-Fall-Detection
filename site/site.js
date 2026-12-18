'use strict';

// Display quantized sample landmarks. Each score is revealed at its source window's end.
const get = id => document.getElementById(id);
const plot = get('plot');
const position = get('position');
const edges = [
  [0, 1], [0, 2], [1, 3], [2, 4], [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
  [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
];
// COCO order: odd indices are the left side, even indices above 0 the right side.
const side = index => index === 0 ? 'mid' : index % 2 ? 'left' : 'right';
const limb = ([a, b]) => {
  const sides = new Set([side(a), side(b)]);
  if (sides.size === 1) return [...sides][0];
  if (sides.has('mid')) return sides.has('left') ? 'left' : 'right';
  return 'mid';
};
// The demo threshold the page and the README state for the bundled windows.
const threshold = 0.5;
// docs/live.md: the live pipeline needs three positive windows (and a minimum peak score) to confirm an event.
const runNeeded = 3;
// Earlier poses: samples back, opacity and stroke width. The oldest still reaches 3:1 on the plate.
const ghosts = [[28, .86, 1], [15, .93, 1.25], [6, 1, 1.5]];
const windowEnds = sample.scores.map(([end]) => sample.frames.findIndex(([frame]) => frame >= end));
const still = matchMedia('(prefers-reduced-motion: reduce)');
let timer = null;
let trail = true;
let boot = !still.matches;

function svg(name, attributes) {
  const element = document.createElementNS('http://www.w3.org/2000/svg', name);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  return element;
}

function body(points, order, ghost = null) {
  const current = !ghost;
  const g = svg('g', {opacity: current ? 1 : ghost[1], 'stroke-linecap': 'round', class: current ? 'now' : 'ghost'});
  if (boot) {
    g.classList.add('boot');
    g.style.animationDelay = (520 + order * 140) + 'ms';
  }
  for (const pair of edges) {
    const [a, b] = pair;
    if (!points[a] || !points[b]) continue;
    const left = limb(pair) === 'left';
    g.append(svg('line', {
      x1: points[a][0], y1: points[a][1], x2: points[b][0], y2: points[b][1],
      class: current ? (left ? 'bone-left' : 'bone') : 'bone-ghost',
      'stroke-width': current ? 2.4 : ghost[2],
      ...(left && current ? {'stroke-dasharray': '5 3'} : {}),
    }));
  }
  points.forEach((point, index) => {
    if (!point) return;
    g.append(svg('circle', {
      cx: point[0], cy: point[1], r: current ? 3.1 : 1.4 + ghost[2] / 3,
      class: current ? (side(index) === 'left' ? 'joint-left' : 'joint') : 'joint-ghost',
      'stroke-width': current ? 1.3 : .9,
    }));
  });
  plot.append(g);
}

function windowAt(frame) {
  let n = 0;
  while (n < sample.scores.length && sample.scores[n][0] <= frame) n++;
  return n;
}

function runLength(n) {
  let run = 0;
  for (let k = n - 1; k >= 0 && sample.scores[k][1] >= threshold; k--) run++;
  return run;
}

function relation(p) {
  if (p > threshold) return 'above';
  return p === threshold ? 'at' : 'below';
}

function annunciate(n) {
  const total = sample.scores.length;
  const tileThreshold = get('tile-threshold');
  const tileRun = get('tile-run');
  get('window').textContent = n + ' / ' + total;
  if (!n) {
    tileThreshold.removeAttribute('data-lit');
    tileRun.removeAttribute('data-lit');
    get('state-threshold').textContent = 'No window yet';
    get('state-run').textContent = '0 of ' + runNeeded;
    get('gauge-fill').style.setProperty('--level', '0');
    get('verdict').textContent = 'Warming up: the first 30-frame window closes at sample ' + (windowEnds[0] + 1) + '.';
    return '';
  }
  const [end, p] = sample.scores[n - 1];
  const where = relation(p);
  const run = runLength(n);
  const percent = (p * 100).toFixed(1) + '%';
  tileThreshold.toggleAttribute('data-lit', where !== 'below');
  get('state-threshold').textContent = where === 'below' ? 'Below' : where === 'at' ? 'At' : 'Above';
  tileRun.toggleAttribute('data-lit', run >= runNeeded);
  get('state-run').textContent = run >= runNeeded ? 'Met · ' + run + ' in a row' : run + ' of ' + runNeeded;
  get('gauge-fill').style.setProperty('--level', String(p));
  get('verdict').textContent = 'Window ' + n + ' of ' + total + ', ending at frame ' + end + ': ' + percent +
    ' is ' + where + ' the 0.50 demo threshold. ' + run + (run === 1 ? ' window' : ' windows in a row') +
    ' at or above it; the live pipeline needs three positive windows and a minimum peak score before it can confirm an event.';
  return ', window ' + n + ' of ' + total + ', ' + where + ' the 0.50 threshold';
}

function draw() {
  const i = position.valueAsNumber;
  const [frame, points] = sample.frames[i];
  plot.replaceChildren();
  if (trail) {
    ghosts.forEach((ghost, order) => {
      if (i >= ghost[0]) body(sample.frames[i - ghost[0]][1], order, ghost);
    });
  }
  body(points, 3);
  boot = false;
  // A single landmark annotation follows the measured point through the take.
  const shoulder = points[5];
  if (shoulder) {
    const [x, y] = shoulder;
    const labelX = x > 320 ? 464 : 145;
    const labelY = Math.max(120, y - 54);
    const elbow = x > 320 ? x + 26 : x - 26;
    const anchor = x > 320 ? 'end' : 'start';
    plot.append(svg('path', {
      d: 'M' + x + ' ' + y + ' L' + elbow + ' ' + labelY + ' H' + labelX, class: 'leader',
    }));
    const label = svg('text', {x: labelX, y: labelY - 6, 'text-anchor': anchor, class: 'leader-label'});
    label.textContent = 'L. SHOULDER';
    plot.append(label);
  }
  position.style.setProperty('--progress', (100 * i / position.max) + '%');
  const score = sample.scores.filter(([end]) => end <= frame).at(-1);
  get('score').textContent = score ? (score[1] * 100).toFixed(1) + '%' : 'Warming up';
  get('frame-id').textContent = 'Frame ' + String(frame).padStart(2, '0');
  get('joints').textContent = points.filter(Boolean).length + ' / 17';
  get('step').textContent = String(i + 1).padStart(2, '0') + ' / ' + sample.frames.length;
  const spoken = annunciate(windowAt(frame));
  position.setAttribute('aria-valuetext', 'Frame ' + frame + ', ' + get('score').textContent + spoken);
}

function setPlaying(playing) {
  get('play').setAttribute('aria-label', playing ? 'Pause sequence' : 'Play sequence');
  get('play-text').textContent = playing ? 'Pause' : 'Play';
  get('play').querySelector('path').setAttribute('d', playing ? 'M6 4h2v12H6zm6 0h2v12h-2Z' : 'M6 3.5 16 10 6 16.5Z');
  get('replay-state').textContent = playing ? 'Playing' : 'Replay ready';
}

function pause() {
  clearTimeout(timer);
  timer = null;
  setPlaying(false);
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

function play() {
  if (position.valueAsNumber === sample.frames.length - 1) position.value = '0';
  setPlaying(true);
  draw();
  advance();
}

// Window-end marks on the ruler come from the bundled scores, not from even spacing.
const marks = get('marks');
windowEnds.forEach((index, n) => {
  const mark = document.createElement('span');
  mark.className = 'mark';
  mark.style.setProperty('--at', String(index / (sample.frames.length - 1)));
  mark.textContent = 'W' + (n + 1);
  marks.append(mark);
});

position.max = sample.frames.length - 1;
for (const control of [position, get('play'), get('trail')]) control.disabled = false;
get('ready-lamp').dataset.on = '';
position.addEventListener('input', () => { pause(); draw(); });
get('play').addEventListener('click', () => (timer != null ? pause() : play()));
get('try').addEventListener('click', event => {
  event.preventDefault();
  get('replay').scrollIntoView({behavior: still.matches ? 'auto' : 'smooth', block: 'start'});
  get('play').focus({preventScroll: true});
  if (timer == null) play();
});
get('trail').addEventListener('click', () => {
  trail = !trail;
  get('trail').setAttribute('aria-pressed', String(trail));
  plot.setAttribute('aria-label', 'Skeleton from the included bed sequence.' +
    (trail ? ' Faded poses show earlier frames.' : ''));
  draw();
});
document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });
setPlaying(false);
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

// The copy confirmation is announced politely, then the button and status return to rest.
let copyReset = null;
function confirmCopy(message, label) {
  const button = get('copy');
  const feedback = get('copy-feedback');
  feedback.textContent = message;
  button.textContent = label;
  clearTimeout(copyReset);
  copyReset = setTimeout(() => {
    feedback.textContent = '';
    button.textContent = 'Copy commands';
  }, 4000);
}

get('copy').addEventListener('click', async () => {
  const commands = get('commands');
  try {
    await navigator.clipboard.writeText([...commands.querySelectorAll('.cmd')].map(line => line.textContent).join('\n'));
    confirmCopy('Commands copied.', 'Copied');
  } catch {
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(commands);
    selection.removeAllRanges();
    selection.addRange(range);
    confirmCopy('Commands selected. Use your device’s Copy action.', 'Copy commands');
  }
});
