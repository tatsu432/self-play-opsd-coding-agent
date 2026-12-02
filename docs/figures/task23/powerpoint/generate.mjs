import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import pptxgen from 'pptxgenjs';

const here = dirname(fileURLToPath(import.meta.url));
const python = process.env.PYTHON || 'python3';
function validate(...args) {
  return execFileSync(python, [join(here, 'validate.py'), ...args], {
    encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'],
  });
}
const data = JSON.parse(validate('data'));
const W = 40 / 3;
const H = 7.5;
const M = 0.64;
const methods = ['Initial', 'Control', 'A', 'B', 'C', 'D'];
const seeds = [2026, 2027];
const colors = {
  Initial: 'BFC5CD', Control: '64748B', A: 'E69F00', B: '009E73',
  C: '0072B2', D: '8B5CF6', ink: '1F2937', gray: '475569',
  grid: 'DFE5EC', light: 'F4F6F9', white: 'FFFFFF',
  proposer: '0072B2', student: '174C79', teacher: '087D62', verifier: 'A95800',
  blueBg: 'EBF4FB', greenBg: 'E8F6F1', orangeBg: 'FDF3E5',
};
const sources = {
  methods: '../../../methods.md',
  report: '../../../report/task23-results-and-discussion.md',
  outline: '../../../report/task23-presentation.md',
  stats: '../statistics.json',
  design: '../table-1-design.csv',
  main: '../table-2-main.csv',
  contrasts: '../table-3-contrasts.csv',
  mechanisms: '../table-4-mechanisms.csv',
  budget: '../sensitivity.csv',
  transfer: '../independent-transfer.csv',
  examples: 'illustrations.json',
};
const papers = [
  'https://arxiv.org/abs/2505.03335',
  'https://arxiv.org/abs/2609.32228',
  'https://arxiv.org/abs/2605.15155',
];

const audit = {};
const geometry = {};
const f = (value, places = 1) => Number(value).toFixed(places);
const signed = (value, places = 2) => (value < 0 ? '−' : value > 0 ? '+' : '') + f(Math.abs(value), places);
const pct = (value, places = 1) => f(value, places) + '%';
const card = (x, y, w, h) => ({x, y, w, h});

class Canvas {
  constructor(slide, key) {
    this.slide = slide;
    this.key = key;
    this.index = 0;
    this.group = '';
  }

  named(id) {
    this.index += 1;
    return (this.group ? this.group + '::' : '') + (id || 'Object ' + this.index);
  }

  within(name, draw) {
    const previous = this.group;
    this.group = name;
    draw();
    this.group = previous;
  }

  text(text, x, y, w, h, options = {}) {
    const {id, ...extra} = options;
    const objectName = this.named(id);
    this.slide.addText(text, {
      x, y, w, h, fontFace: 'Arial', fontSize: 14, color: colors.ink, margin: 0,
      valign: 'middle', breakLine: false, wrap: false, ...extra, objectName,
    });
    return objectName;
  }

  shape(kind, x, y, w, h, fill, options = {}) {
    const {id, border = fill, weight = 0, ...extra} = options;
    const objectName = this.named(id);
    this.slide.addShape(kind, {
      x, y, w, h, fill: {color: fill},
      line: {color: border, width: weight, transparency: weight ? 0 : 100},
      ...extra, objectName,
    });
    return objectName;
  }

  line(x1, y1, x2, y2, color = colors.gray, width = 1, options = {}) {
    const {arrow = false, dash, id, connector = false} = options;
    const objectName = this.named((connector ? 'Connector ' : '') + (id || (this.index + 1)));
    this.slide.addShape('line', {
      x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1),
      flipH: x2 < x1, flipV: y2 < y1,
      line: {color, width, dashType: dash, endArrowType: arrow ? 'triangle' : undefined},
      objectName,
    });
    return objectName;
  }

  marker(kind, x, y, size, fill, options) {
    return this.shape(kind, x - size / 2, y - size / 2, size, size, fill, options);
  }

  checkText(name, text) {
    (audit[this.key] ??= []).push({name, text});
  }

  record(name, value, scale, vertical, anchor) {
    (audit[this.key] ??= []).push({name, value, scale, vertical, anchor});
  }
}

function axis(canvas, r, {low = 0, high, ticks, label, id, percent = false, font = 12}) {
  const scale = [r.y + r.h, r.h, low, high];
  const y = (v) => r.y + r.h - r.h * (v - low) / (high - low);
  (geometry[canvas.key] ??= {})[id] = {low, high, ticks};
  for (const value of ticks) {
    const pos = y(value);
    const line = canvas.line(r.x, pos, r.x + r.w, pos, value === low ? colors.gray : colors.grid,
      value === low ? 1 : 0.65, {id: id + ' grid ' + value});
    canvas.record(line, value, scale, true, 'top');
    canvas.text(String(value) + (percent ? '%' : ''), r.x - 0.47, pos - 0.095, 0.39, 0.19,
      {fontSize: font, color: colors.gray, align: 'right'});
  }
  if (label) canvas.text(label, r.x, r.y - 0.34, r.w, 0.22, {fontSize: font + 1, color: colors.gray});
  return {y, scale, bottom: y(low)};
}

function seedLegend(canvas, x, y, size = 12) {
  for (const [i, seed] of seeds.entries()) {
    const left = x + i * 0.99;
    canvas.marker(i ? 'rect' : 'ellipse', left + 0.058, y + 0.105, 0.105,
      i ? colors.ink : colors.white, {border: colors.ink, weight: 1.0});
    canvas.text(String(seed), left + 0.17, y, 0.72, 0.21, {fontSize: size});
  }
}

function title(canvas, value, subtitle) {
  canvas.text(value, M, 0.46, W - 2 * M, 0.54, {fontSize: 28, bold: true, id: 'Figure title'});
  if (subtitle) canvas.text(subtitle, M, 1.05, W - 2 * M, 0.28, {fontSize: 15, color: colors.gray});
}

function note(canvas, text, y = 6.92, x = M, w = W - 2 * M) {
  canvas.text(text, x, y, w, 0.24, {fontSize: 11, color: colors.gray});
}

const roles = {
  neutral: [colors.light, colors.gray],
  proposer: [colors.blueBg, colors.proposer],
  student: [colors.blueBg, colors.student],
  teacher: [colors.greenBg, colors.teacher],
  verifier: [colors.orangeBg, colors.verifier],
};

function box(canvas, r, heading, detail, role, small = false) {
  const [fill, accent] = roles[role];
  canvas.shape('rect', r.x, r.y, r.w, r.h, fill, {border: colors.grid, weight: 0.55});
  canvas.shape('rect', r.x, r.y, 0.039, r.h, accent);
  if (detail) {
    canvas.text(heading, r.x + 0.14, r.y + 0.095, r.w - 0.25, 0.22,
      {fontSize: small ? 13 : 16, bold: true, color: accent});
    canvas.text(detail, r.x + 0.14, r.y + 0.33, r.w - 0.25, r.h - 0.37,
      {fontSize: small ? 11 : 13, valign: 'middle', wrap: true});
  } else {
    canvas.text(heading, r.x + 0.14, r.y, r.w - 0.25, r.h,
      {fontSize: small ? 13 : 16, bold: true, color: accent});
  }
}

const flows = {
  data: [colors.gray, undefined],
  reward: [colors.verifier, 'dash'],
  privileged: [colors.teacher, 'dash'],
  update: [colors.proposer, 'sysDot'],
};

function path(canvas, coords, type) {
  const [color, dash] = flows[type];
  for (let i = 1; i < coords.length; i += 1) {
    canvas.line(...coords[i - 1], ...coords[i], color, 1.2,
      {arrow: i === coords.length - 1, dash, connector: true});
  }
}

function flowLegend(canvas, x, y) {
  const labels = [['data', 'Data'], ['reward', 'Reward'], ['privileged', 'Privileged supervision'],
    ['update', 'Shared update']];
  const positions = [0, 1.07, 2.43, 5.12];
  for (const [i, [type, label]] of labels.entries()) {
    const left = x + positions[i];
    const [color, dash] = flows[type];
    canvas.line(left, y + 0.12, left + 0.24, y + 0.12, color, 1.2, {dash});
    canvas.text(label, left + 0.31, y, 2.24, 0.24, {fontSize: 11, color: colors.gray});
  }
}

function frameworkCompact(canvas, x, y, w, combined) {
  const gap = 0.32;
  const bw = (w - 4 * gap) / 5;
  const col = (i) => x + i * (bw + gap);
  const center = (i) => col(i) + bw / 2;
  const row = [y + 0.28, y + (combined ? 1.28 : 1.61), y + (combined ? 2.26 : 2.97)];
  const bh = combined ? 0.69 : 0.91;
  canvas.within('Framework', () => {
    const main = [
      [combined ? 'Correct PDB parent' : 'Correct parent', 'PDB training program', 'neutral'],
      ['Proposer', 'Introduces a bug', 'proposer'],
      ['Task validation', 'Correct passes · mutant fails', 'verifier'],
      ['Student', '4 multi-turn repair trajectories', 'student'],
      ['Final verifier', 'Binary reward per repair', 'verifier'],
    ];
    for (const [i, item] of main.entries()) box(canvas, card(col(i), row[0], bw, bh), ...item, combined);
    for (let i = 0; i < 4; i += 1) {
      path(canvas, [[col(i) + bw, row[0] + bh / 2], [col(i + 1), row[0] + bh / 2]], 'data');
    }
    box(canvas, card(col(0), row[1], bw, bh), 'Reference repairs', 'Training-only CE gradient', 'neutral', combined);
    box(canvas, card(col(1), row[1], bw, bh), 'Proposer reward', 'Difficulty or C/D alignment', 'verifier', combined);
    box(canvas, card(col(2), row[1], bw, bh), 'Privileged teacher', 'Scores the same sampled tokens', 'teacher', combined);
    box(canvas, card(col(4), row[1], bw, bh), 'Student objective', 'Dr. GRPO + optional OPSD', 'student', combined);
    path(canvas, [[center(0), row[0] + bh], [center(0), row[0] + bh + 0.12],
      [center(2), row[0] + bh + 0.12], [center(2), row[1]]], 'privileged');
    path(canvas, [[center(3), row[0] + bh], [center(3), row[1] + bh / 2 - 0.12],
      [col(2) + bw, row[1] + bh / 2 - 0.12]], 'data');
    path(canvas, [[center(4), row[0] + bh], [center(4), row[1]]], 'reward');
    path(canvas, [[col(2) + bw, row[1] + bh / 2 + 0.12], [col(4), row[1] + bh / 2 + 0.12]], 'privileged');
    path(canvas, [[col(0) + bw, row[1] + bh / 2], [col(1), row[1] + bh / 2]], 'data');
    path(canvas, [[center(1), row[1]], [center(1), row[0] + bh]], 'reward');
    const signalY = row[1] + bh + (combined ? 0.16 : 0.27);
    const signalFrom = center(4) - 0.48;
    const signalTo = center(1) + 0.48;
    path(canvas, [[signalFrom, row[1] + bh], [signalFrom, signalY],
      [signalTo, signalY], [signalTo, row[1] + bh]], 'data');
    canvas.text('Verifier pass rate or C/D candidate gradient',
      col(2), signalY - (combined ? 0.163 : 0.21), 4.59, combined ? 0.162 : 0.20,
      {fontSize: combined ? 9 : 11, color: colors.gray, align: 'center'});
    const shared = card(col(1), row[2], w - (bw + gap) * 2, combined ? 0.38 : 0.54);
    box(canvas, shared, 'Shared Qwen3.5-4B LoRA update', '', 'neutral', combined);
    const mid = row[2] + shared.h / 2;
    path(canvas, [[center(1), row[1] + bh], [center(1), row[2]]], 'update');
    path(canvas, [[center(4), row[1] + bh], [center(4), mid], [shared.x + shared.w, mid]], 'update');
    flowLegend(canvas, col(1), row[2] + shared.h + (combined ? 0.03 : 0.18));
  });
}

function frameworkTechnical(canvas) {
  canvas.within('Technical framework', () => {
    const xs = [0.64, 3.08, 5.52, 7.96, 10.40];
    const w = 2.27;
    const top = 1.65, mid = 3.10, low = 4.58, h = 0.86;
    const cx = (i) => xs[i] + w / 2;
    const boxes = [
      ['Correct PDB parent', 'Verified training program', 'neutral'],
      ['Proposer', 'Mutates the parent program', 'proposer'],
      ['Candidate validation', 'Parent passes · mutant fails', 'verifier'],
      ['Student repair agent', 'Buggy code + instructions\n4 sampled trajectories', 'student'],
      ['Final verifier', 'Binary pass/fail per repair', 'verifier'],
    ];
    boxes.forEach((b, i) => box(canvas, card(xs[i], top, w, h), ...b, true));
    for (let i = 0; i < 4; i += 1) {
      path(canvas, [[xs[i] + w, top + h / 2], [xs[i + 1], top + h / 2]], 'data');
    }
    const middle = [
      ['Training-only references', 'Verified repairs · separate\nfrom evaluation tasks', 'neutral'],
      ['Reference CE gradient', 'CE on reference edit tokens\nin shared LoRA coordinates', 'neutral'],
      ['Privileged self-teacher', 'Correct repair + real history\nScores sampled tokens', 'teacher'],
      ['Actual trajectory', 'Exact-text edits · public tests\nTool observations and tokens', 'student'],
      ['Student objective', 'Dr. GRPO + optional OPSD\nRaw teacher/frozen scores', 'student'],
    ];
    middle.forEach((b, i) => box(canvas, card(xs[i], mid, w, h), ...b, true));
    path(canvas, [[cx(0), top + h], [cx(0), top + h + 0.20], [cx(2), top + h + 0.20], [cx(2), mid]],
      'privileged');
    path(canvas, [[cx(3), top + h], [cx(3), mid]], 'data');
    path(canvas, [[xs[3], mid + 0.40], [xs[2] + w, mid + 0.40]], 'data');
    path(canvas, [[xs[0] + w, mid + 0.42], [xs[1], mid + 0.42]], 'data');
    path(canvas, [[cx(4), top + h], [cx(4), mid]], 'reward');
    path(canvas, [[cx(2), mid + h], [cx(2), mid + h + 0.22],
      [cx(4), mid + h + 0.22], [cx(4), mid + h]], 'privileged');

    box(canvas, card(xs[0], low, w, h), 'Difficulty reward', 'Control, A, B\n4p(1 − p) from pass rate', 'verifier', true);
    box(canvas, card(xs[1], low, w, h), 'Alignment reward', 'Shared reference CE\nUndefined cosine → 0', 'verifier', true);
    box(canvas, card(xs[2], low, w, h), 'Candidate gradients', 'C uses RL\nD uses RL + gated OPSD', 'student', true);
    box(canvas, card(xs[4], low, w, h), 'Student gradient', 'C and D both train with\nDr. GRPO + gated OPSD', 'student', true);
    path(canvas, [[cx(1), mid + h], [cx(1), low]], 'data');
    path(canvas, [[cx(4) + 0.77, mid + h], [cx(4) + 0.77, low]], 'data');
    path(canvas, [[xs[4], low + 0.45], [xs[2] + w, low + 0.45]], 'data');
    path(canvas, [[xs[2], low + 0.45], [xs[1] + w, low + 0.45]], 'data');
    path(canvas, [[xs[4] + w - 0.12, top + h], [xs[4] + w - 0.12, 2.93],
      [xs[0] + 0.16, 2.93], [xs[0] + 0.16, low]], 'reward');
    const update = card(xs[1], 5.87, 7.16, 0.51);
    box(canvas, update, 'Shared LoRA update · student + scaled proposer gradient', '', 'neutral', true);
    path(canvas, [[cx(0), low + h], [cx(0), 6.12], [update.x, 6.12]], 'update');
    path(canvas, [[cx(1), low + h], [cx(1), update.y]], 'update');
    path(canvas, [[cx(4), low + h], [cx(4), 6.12], [update.x + update.w, 6.12]], 'update');
    flowLegend(canvas, 0.64, 6.66);
    canvas.text('Both proposer reward variants update the proposer policy.', 8.52, 6.66, 4.18, 0.24,
      {fontSize: 10, color: colors.gray});
  });
}

const rewardLabels = {
  Control: 'Difficulty', A: 'Difficulty', B: 'Difficulty',
  C: 'RL gradient alignment', D: 'RL + OPSD gradient alignment',
};
const tint = {Control: 'E8EDF3', A: 'FFF1D3', B: 'DDF5ED', C: 'E1F1FA', D: 'F0E9FC'};

function configTable(canvas, x, y, w, small, id = 'Configuration table') {
  const fs = small ? 12 : 17;
  const rh = small ? 0.34 : 0.55;
  const header = ['Method', 'Student objective', 'Proposer reward'].map((text) => ({
    text, options: {fill: colors.ink, bold: true, color: colors.white},
  }));
  const rows = methods.slice(1).map((method) => [
    {text: method, options: {fill: tint[method], bold: true}},
    {text: data.design[method].student_objective}, {text: rewardLabels[method]},
  ]);
  canvas.slide.addTable([header, ...rows], {
    objectName: id, x, y, w, h: rh * 6, rowH: rh,
    colW: [w * 0.16, w * 0.40, w * 0.44], fontFace: 'Arial', fontSize: fs,
    color: colors.ink, margin: [1, 9, 1, 9], valign: 'middle',
    border: {type: 'solid', pt: 0.55, color: colors.grid},
    fill: colors.white, autoPage: false,
  });
}

function comparisonLabels(canvas, x, y, w) {
  canvas.within('Comparisons', () => {
    for (const [i, [label, description]] of [
      ['A → B', 'Effect of gating'], ['B → C', 'Difficulty vs. RL alignment'],
      ['C → D', 'Including OPSD in task valuation'],
    ].entries()) {
      const left = x + i * w / 3;
      canvas.text(label, left, y, w / 3, 0.31, {fontSize: 20, bold: true});
      canvas.text(description, left, y + 0.35, w / 3 - 0.05, 0.30, {fontSize: 14});
    }
  });
}

const sub = (text) => ({text, options: {subscript: true}});
function equations(canvas, x, y, w, small = false) {
  const fs = small ? 17 : 23;
  const gap = small ? 0.44 : 0.75;
  const ht = small ? 0.34 : 0.46;
  const items = [
    ['g', sub('C'), ' = ∇ L', sub('RL')],
    ['g', sub('D'), ' = ∇ (L', sub('RL'), ' + λ L', sub('gated OPSD'), ')'],
  ];
  items.forEach((runs, i) => canvas.text(runs.map((run) => typeof run === 'string' ? {text: run} : run),
    x, y + i * gap, w, ht, {fontSize: fs}));
}

function mathAsset(canvas) {
  canvas.within('Student equations', () => {
    canvas.text('Student update', 0.70, 1.72, 5.80, 0.33, {fontSize: 18, bold: true});
    canvas.text([{text: 'L'}, sub('student'), {text: ' = L'}, sub('RL'), {text: ' + λ L'}, sub('OPSD')],
      0.70, 2.20, 5.65, 0.46, {fontSize: 23});
    canvas.text([{text: 'Δ'}, sub('t'), {text: ' = log π'}, sub('teacher'), {text: '(y'}, sub('t'),
      {text: ') − log π'}, sub('frozen student'), {text: '(y'}, sub('t'), {text: ')'}],
      0.70, 2.93, 5.80, 0.46, {fontSize: 20});
    canvas.text([{text: 'w'}, sub('t'), {text: ' = sigmoid(Δ'}, sub('t'), {text: ')'}],
      0.70, 3.58, 5.80, 0.46, {fontSize: 23});
    canvas.text('The raw gap sets the weight. The loss uses the gap clipped to [−5, 5].',
      0.70, 4.28, 5.65, 0.56, {fontSize: 14, wrap: true});
    canvas.text('λ = ' + f(data.design.B.nominal_opsd_scale, 7) + ' for A–D. A uses unit token weights.', 0.70, 4.97, 5.75, 0.32,
      {fontSize: 14});
  });
  canvas.within('Proposer equations', () => {
    canvas.text('Proposer reward', 6.81, 1.72, 5.75, 0.33, {fontSize: 18, bold: true});
    canvas.text([{text: 'R'}, sub('difficulty'), {text: ' = 4p(1 − p)'}],
      6.81, 2.20, 5.78, 0.46, {fontSize: 23});
    canvas.text([{text: 'R'}, sub('alignment'), {text: ' = (1 + cosine(g'}, sub('cand'),
      {text: ', g'}, sub('ref'), {text: ')) / 2'}],
      6.81, 2.93, 5.78, 0.46, {fontSize: 21});
    equations(canvas, 6.81, 3.68, 5.75);
    canvas.text('Undefined cosine receives zero reward.', 6.81, 5.22, 5.75, 0.33, {fontSize: 14});
    canvas.text('Both candidate gradients use the same training-reference CE direction.',
      6.81, 5.66, 5.65, 0.52, {fontSize: 14, wrap: true});
  });
  note(canvas, 'p is the four-rollout verified repair rate. The teacher and frozen student scores are detached.');
}


function relatedWork(canvas) {
  const themes = [
    {name: 'Absolute Zero', year: '2025', caption: 'Difficulty-based proposer reward', role: 'verifier',
      nodes: [['Propose tasks', 'proposer'], ['Solve tasks', 'student'], ['Execute and verify', 'verifier']]},
    {name: 'CompassPlay', year: '2026', caption: 'Alignment rewards training utility', role: 'proposer',
      nodes: [['Verified solutions', 'neutral'], ['Candidate CE gradient', 'student'],
        ['Align with reference gradient', 'proposer']]},
    {name: 'Self-Distilled Agentic RL', year: '2026 · SDAR', caption: 'A gate weights dense token feedback', role: 'teacher',
      nodes: [['Student samples a trajectory', 'student'], ['Teacher scores the tokens', 'teacher'],
        ['Gate teacher feedback', 'teacher']]},
  ];
  themes.forEach((theme, i) => canvas.within(theme.name, () => {
    const x = M + i * 4.06;
    box(canvas, card(x, 1.62, 3.78, 0.79), theme.name, theme.year, theme.role);
    theme.nodes.forEach(([label, role], j) => {
      const y = 2.83 + j * 0.89;
      box(canvas, card(x + 0.12, y, 3.54, 0.57), label, '', role);
      if (j < 2) path(canvas, [[x + 1.89, y + 0.57], [x + 1.89, y + 0.89]],
        j === 1 && i === 2 ? 'privileged' : 'data');
    });
    canvas.text(theme.caption, x, 5.41, 3.78, 0.29, {fontSize: 14, bold: true, align: 'center'});
  }));
  canvas.text('Can dense self-distillation improve student learning and proposer task valuation?',
    M, 6.24, W - 2 * M, 0.42, {fontSize: 21, bold: true, align: 'center'});
  note(canvas, 'This study uses candidate gradients from the actual RL and hybrid training objectives.');
}

function rlExample(canvas) {
  canvas.text([{text: 'A'}, sub('i'), {text: ' = r'}, sub('i'), {text: ' − mean(r)'}],
    M, 1.26, W - 2 * M, 0.48, {fontSize: 25, align: 'center'});
  const examples = [
    ['mixed', 'Mixed outcomes', 'Nonzero group-relative RL signal'],
    ['all_failed', 'Uniformly failed outcomes', 'Zero group-relative RL gradient'],
  ];
  examples.forEach(([key, label, conclusion], i) => canvas.within(label, () => {
    const x = M + i * 6.15;
    const rewards = data.illustration.dr_grpo_examples[key];
    const avg = rewards.reduce((sum, value) => sum + value, 0) / rewards.length;
    const w = 5.89;
    canvas.shape('rect', x, 2.03, w, 3.24, colors.light);
    canvas.text(label, x + 0.22, 2.20, w - 0.44, 0.38, {fontSize: 22, bold: true});
    canvas.text('Reward', x + 0.22, 3.02, 1.46, 0.30, {fontSize: 15});
    canvas.text('Advantage', x + 0.22, 3.65, 1.46, 0.30, {fontSize: 15});
    rewards.forEach((value, k) => {
      const left = x + 1.73 + k * 0.95;
      canvas.shape('rect', left, 3.00, 0.73, 0.36, value ? colors.greenBg : colors.white,
        {border: colors.grid, weight: 0.8});
      canvas.text(String(value), left, 3.00, 0.73, 0.36, {fontSize: 17, bold: true, align: 'center'});
      const advantage = value - avg;
      canvas.text(advantage ? signed(advantage, 1) : '0', left, 3.64, 0.73, 0.34,
        {fontSize: 17, bold: true, align: 'center'});
    });
    canvas.text('Group mean ' + avg, x + 0.22, 4.12, 5.35, 0.30,
      {fontSize: 13, color: colors.gray});
    canvas.text(conclusion, x + 0.22, 4.58, 5.43, 0.37,
      {fontSize: 17, bold: true, color: i ? colors.gray : colors.student});
  }));
  canvas.within('Teacher signal', () => {
    canvas.shape('rect', M, 5.65, W - 2 * M, 0.73, colors.greenBg);
    canvas.text('A privileged teacher can still score the same sampled tokens.',
      M + 0.22, 5.77, 11.60, 0.43, {fontSize: 20, color: colors.teacher, bold: true});
  });
  note(canvas, 'Uniform success also gives zero group-relative advantages. The utility of the auxiliary signal depends on the task.', 6.86);
}

function progression(canvas) {
  const descriptions = {
    Control: ['Dr. GRPO', 'Difficulty'],
    A: ['+ ungated OPSD', 'Difficulty'],
    B: ['+ gated OPSD', 'Difficulty'],
    C: ['+ gated OPSD', 'RL alignment'],
    D: ['+ gated OPSD', 'RL + OPSD alignment'],
  };
  canvas.within('Configuration progression', () => {
    methods.slice(1).forEach((method, i) => {
      const x = M + i * 2.50;
      canvas.shape('rect', x, 2.14, 2.04, 2.59, colors.light, {border: colors.grid, weight: 0.7});
      canvas.shape('rect', x, 2.14, 2.04, 0.075, colors[method]);
      canvas.text(method, x + 0.12, 2.30, 1.81, 0.47, {fontSize: 25, bold: true});
      canvas.text('Student', x + 0.12, 3.06, 1.81, 0.20, {fontSize: 11, color: colors.gray});
      canvas.text(descriptions[method][0], x + 0.12, 3.31, 1.81, 0.26, {fontSize: 14, bold: true});
      canvas.text('Proposer reward', x + 0.12, 3.85, 1.81, 0.20, {fontSize: 11, color: colors.gray});
      canvas.text(descriptions[method][1], x + 0.12, 4.07, 1.82, 0.52,
        {fontSize: 14, bold: true, valign: 'top', wrap: true});
      if (i < 4) path(canvas, [[x + 2.04, 3.43], [x + 2.50, 3.43]], 'data');
    });
  });
  comparisonLabels(canvas, M, 5.23, W - 2 * M);
  note(canvas, 'All five methods train with Dr. GRPO. All use a self-play proposer.');
}

function columns(canvas, r, rows, options) {
  const {id, high, ticks, digits = 1, font = 12, label, showSeeds = false, percent = false} = options;
  const map = axis(canvas, r, {high, ticks, label, id, font, percent});
  const spacing = r.w / rows.length;
  for (const [i, row] of rows.entries()) {
    const x = r.x + spacing * (i + 0.5);
    const top = map.y(row.value);
    const bw = Math.min(spacing * 0.57, 1.06);
    if (row.value > 0) {
      const name = canvas.shape('rect', x - bw / 2, top, bw, map.bottom - top,
        row.color, {id: id + ' bar ' + i});
      canvas.record(name, row.value, map.scale, true, 'top');
      canvas.record(name, 0, map.scale, true, 'bottom');
    } else {
      const name = canvas.line(x - bw / 2, top, x + bw / 2, top, row.color, 2.4, {id: id + ' zero ' + i});
      canvas.record(name, 0, map.scale, true, 'top');
    }
    const seedValues = showSeeds ? seeds.map((seed) => row.seeds[seed]) : [];
    for (const [j, seedValue] of seedValues.entries()) {
      const marker = canvas.marker(j ? 'rect' : 'ellipse', x + (j ? 0.10 : -0.10), map.y(seedValue), 0.105,
        j ? colors.ink : colors.white, {border: j ? colors.white : colors.ink, weight: 0.95,
          id: id + ' marker ' + i + ' ' + seeds[j]});
      canvas.record(marker, seedValue, map.scale, true, 'center_y');
    }
    const highest = map.y(Math.max(row.value, ...seedValues));
    const labelPos = row.value === 0 ? top - 0.37 : highest - 0.31;
    const annotation = row.annotation ?? (percent ? pct(row.value, digits) : f(row.value, digits));
    const valueBox = canvas.text(annotation, x - spacing / 2, labelPos, spacing, 0.24,
      {fontSize: font + 1, bold: true, align: 'center', id: id + ' value ' + i});
    canvas.checkText(valueBox, annotation);
    canvas.text(row.label, x - spacing / 2, map.bottom + 0.12, spacing, row.detail ? 0.22 : 0.30,
      {fontSize: font, bold: true, align: 'center'});
    if (row.detail) {
      canvas.text(row.detail, x - spacing / 2, map.bottom + 0.39, spacing, 0.22,
        {fontSize: font - 1, color: colors.gray, align: 'center'});
    }
  }
}

function primaryPlot(canvas, x, y, w, h, compact) {
  canvas.within('Primary accuracy chart', () => {
    const r = card(x + 0.54, y + 0.59, w - 0.63, h - 1.41);
    columns(canvas, r, methods.map((m) => ({
      label: m, value: data.primary[m].mean, seeds: data.primary[m].seeds, color: colors[m],
    })), {id: 'Primary', high: 60, ticks: compact ? [0, 20, 40, 60] : [0, 10, 20, 30, 40, 50, 60],
      label: 'Held-out repair accuracy (%)', showSeeds: true, percent: true, font: compact ? 11 : 13});
    seedLegend(canvas, x + w - 2.05, y + 0.225, compact ? 10.5 : 12);
    note(canvas, '64 held-out single-bug repair tasks', y + h - 0.30, x + 0.54, w - 0.63);
  });
}

function primaryCallouts(canvas, x, y, w, font = 17) {
  canvas.within('Primary contrasts', () => {
    ['B − A', 'B − Control'].forEach((contrast, i) => {
      const text = contrast + '   ' + signed(data.contrasts[contrast].mean) + ' pp';
      const left = x + i * w / 2;
      const box = canvas.text(text, left, y, w / 2 - 0.08, 0.35, {fontSize: font, bold: true, color: colors.teacher});
      canvas.checkText(box, text);
    });
  });
}

function forest(canvas) {
  canvas.within('Paired contrasts forest plot', () => {
    const x0 = 3.0, plotW = 7.12, low = -12, high = 24, top = 2.06, bottom = 5.98;
    const scale = [x0, plotW, low, high];
    const x = (v) => x0 + plotW * (v - low) / (high - low);
    const ticks = [-10, 0, 10, 20];
    (geometry[canvas.key] ??= {}).Forest = {low, high, ticks};
    ticks.forEach((tick) => {
      const line = canvas.line(x(tick), top, x(tick), bottom, tick ? colors.grid : colors.gray,
        tick ? 0.7 : 1.35, {id: 'Forest grid ' + tick});
      canvas.record(line, tick, scale, false, 'left');
      canvas.text(tick < 0 ? '−' + Math.abs(tick) : String(tick),
        x(tick) - 0.28, bottom + 0.10, 0.56, 0.23, {fontSize: 12, align: 'center'});
    });
    canvas.text('Difference (percentage points)', x0, 6.38, plotW, 0.30,
      {fontSize: 14, align: 'center', color: colors.gray});
    canvas.text('Mean  [95% interval]', 10.29, 1.68, 2.37, 0.30, {fontSize: 14, bold: true});
    Object.entries(data.contrasts).forEach(([label, row], i) => {
      const y = 2.29 + i * 0.63;
      const color = label.startsWith('B −') ? colors.teacher : colors.gray;
      const line = canvas.line(x(row.low), y, x(row.high), y, color, 2, {id: 'CI ' + i});
      canvas.line(x(row.low), y - 0.09, x(row.low), y + 0.09, color, 1.2);
      canvas.line(x(row.high), y - 0.09, x(row.high), y + 0.09, color, 1.2);
      const point = canvas.marker('ellipse', x(row.mean), y, 0.15, color, {id: 'Mean ' + i});
      canvas.record(line, row.low, scale, false, 'left');
      canvas.record(line, row.high, scale, false, 'right');
      canvas.record(point, row.mean, scale, false, 'center_x');
      canvas.text(label, 0.72, y - 0.16, 2.12, 0.32, {fontSize: 16, bold: true});
      const annotation = signed(row.mean) + '   [' + signed(row.low) + ', ' + signed(row.high) + ']';
      const box = canvas.text(annotation, 10.29, y - 0.16, 2.40, 0.32, {fontSize: 12, color});
      canvas.checkText(box, annotation);
    });
  });
  note(canvas, 'Conditional on two observed trained checkpoints per method. Training-seed uncertainty is not captured.');
}

function sparsityPlot(canvas, x, y, w, h, compact) {
  const all = data.outcomes.all;
  canvas.within('Gradient sparsity chart', () => {
    const r = card(x + 0.52, y + 0.72, w - 0.64, h - 1.70);
    columns(canvas, r, ['C', 'D'].map((arm) => ({
      label: arm === 'C' ? 'C · RL only' : 'D · RL + gated OPSD',
      value: 100 * all[arm] / all.count, color: colors[arm], detail: all[arm] + ' / ' + all.count,
    })), {id: 'Sparsity', high: 75, ticks: [0, 25, 50, 75], label: 'Near-zero candidate gradients (%)',
      percent: true, font: compact ? 11 : 13});
    note(canvas, all.count + ' paired candidate diagnostic records',
      y + h - 0.26, x + 0.52, w - 0.55);
  });
}

function sparsityDetail(canvas) {
  const all = data.outcomes.all;
  sparsityPlot(canvas, 0.66, 1.48, 5.72, 4.59, true);
  const headers = ['Rollout group', 'Candidates', 'C near-zero', 'D near-zero', 'D cosine > 0'];
  const rows = [headers.map((text) => ({text, options: {bold: true, fontSize: 12, fill: colors.ink, color: colors.white}}))];
  const values = [
    ['All failed', 'all_failed'], ['Mixed', 'mixed'], ['All successful', 'all_successful'], ['Total', 'all'],
  ];
  values.forEach(([label, key]) => {
    const r = data.outcomes[key];
    rows.push([label, r.count, r.C, r.D, r.positive_d].map((value) => ({
      text: String(value), options: key === 'all_failed' ? {fill: colors.greenBg, bold: true} : {},
    })));
  });
  canvas.slide.addTable(rows, {x: 6.46, y: 1.79, w: 6.14, h: 2.5, rowH: 0.49,
    colW: [1.55, 1.18, 1.13, 1.13, 1.15], fontFace: 'Arial', fontSize: 13,
    color: colors.ink, border: {type: 'solid', pt: 0.6, color: colors.grid}, margin: [1, 6, 1, 6],
    valign: 'middle', autoPage: false, objectName: 'Paired diagnostics by rollout outcome'});
  canvas.within('Mechanism interpretation', () => {
    const failed = data.outcomes.all_failed;
    canvas.text(failed.count + ' of ' + failed.count + ' all-failed groups recovered a nonzero gradient.',
      6.46, 4.49, 6.12, 0.29, {fontSize: 15, bold: true});
    canvas.text('All ' + failed.positive_d + ' also had positive reference cosine under D.',
      6.46, 4.92, 6.12, 0.29, {fontSize: 15, bold: true});
    canvas.text('Most recovered gradients were from all-successful groups.',
      6.46, 5.35, 6.12, 0.31, {fontSize: 13, color: colors.gray});
    canvas.text('Gradient availability and reference alignment are distinct from downstream utility.',
      0.66, 6.19, 12.0, 0.39, {fontSize: 18, bold: true});
  });
  note(canvas, 'Matched candidate tasks, sampled trajectories, reference directions, and model snapshots.');
  if (all.count !== values.slice(0, 3).reduce((sum, [, key]) => sum + data.outcomes[key].count, 0)) {
    throw new Error('Unmatched gradient subgroup totals');
  }
}


function horizontalAxis(canvas, r, low, high, ticks, id, label, font = 12) {
  const scale = [r.x, r.w, low, high];
  const x = (value) => r.x + r.w * (value - low) / (high - low);
  ticks.forEach((tick) => {
    const name = canvas.line(x(tick), r.y + r.h, x(tick), r.y + r.h + 0.065,
      colors.gray, 0.8, {id: id + ' tick ' + tick});
    canvas.record(name, tick, scale, false, 'left');
    canvas.text(tick < 0 ? '−' + Math.abs(tick) : String(tick),
      x(tick) - 0.28, r.y + r.h + 0.11, 0.56, 0.20, {fontSize: font, align: 'center', color: colors.gray});
  });
  canvas.text(label, r.x, r.y + r.h + 0.43, r.w, 0.24, {fontSize: font + 1, align: 'center'});
  (geometry[canvas.key] ??= {})[id] = {low, high, ticks};
  return {x, scale};
}

function trend(canvas, points, axX, axY, color, id, {width = 1.8, dash, marker} = {}) {
  for (let i = 1; i < points.length; i += 1) {
    const [xa, ya] = points[i - 1];
    const [xb, yb] = points[i];
    const segment = canvas.line(axX.x(xa), axY.y(ya), axX.x(xb), axY.y(yb), color, width,
      {dash, id: id + ' segment ' + i});
    canvas.record(segment, xa, axX.scale, false, 'left');
    canvas.record(segment, xb, axX.scale, false, 'right');
    canvas.record(segment, Math.max(ya, yb), axY.scale, true, 'top');
    canvas.record(segment, Math.min(ya, yb), axY.scale, true, 'bottom');
  }
  if (marker) points.forEach(([x, y], i) => {
    const point = canvas.marker(marker, axX.x(x), axY.y(y), 0.09, color, {id: id + ' point ' + i});
    canvas.record(point, x, axX.scale, false, 'center_x');
    canvas.record(point, y, axY.scale, true, 'center_y');
  });
}

function gateStrength(canvas) {
  canvas.within('Sigmoid gate plot', () => {
    canvas.text('Token weighting', M, 1.55, 5.87, 0.35, {fontSize: 20, bold: true});
    const r = card(1.13, 2.46, 5.06, 2.84);
    const axY = axis(canvas, r, {high: 1, ticks: [0, 0.25, 0.5, 0.75, 1], label: 'Token weight',
      id: 'Gate weight'});
    const gate = data.illustration.gate_plot;
    const low = gate.min_log_probability_gap, high = gate.max_log_probability_gap;
    const axX = horizontalAxis(canvas, r, low, high, [-5, -2.5, 0, 2.5, 5],
      'Gate gap', 'Teacher − frozen student log probability');
    canvas.line(axX.x(0), r.y, axX.x(0), r.y + r.h, colors.gray, 0.65, {dash: 'dash'});
    const samples = Array.from({length: Math.round((high - low) / gate.step) + 1}, (_, i) => {
      const x = low + i * gate.step;
      return [x, 1 / (1 + Math.exp(-x))];
    });
    trend(canvas, [[low, 1], [high, 1]], axX, axY, colors.A, 'Ungated', {width: 2.2, dash: 'dash'});
    trend(canvas, samples, axX, axY, colors.B, 'Gated', {width: 2.8});
    canvas.text('Ungated  w = 1', 1.29, 2.51, 2.56, 0.28, {fontSize: 13, bold: true, color: '8E5C00'});
    canvas.text('Gated  w = sigmoid(Δ)', 3.81, 3.07, 2.30, 0.27,
      {fontSize: 12, bold: true, color: colors.teacher, align: 'right'});
    canvas.text('Lower weight on teacher rejection', 0.69, 6.18, 2.84, 0.25,
      {fontSize: 11, color: colors.gray});
    canvas.text('Higher weight on relative endorsement', 3.55, 6.18, 2.73, 0.25,
      {fontSize: 11, color: colors.gray, align: 'right'});
  });
  canvas.within('Observed gradient ratios', () => {
    canvas.text('Observed auxiliary gradient strength', 6.89, 1.55, 5.81, 0.35, {fontSize: 20, bold: true});
    const r = card(7.40, 2.46, 5.05, 2.84);
    const ay = axis(canvas, r, {high: 1, ticks: [0, 0.25, 0.5, 0.75, 1],
      label: 'Median weighted OPSD / RL gradient norm', id: 'Gradient ratios'});
    seeds.forEach((seed, i) => {
      const center = r.x + r.w * (i + 0.5) / seeds.length;
      ['A', 'B'].forEach((method, j) => {
        const value = data.strength[seed][method];
        const x = center + (j ? 0.42 : -0.42);
        const y = ay.y(value);
        const bar = canvas.shape('rect', x - 0.28, y, 0.56, ay.bottom - y, colors[method],
          {id: 'Strength ' + seed + ' ' + method});
        canvas.record(bar, value, ay.scale, true, 'top');
        canvas.record(bar, 0, ay.scale, true, 'bottom');
        canvas.text(f(value, 3), x - 0.40, y - 0.29, 0.80, 0.21, {fontSize: 13, bold: true, align: 'center'});
        canvas.text(method + (j ? ' · Gated' : ' · Ungated'), x - 0.47, ay.bottom + 0.10, 0.94, 0.22,
          {fontSize: 10, align: 'center'});
      });
      canvas.text(String(seed), center - 0.44, ay.bottom + 0.40, 0.88, 0.28, {fontSize: 13, bold: true, align: 'center'});
    });
    const reductions = seeds.map((seed) => 100 * (1 - data.strength[seed].B / data.strength[seed].A));
    canvas.text('About ' + f(Math.min(...reductions), 0) + '–' + f(Math.max(...reductions), 0)
      + '% lower under B across the two seeds', 6.89, 6.18, 5.72, 0.25, {fontSize: 14, bold: true});
  });
  note(canvas, 'The observed magnitude and token selectivity both changed. A strength-matched ungated arm would help separate them.');
}

function budgetPlot(canvas, x, y, w, h, compact) {
  canvas.within('Inference cap sensitivity chart', () => {
    const r = card(x + 0.56, y + 0.62, w - 0.67, h - 1.50);
    columns(canvas, r, Object.values(data.budget).map((row, i) => ({
      label: row.cap.toLocaleString('en-US') + ' tokens',
      value: row.contrast, color: i ? colors.Control : colors.B, annotation: signed(row.contrast) + ' pp',
    })), {id: 'Budget contrast', high: 12, ticks: [0, 4, 8, 12],
      label: 'B − Control (percentage points)', font: compact ? 11 : 14});
    note(canvas, 'Advertised per-turn generation cap', y + h - 0.31, x + 0.56, w - 0.67);
  });
}

function budgetDetails(canvas) {
  const {original, relaxed} = data.budget;
  budgetPlot(canvas, 0.69, 1.60, 5.47, 4.49, true);
  const rows = [['Method', '4,096 tokens/turn', '6,144 tokens/turn'].map((text) => ({
    text, options: {bold: true, fill: colors.ink, color: colors.white},
  }))];
  methods.forEach((method) => rows.push([
    {text: method, options: {fill: tint[method] || colors.light, bold: true}},
    {text: pct(original.means[method], 2)}, {text: pct(relaxed.means[method], 2)},
  ]));
  canvas.slide.addTable(rows, {x: 6.52, y: 1.76, w: 6.10, h: 3.15, rowH: 0.45,
    colW: [1.54, 2.28, 2.28], fontFace: 'Arial', fontSize: 15, color: colors.ink,
    border: {type: 'solid', pt: 0.55, color: colors.grid}, margin: [1, 8, 1, 8],
    valign: 'middle', autoPage: false, objectName: 'Mean accuracy by generation cap'});
  canvas.within('Matched inference findings', () => {
    canvas.text('Both caps verified ' + original.verified + '/' + original.count + ' repairs in aggregate.',
      6.52, 5.07, 6.12, 0.30, {fontSize: 15, bold: true});
    const runtime = 100 * (relaxed.seconds / original.seconds - 1);
    canvas.text('Mean runtime per outcome  ' + f(original.seconds) + ' s → ' + f(relaxed.seconds)
      + ' s  (+' + f(runtime) + '%)', 6.52, 5.48, 6.12, 0.32, {fontSize: 14});
  });
  note(canvas, 'Same checkpoints, tasks, other episode limits, sampler and verifier. The changed token cap appears in the prompt.', 6.85);
}

function transferPanels(canvas, x, y, w, h, {compact = false, combined = false} = {}) {
  const showSeeds = !compact && !combined;
  const order = showSeeds ? methods : ['Control', 'A', 'B'];
  const gap = combined ? 0.22 : 0.28;
  const pw = (w - gap) / 2;
  const entries = [
    ['ood_source', 'Source shift', '17 BigCodeBench-derived single-bug repairs'],
    ['ood_complexity', 'Complexity shift', '32 LiveCodeBench-derived two-bug repairs'],
  ];
  entries.forEach(([cohort, title, subtitle], i) => canvas.within(title + ' chart', () => {
    const left = x + i * (pw + gap);
    canvas.text(title, left, y, pw, 0.31, {fontSize: combined ? 14 : 19, bold: true});
    if (combined) {
      canvas.text(i ? '32 two-bug repairs' : '17 single-bug repairs', left, y + 0.36, pw, 0.21,
        {fontSize: 11, color: colors.gray});
    } else {
      canvas.text(subtitle, left, y + 0.38, pw, 0.29, {fontSize: 14, color: colors.gray});
    }
    const r = card(left + (combined ? 0.46 : 0.48), y + 1.09, pw - (combined ? 0.49 : 0.56), h - 1.64);
    columns(canvas, r, order.map((method) => ({
      label: method, value: data.transfer[cohort][method].mean,
      seeds: data.transfer[cohort][method].seeds, color: colors[method],
    })), {id: title, high: 100, ticks: [0, 25, 50, 75, 100], label: combined ? undefined : 'Repair accuracy (%)',
      percent: true, showSeeds, font: combined ? 11 : 12});
  }));
  if (showSeeds) canvas.within('Transfer legend', () => seedLegend(canvas, x + w - 2.0, y - 0.37, 11));
}

function development(canvas, bySeed) {
  const selected = bySeed ? seeds : [null];
  const pieces = bySeed ? [[1.15, 5.11], [7.47, 5.11]] : [[1.15, 11.34]];
  const style = {
    Control: {dash: 'dash', marker: 'ellipse'}, A: {dash: 'dash', marker: 'rect'},
    B: {marker: 'ellipse'}, C: {marker: 'triangle'}, D: {marker: 'diamond'},
  };
  selected.forEach((seed, j) => canvas.within(seed ? 'Development seed ' + seed : 'Mean development curves', () => {
    const [left, width] = pieces[j];
    const r = card(left, bySeed ? 2.37 : 1.91, width, bySeed ? 3.27 : 3.73);
    const tag = String(seed || 'mean');
    const ay = axis(canvas, r, {high: 75, ticks: [0, 15, 30, 45, 60, 75], label: 'Development repair accuracy (%)',
      id: 'Development accuracy ' + tag, percent: true});
    const ax = horizontalAxis(canvas, r, 0, 512, data.episodes, 'Episodes ' + tag, 'Attempted student episodes');
    if (seed) canvas.text('Seed ' + seed, left, 1.66, width, 0.31, {fontSize: 18, bold: true});
    for (const method of methods.slice(1)) {
      const row = data.curves[method];
      const scores = seed ? row.seeds[seed] : row.mean;
      trend(canvas, data.episodes.map((episode, i) => [episode, scores[i]]),
        ax, ay, colors[method], method, style[method]);
    }
  }));
  canvas.within('Development method legend', () => {
    methods.slice(1).forEach((method, i) => {
      const x = 3.36 + i * 1.38;
      const y = 6.58;
      canvas.line(x, y + 0.10, x + 0.30, y + 0.10, colors[method], 1.8, {dash: style[method].dash});
      canvas.marker(style[method].marker, x + 0.15, y + 0.10, 0.09, colors[method]);
      canvas.text(method, x + 0.38, y, 0.91, 0.20, {fontSize: 12});
    });
  });
  note(canvas, '24 repeatedly monitored development tasks. Each run completed ' + data.steps.join('–') + ' optimizer updates.', 7.02);
}

function miniTitle(canvas, label, x, y, w) {
  canvas.text(label, x, y, w, 0.29, {fontSize: 18, bold: true});
}

function combinedMethod(canvas) {
  frameworkCompact(canvas, 0.65, 0.97, 12.00, true);
  configTable(canvas, 0.65, 4.41, 7.65, true);
  canvas.within('C and D candidate equations', () => {
    miniTitle(canvas, 'Candidate gradient', 8.61, 4.44, 4.06);
    equations(canvas, 8.61, 4.88, 4.06, true);
    canvas.text('Same training-reference CE direction', 8.62, 5.92, 4.03, 0.24, {fontSize: 12});
  });
  note(canvas, 'Qwen3.5-4B · Shared rank-32 LoRA · Adapted PDB · 5 methods × 2 seeds × 512 attempted student episodes',
    6.91);
}

function combinedResults(canvas) {
  canvas.within('Panel labels', () => {
    miniTitle(canvas, 'Held-out repair accuracy', 0.67, 1.33, 6.61);
    miniTitle(canvas, 'Paired gradient sparsity', 7.57, 1.33, 5.03);
  });
  primaryPlot(canvas, 0.67, 1.65, 6.64, 4.62, true);
  sparsityPlot(canvas, 7.54, 1.52, 5.09, 4.91, true);
  primaryCallouts(canvas, 1.21, 6.51, 5.74, 15);
  const all = data.outcomes.all;
  canvas.within('Sparsity result', () => {
    canvas.text(pct(100 * all.C / all.count) + ' → ' + pct(100 * all.D / all.count),
      8.05, 6.42, 4.55, 0.48, {fontSize: 26, bold: true});
  });
}

function combinedDiscussion(canvas) {
  canvas.within('Panel labels', () => {
    miniTitle(canvas, 'Inference budget sensitivity', 0.66, 1.42, 5.10);
    miniTitle(canvas, 'Independent transfer', 6.00, 1.42, 6.62);
  });
  budgetPlot(canvas, 0.66, 1.87, 5.10, 4.16, true);
  transferPanels(canvas, 6.00, 1.69, 6.61, 4.02, {combined: true});
  note(canvas, 'BigCodeBench-derived and LiveCodeBench-derived repair cohorts', 5.97, 6.00, 6.6);
  canvas.within('Discussion caveat', () => {
    canvas.text('Gating also changed effective auxiliary gradient strength.',
      0.66, 6.60, 11.94, 0.37, {fontSize: 17, bold: true});
  });
}

const figure = (id, title, destination, variant, files, draw, opts = {}) => (
  {id, title, destination, variant, files, draw, ...opts}
);


function refinedMotivation(c) {
  const ink='1F2937', muted='64748B', xs=[0.64,4.74,8.84], y=1.40, w=3.85;
  function panel(x,title,sub,accent) {
    c.shape('roundRect',x,y,w,5.60,'F8FAFC',{border:'CBD5E1',weight:0.9});
    c.text(title,x+0.23,y+0.22,w-0.46,0.40,{fontSize:22,bold:true,color:ink});
    c.text(sub,x+0.23,y+0.70,w-0.46,0.27,{fontSize:13,color:muted});
  }
  function line(x1,y1,x2,y2,color='64748B',arrow=false,width=1.5) {
    c.line(x1,y1,x2,y2,color,width,{arrow,connector:true});
  }
  c.within('Absolute Zero',()=>{
    const x=xs[0]; panel(x,'Absolute Zero','2025  ·  Self-play','E69F00');
    for(const [dx,label] of [[0.31,'Proposer'],[2.32,'Solver']]){
      c.shape('roundRect',x+dx,2.80,1.22,0.67,'F1F8FC',{border:'0072B2',weight:1});
      c.text(label,x+dx,2.80,1.22,0.67,{fontSize:17,bold:true,color:ink,align:'center'});
    }
    line(x+1.53,3.13,x+2.32,3.13,'64748B',true);
    line(x+2.93,3.47,x+2.93,3.92); line(x+2.93,3.92,x+0.92,3.92);
    line(x+0.92,3.92,x+0.92,3.47,'64748B',true);
    c.text('Difficulty reward',x+0.35,4.17,3.15,0.36,{fontSize:18,bold:true,color:ink,align:'center'});
    c.text('Generates adaptive training tasks.',x+0.24,5.08,3.40,0.34,{fontSize:15,color:ink});
    c.text('Difficulty is an imperfect proxy\nfor training utility.',x+0.24,5.60,3.40,0.64,
      {fontSize:14,color:muted,wrap:true,valign:'top'});
  });
  c.within('CompassPlay',()=>{
    const x=xs[1]; panel(x,'CompassPlay','2026  ·  Gradient alignment','0072B2');
    const ox=x+0.62,oy=4.25;
    line(ox,oy,ox,2.71,'94A3B8'); line(ox,oy,x+3.30,oy,'94A3B8');
    line(ox,oy,x+2.49,2.93,'0072B2',true,3); line(ox,oy,x+2.95,3.49,'009E73',true,3);
    c.text('reference',x+2.25,2.55,1.22,0.28,{fontSize:13,bold:true,color:'0072B2'});
    c.text('candidate',x+2.39,3.16,1.18,0.28,{fontSize:13,bold:true,color:'009E73'});
    c.text('CE gradient alignment',x+0.25,4.45,3.35,0.35,{fontSize:17,bold:true,color:ink,align:'center'});
    c.text('Rewards useful gradient directions.',x+0.24,5.08,3.40,0.34,{fontSize:15,color:ink});
    c.text('Our study scores RL and hybrid\ncandidate gradients.',x+0.24,5.60,3.40,0.64,
      {fontSize:14,color:muted,wrap:true,valign:'top'});
  });
  c.within('SDAR',()=>{
    const x=xs[2]; panel(x,'SDAR','2026  ·  Gated OPSD','009E73');
    for(let i=0;i<6;i++){
      const xx=x+0.32+i*0.54, h=[0.22,0.46,0.32,0.18,0.52,0.28][i];
      c.shape('roundRect',xx,2.83,0.40,0.48,'F1F5F9',{border:'94A3B8',weight:1});
      line(xx+0.20,3.37,xx+0.20,3.63,'8997A9');
      c.shape('roundRect',xx,4.17-h,0.40,h,i===1||i===4?'009E73':'CBD5E1');
    }
    c.text('Token-level guidance',x+0.25,4.45,3.35,0.35,{fontSize:17,bold:true,color:ink,align:'center'});
    c.text('Adds gated teacher feedback.',x+0.24,5.08,3.40,0.34,{fontSize:15,color:ink});
    c.text('Can this feedback also improve\nproposer task valuation?',x+0.24,5.60,3.40,0.64,
      {fontSize:14,color:muted,wrap:true,valign:'top'});
  });
}


function simpleMethod(c) {
  const ink='1F2937', blue='0072B2', green='009E73', orange='C77700', gray='64748B';
  function node(x,y,w,h,title,detail,color,bg) {
    c.shape('roundRect',x,y,w,h,bg,{border:color,weight:1.5, radius:0.12});
    c.text(title,x+0.12,y+0.13,w-0.24,0.34,{fontSize:19,bold:true,color:ink,align:'center'});
    c.text(detail,x+0.12,y+0.56,w-0.24,0.28,{fontSize:13,color:ink,align:'center'});
  }
  function arrow(x1,y1,x2,y2,color=gray,dash) {
    c.line(x1,y1,x2,y2,color,1.55,{arrow:true,dash,connector:true});
  }
  c.within('Repair and training loop',()=>{
    node(0.71,1.66,2.45,1.05,'Correct program','Training parent',gray,'F6F8FB');
    node(0.71,3.22,2.45,1.05,'Proposer','Introduces a bug',blue,'F1F8FC');
    node(4.08,3.22,2.45,1.05,'Student','4 repair trajectories',blue,'F1F8FC');
    node(7.45,3.22,2.45,1.05,'Verifier','Binary reward',orange,'FFF8ED');
    node(4.08,1.66,2.45,1.05,'Self-teacher','Correct repair',green,'EFF9F5');
    node(4.08,5.07,3.15,1.05,'Student objective','Dr. GRPO + optional OPSD',gray,'F6F8FB');
    node(0.71,5.07,2.45,1.05,'Proposer reward','Difficulty or alignment',gray,'F6F8FB');
    node(10.37,3.22,2.18,1.05,'Shared LoRA','Proposer + student',gray,'F6F8FB');
    arrow(1.94,2.71,1.94,3.22); arrow(3.16,3.745,4.08,3.745);
    arrow(6.53,3.745,7.45,3.745); arrow(3.16,2.18,4.08,2.18,green,'dash');
    arrow(5.30,3.22,5.30,2.71,gray);
    c.line(6.53,2.18,7.02,2.18,green,1.4,{dash:'dash',connector:true});
    c.line(7.02,2.18,7.02,5.07,green,1.4,{dash:'dash',arrow:true,connector:true});
    c.text('token scores',7.12,2.78,1.05,0.21,{fontSize:11,color:green});
    arrow(5.30,4.27,5.30,5.07);
    arrow(8.67,4.27,8.67,5.58,orange); arrow(8.67,5.58,7.23,5.58,orange);
    arrow(4.08,5.59,3.16,5.59); arrow(1.94,5.07,1.94,4.27);

    c.text('Buggy code',3.18,3.38,0.85,0.18,{fontSize:10,color:gray,align:'center'});
    c.text('Training only',5.53,1.39,1.15,0.20,{fontSize:11,color:green,align:'center'});
  });
  c.within('Methodology caption',()=>{
    c.text('Teacher scores the student’s sampled tokens using the correct repair.',
      0.72,6.62,11.90,0.25,{fontSize:13,color:gray});
  });
}

function simpleObjectives(c) {
  const ink='1F2937', gray='64748B', blue='0072B2', green='009E73';
  function box(x,y,w,h,heading,sub,color,bg) {
    c.shape('roundRect',x,y,w,h,bg,{border:color,weight:1.5});
    c.text(heading,x+0.12,y+0.12,w-0.24,0.34,{fontSize:18,bold:true,color:ink,align:'center'});
    c.text(sub,x+0.10,y+0.55,w-0.20,0.25,{fontSize:13,color:ink,align:'center'});
  }
  c.within('Candidate gradient comparison',()=>{
    c.text('Student objective',0.80,1.55,4.0,0.32,{fontSize:18,bold:true,color:ink});
    box(0.80,2.04,3.65,1.07,'Dr. GRPO + gated OPSD','Methods B, C and D',blue,'F1F8FC');
    c.text('Proposer reward',5.17,1.55,4.0,0.32,{fontSize:18,bold:true,color:ink});
    box(5.17,2.04,3.14,1.07,'Difficulty','Method B',gray,'F6F8FB');
    box(5.17,3.49,3.14,1.07,'RL gradient','Method C',blue,'F1F8FC');
    box(5.17,4.94,3.14,1.07,'RL + gated OPSD','Method D',green,'EFF9F5');
    box(9.25,4.21,3.23,1.07,'Reference gradient','Training repair examples',gray,'F6F8FB');
    for(const yy of [4.025,5.475]){
      c.line(8.31,yy,8.75,yy,gray,1.4,{connector:true});
      c.line(8.75,yy,8.75,4.745,gray,1.4,{connector:true});
    }
    c.line(8.75,4.745,9.25,4.745,gray,1.4,{connector:true});
    c.text('cosine',8.43,3.58,0.84,0.25,{fontSize:12,color:gray,align:'center'});
    c.line(4.45,2.57,5.17,2.57,gray,1.4,{arrow:true,connector:true});
    c.text('Same reference direction for C and D',5.20,6.43,7.14,0.29,{fontSize:14,color:gray});
  });
}

const library = [
  figure('3C', 'Gradient-guided self-play with gated OPSD', 3, 'simple white', [sources.methods, sources.report], simpleMethod, {framework: true}),
  figure('4D', 'Student objective and proposer reward', 3, 'simple white', [sources.methods, sources.design], simpleObjectives),
  figure('1B', 'From self-play to gated distillation', 2, 'refined white', [...papers, sources.methods], refinedMotivation),
  figure('1', 'Three ideas behind gradient-guided self-play', 2, 'compact', [...papers, sources.methods],
    relatedWork, {subtitle: 'Executable feedback, task valuation, and privileged guidance'}),
  figure('2', 'Why group-relative RL gradients vanish', 2, 'compact', [sources.methods, sources.examples],
    rlExample, {subtitle: 'Dr. GRPO centers the binary rewards of four student rollouts.'}),
  figure('3A', 'Proposer, student, teacher, and verifier', 3, 'compact', [sources.methods, sources.report],
    (c) => {
      frameworkCompact(c, M, 1.36, W - 2 * M, false);
      note(c, 'The student sees only buggy code and repair instructions. Each trajectory can include edits and public test calls.', 6.37);
      note(c, 'The teacher receives the correct repair during training and scores the student’s actual sampled tokens.', 6.70);
    }, {framework: true, subtitle: 'One shared adapter plays both trainable roles.'}),
  figure('3B', 'Training and proposer reward pathways', 'Q&A', 'detailed', [sources.methods, sources.report],
    frameworkTechnical, {framework: true, subtitle: 'Separate training-only context and reference gradients from student inference.'}),
  figure('4A', 'Experimental configurations', 3, 'table', [sources.design, sources.methods],
    (c) => {
      configTable(c, M, 1.63, W - 2 * M, false);
      comparisonLabels(c, M, 5.43, W - 2 * M);
      note(c, 'Control uses verifier-driven RL with a difficulty-based self-play proposer.');
    }, {native_tables: 1}),
  figure('4B', 'What changes between methods', 3, 'progression', [sources.design, sources.methods], progression),
  figure('4C', 'Objectives, token weights, and proposer scores', 'Q&A', 'equations',
    [sources.design, sources.methods], mathAsset),
  figure('5A', 'Primary held-out repair accuracy', 4, 'full', [sources.main, sources.contrasts],
    (c) => {
      primaryPlot(c, M, 1.51, W - 2 * M, 4.85, false);
      primaryCallouts(c, 1.18, 6.52, 6.75);
      note(c, 'B leads A and Control in both seeds. C and D reverse order across seeds.', 7.04);
    }, {subtitle: 'Two-seed means and individual checkpoint accuracies'}),
  figure('5B', 'Held-out repair accuracy', 4, 'half-slide', [sources.main, sources.contrasts],
    (c) => {
      primaryPlot(c, 3.39, 1.58, 6.72, 4.20, true);
      primaryCallouts(c, 3.94, 6.06, 6.0, 15);
    }),
  figure('6', 'Paired held-out accuracy contrasts', 'Q&A', 'forest plot', [sources.contrasts, sources.report],
    forest, {subtitle: '95% conditional task-family bootstrap intervals'}),
  figure('7A', 'Gated OPSD recovers candidate gradients', 4, 'headline', [sources.stats, sources.report],
    (c) => {
      sparsityPlot(c, 1.02, 1.73, 7.21, 4.78, false);
      const all = data.outcomes.all;
      c.within('Headline sparsity result', () => {
        c.text(pct(100 * all.C / all.count) + ' → ' + pct(100 * all.D / all.count),
          8.51, 2.90, 4.14, 0.55, {fontSize: 32, bold: true});
        c.text('Downstream utility remains unresolved.', 8.53, 3.62, 3.60, 0.58,
          {fontSize: 16, wrap: true});
      });
    }, {subtitle: 'Paired comparison of RL-only and RL + gated OPSD candidate gradients'}),
  figure('7B', 'Candidate gradient sparsity by rollout outcome', 'Q&A', 'detailed', [sources.stats, sources.report],
    sparsityDetail, {native_tables: 1}),
  figure('8', 'Gating changes token weights and gradient strength', 5, 'two panels',
    [sources.examples, sources.mechanisms, sources.methods, sources.report], gateStrength),
  figure('9A', 'Gated OPSD’s advantage narrows at a higher cap', 5, 'compact', [sources.budget, sources.report],
    (c) => {
      budgetPlot(c, 2.95, 1.62, 7.35, 4.68, false);
      note(c, 'The advertised cap appears in the agent prompt. Checkpoints, tasks, sampler, and other episode limits are matched.');
    }),
  figure('9B', 'Results at both inference budgets', 'Q&A', 'detailed', [sources.budget, sources.stats, sources.report],
    budgetDetails, {native_tables: 1}),
  figure('10A', 'Transfer depends on the task shift', 5, 'compact', [sources.transfer, sources.report],
    (c) => {
      transferPanels(c, M, 1.67, W - 2 * M, 4.70, {compact: true});
      note(c, 'B has the highest observed source mean. Control leads on two-bug repairs, where A has the lowest mean.', 6.72);
      note(c, 'Derived repair benchmarks evaluated on small cohorts.', 7.01);
    }),
  figure('10B', 'Independent repair transfer by seed', 'Q&A', 'detailed', [sources.transfer, sources.report],
    (c) => {
      transferPanels(c, M, 1.66, W - 2 * M, 4.78);
      note(c, 'Derived repair benchmarks at the original 4,096-token per-turn cap. Both panels share a 0–100% scale.');
    }),
  figure('11A', 'Development repair accuracy over training', 'Q&A', 'mean', [sources.stats, sources.report],
    (c) => development(c, false), {subtitle: 'Mean across seeds 2026 and 2027'}),
  figure('11B', 'Development outcomes across seeds', 'Q&A', 'by seed', [sources.stats, sources.report],
    (c) => development(c, true)),
];


function budgetAccuracyComparison(canvas) {
  const panelWidth = 5.69;
  const leftPositions = [0.65, 7.00];
  const rowTop = 2.02;
  const rowHeight = 0.58;
  const plotWidth = 3.88;
  const maximum = 60;
  const labelColors = {Initial:'BFC5CD', Control:'64748B', A:'E69F00', B:'009E73', C:'0072B2', D:'8B5CF6'};

  ['original', 'relaxed'].forEach((mode, panelIndex) => canvas.within(
    mode === 'original' ? '4,096 tokens per turn' : '6,144 tokens per turn', () => {
      const x = leftPositions[panelIndex];
      const dataColumn = x + 1.05;
      const bottom = rowTop + 6 * rowHeight + 0.07;
      const chartScale = [dataColumn, plotWidth, 0, maximum];
      const budget = data.budget[mode];
      canvas.text(budget.cap.toLocaleString('en-US') + ' tokens / turn', x, 1.35,
        panelWidth, 0.36, {fontSize:20, bold:true});
      [0, 20, 40, 60].forEach((tick) => {
        const tx = dataColumn + plotWidth * tick / maximum;
        const grid = canvas.line(tx, rowTop - 0.10, tx, bottom, tick ? colors.grid : colors.gray, 0.7,
          {id:mode + ' grid ' + tick});
        canvas.record(grid, tick, chartScale, false, 'left');
        canvas.text(String(tick) + '%', tx - 0.24, bottom + 0.08, 0.48, 0.22,
          {fontSize:11, color:colors.gray, align:'center'});
      });
      methods.forEach((method, i) => {
        const y = rowTop + i * rowHeight;
        const value = budget.means[method];
        canvas.text(method, x, y, 0.95, 0.32, {fontSize:15, bold:true});
        const bar = canvas.shape('roundRect', dataColumn, y, plotWidth * value / maximum, 0.30,
          labelColors[method], {id:mode + ' ' + method + ' bar'});
        canvas.record(bar, 0, chartScale, false, 'left');
        canvas.record(bar, value, chartScale, false, 'right');
        const label = pct(value, 2);
        const box = canvas.text(label, dataColumn + plotWidth + 0.12, y, 0.67, 0.30,
          {fontSize:13, bold:true, align:'right', id:mode + ' ' + method + ' value'});
        canvas.checkText(box, label);
      });
      const label = 'B − Control   ' + signed(budget.contrast) + ' pp';
      const box = canvas.text(label, x, 6.27, panelWidth, 0.35,
        {fontSize:17, bold:true, color:colors.B});
      canvas.checkText(box, label);
    }
  ));
  note(canvas, 'Mean accuracy across two seeds · 64 held-out repair tasks · Same checkpoints and tasks', 6.94);
}

const panels = [
  figure('D', 'Repair accuracy at two inference budgets', 5, 'side-by-side', [sources.budget, sources.stats, sources.report], budgetAccuracyComparison),
  figure('A', 'Methodology', 3, 'combined', [sources.methods, sources.design, sources.report],
    combinedMethod, {native_tables: 1, framework: true}),
  figure('B', 'Main results', 4, 'combined', [sources.main, sources.contrasts, sources.stats, sources.report],
    combinedResults),
  figure('C', 'Inference budget and transfer', 5, 'combined',
    [sources.budget, sources.transfer, sources.mechanisms, sources.report], combinedDiscussion),
];

const decks = {
  'editable_research_figures.pptx': library,
  'editable_presentation_panels.pptx': panels,
};

function drawDeck(name, figures) {
  const deck = new pptxgen();
  deck.layout = 'LAYOUT_WIDE';
  deck.author = 'Yale CPSC 5880 project';
  deck.title = name === 'editable_research_figures.pptx' ? 'Editable research figures' : 'Editable presentation panels';
  deck.subject = 'Gated on-policy self-distillation in coding-agent self-play';
  deck.theme = {headFontFace: 'Arial', bodyFontFace: 'Arial', lang: 'en-US'};
  const pages = figures.map((figure, i) => {
    const key = name + ':' + (i + 1);
    const slide = deck.addSlide();
    slide.background = {color: colors.white};
    const canvas = new Canvas(slide, key);
    title(canvas, figure.title, figure.subtitle);
    figure.draw(canvas);
    slide.addNotes([
      'Source files and related work', ...figure.files,
      ...(geometry[key] ? ['Charts use editable drawing objects. Source data and build commands accompany the deck.'] : []),
    ]);
    const instructions = [
      'Select a named group in PowerPoint’s Selection Pane to copy it or ungroup to edit its objects.',
      ...(figure.native_tables ? ['Select the native table directly to edit individual cells.'] : []),
      ...(geometry[key] ? ['Move marks and labels as shapes or regenerate from the source data.'] : []),
    ];
    return {
      id: figure.id, title: figure.title, page: i + 1, intended_destination: figure.destination,
      variant: figure.variant, source_files: figure.files, native_tables: figure.native_tables || 0,
      framework: figure.framework || false,
      native_objects: ['editable text', 'shapes and lines', 'groups',
        ...(figure.framework ? ['connectors and arrowheads'] : []),
        ...(figure.native_tables ? ['tables'] : []),
        ...(geometry[key] ? ['shape-based charts'] : [])],
      editing: instructions,
      ...(geometry[key] ? {axes: geometry[key]} : {}),
    };
  });
  return {deck, pages};
}

const built = Object.fromEntries(Object.entries(decks).map(([name, figures]) => [name, drawDeck(name, figures)]));
if (process.argv[2] === '--audit-only') {
  process.stdout.write(JSON.stringify(audit));
} else {
  const sourceFiles = Object.values(sources);
  const manifest = {
    study_source_commit: '4ffe92fb94711388f880e5462eca2cce23b1ad16',
    data_reconciliation: 'The verified numerical values match the requested display precision.',
    canvas_inches: [W, H], font: 'Arial', method_colors: Object.fromEntries(methods.map((m) => [m, '#' + colors[m]])),
    source_sha256: Object.fromEntries(sourceFiles.map((file) =>
      [file, createHash('sha256').update(readFileSync(join(here, file))).digest('hex')])),
    decks: Object.fromEntries(Object.entries(built).map(([name, {pages}]) => [name, pages])),
  };
  const scratch = mkdtempSync(join(tmpdir(), 'selfplay-figures-'));
  try {
    for (const [name, {deck}] of Object.entries(built)) {
      const draft = join(scratch, name);
      await deck.writeFile({fileName: draft, compression: true});
      validate('group', draft, join(here, name));
    }
    writeFileSync(join(here, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n');
  } finally {
    rmSync(scratch, {recursive: true, force: true});
  }
}
