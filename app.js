"use strict";

const hasDOM = typeof document !== "undefined";
const $ = (id) => (hasDOM ? document.getElementById(id) : null);
const svgNS = "http://www.w3.org/2000/svg";
const SERIES = [
  { key: "raw", label: "Raw", color: "var(--ink)" },
  { key: "temperature", label: "Temperature", color: "var(--temp)" },
  { key: "isotonic", label: "Isotonic", color: "var(--iso)" },
  { key: "anchored", label: "Anchored", color: "var(--anchor)" },
];

let data;
let currentAnalysis;
const cache = {};

function clampProbability(value) {
  return Math.min(1 - 1e-12, Math.max(1e-12, value));
}

function binaryNll(yTrue, probability) {
  let total = 0;
  for (let i = 0; i < yTrue.length; i += 1) {
    const p = clampProbability(probability[i]);
    total -= yTrue[i] * Math.log(p) + (1 - yTrue[i]) * Math.log(1 - p);
  }
  return total / yTrue.length;
}

function temperatureScale(probability, temperature) {
  return probability.map((value) => {
    const p = clampProbability(value);
    const logit = Math.log(p / (1 - p)) / temperature;
    return 1 / (1 + Math.exp(-logit));
  });
}

function fitTemperature(probability, yTrue) {
  let left = Math.log(0.05);
  let right = Math.log(20);
  for (let i = 0; i < 80; i += 1) {
    const third = (right - left) / 3;
    const a = left + third;
    const b = right - third;
    const lossA = binaryNll(yTrue, temperatureScale(probability, Math.exp(a)));
    const lossB = binaryNll(yTrue, temperatureScale(probability, Math.exp(b)));
    if (lossA < lossB) right = b;
    else left = a;
  }
  return Math.exp((left + right) / 2);
}

function fitIsotonic(scores, yTrue) {
  const pairs = scores.map((score, i) => ({ score, positives: yTrue[i], count: 1 }));
  pairs.sort((a, b) => a.score - b.score);

  const grouped = [];
  for (const pair of pairs) {
    const last = grouped[grouped.length - 1];
    if (last && last.score === pair.score) {
      last.positives += pair.positives;
      last.count += 1;
    } else {
      grouped.push({ ...pair });
    }
  }

  const blocks = [];
  for (const group of grouped) {
    blocks.push({
      upper: group.score,
      positives: group.positives,
      count: group.count,
      value: group.positives / group.count,
    });
    while (blocks.length > 1 && blocks.at(-2).value > blocks.at(-1).value) {
      const right = blocks.pop();
      const left = blocks.pop();
      const count = left.count + right.count;
      const positives = left.positives + right.positives;
      blocks.push({
        upper: right.upper,
        positives,
        count,
        value: positives / count,
      });
    }
  }
  return blocks;
}

function applyIsotonic(probability, blocks) {
  return probability.map((value) => {
    let left = 0;
    let right = blocks.length - 1;
    while (left < right) {
      const middle = Math.floor((left + right) / 2);
      if (value <= blocks[middle].upper) right = middle;
      else left = middle + 1;
    }
    return blocks[left].value;
  });
}

// Anchored calibration for two classes: the same method and settings as trueodds.py.
// A test checks that both give the same odds.
const ANCHOR = {
  eps: 1e-6, knots: 8, keep: 5, bent: 0.1,
  spread: [0.05, 0.5, 0.05, 0.1],
  scales: [0.03, 0.1, 0.3, 1, 3, 10],
  bends: [0, 1, 10],
};

const clipOdds = (p) => Math.min(1 - ANCHOR.eps, Math.max(ANCHOR.eps, p));
const sigmoid = (s) => 1 / (1 + Math.exp(-s));

function anchorKnots(probability) {
  const cases = probability.map((value) => {
    const p = clipOdds(value);
    return { odds: Math.log(p / (1 - p)), weight: p * (1 - p) };
  }).sort((a, b) => a.odds - b.odds);
  const total = cases.reduce((sum, c) => sum + c.weight, 0);
  const mean = cases.reduce((sum, c) => sum + c.weight * c.odds, 0) / total;
  const variance = cases.reduce((sum, c) => sum + c.weight * (c.odds - mean) ** 2, 0) / total;
  const at = [];
  let share = 0;
  for (const c of cases) {
    share += c.weight / total;
    while (at.length < ANCHOR.knots && share >= (at.length + 1) / (ANCHOR.knots + 1)) at.push(c.odds);
  }
  return { at, width: Math.max(Math.sqrt(variance), 0.1) };
}

function anchorFeatures(value, { at, width }) {
  const p = clipOdds(value);
  const odds = Math.log(p / (1 - p));
  return [1, odds, Math.log(p) + Math.log(1 - p), p - 0.5, ...at.map((k) => Math.max(odds - k, 0) / width)];
}

// Cholesky solve of a symmetric positive system. Returns the solution and the log determinant.
function solve(matrix, vector) {
  const n = vector.length;
  const low = matrix.map((row) => row.slice());
  const out = vector.slice();
  let logDet = 0;
  for (let i = 0; i < n; i += 1) {
    for (let j = 0; j <= i; j += 1) {
      let sum = low[i][j];
      for (let k = 0; k < j; k += 1) sum -= low[i][k] * low[j][k];
      low[i][j] = i === j ? Math.sqrt(sum) : sum / low[j][j];
    }
    logDet += 2 * Math.log(low[i][i]);
    for (let k = 0; k < i; k += 1) out[i] -= low[i][k] * out[k];
    out[i] /= low[i][i];
  }
  for (let i = n - 1; i >= 0; i -= 1) {
    for (let k = i + 1; k < n; k += 1) out[i] -= low[k][i] * out[k];
    out[i] /= low[i][i];
  }
  return { out, logDet };
}

function anchorFit(rows, yTrue, spread, start) {
  const d = spread.length;
  const dot = (row, w) => {
    let s = row[1]; // the model's own log odds
    for (let i = 0; i < d; i += 1) s += row[i] * w[i];
    return s;
  };
  const objective = (w) => {
    let f = 0;
    for (let i = 0; i < d; i += 1) f += 0.5 * (w[i] / spread[i]) ** 2;
    rows.forEach((row, n) => {
      const s = yTrue[n] ? -dot(row, w) : dot(row, w);
      f += Math.max(s, 0) + Math.log1p(Math.exp(-Math.abs(s)));
    });
    return f;
  };
  let w = start;
  let f = objective(w);
  let logDet = 0;
  for (let round = 0; round < 50; round += 1) {
    const gradient = w.map((v, i) => v / spread[i] ** 2);
    const hessian = spread.map((s, i) => spread.map((_, j) => (i === j ? 1 / s ** 2 : 0)));
    rows.forEach((row, n) => {
      const q = sigmoid(dot(row, w));
      const pull = q - yTrue[n];
      const weight = q * (1 - q);
      for (let i = 0; i < d; i += 1) {
        gradient[i] += pull * row[i];
        const scaled = weight * row[i];
        for (let j = 0; j <= i; j += 1) hessian[i][j] += scaled * row[j];
      }
    });
    const step = solve(hessian, gradient);
    logDet = step.logDet;
    const slope = gradient.reduce((sum, g, i) => sum + g * step.out[i], 0);
    if (slope < 1e-6) break;
    let size = 1;
    let next;
    let fNext;
    do {
      next = w.map((v, i) => v - size * step.out[i]);
      fNext = objective(next);
      size /= 2;
    } while (size > 5e-7 && fNext > f - 2e-4 * size * slope);
    w = next;
    f = fNext;
  }
  return { w, evidence: -f - logDet / 2 - spread.reduce((sum, s) => sum + Math.log(s), 0) };
}

function fitAnchored(probability, yTrue) {
  const knots = anchorKnots(probability);
  const rows = probability.map((p) => anchorFeatures(p, knots));
  const plain = ANCHOR.spread.length;
  const blank = Array.from({ length: plain + ANCHOR.knots }, () => 0);
  const same = rows.reduce((sum, row, n) => sum + Math.log(sigmoid(yTrue[n] ? row[1] : -row[1])), 0);
  const fits = [{ w: blank, evidence: same + Math.log(ANCHOR.keep) }];
  for (const bend of ANCHOR.bends) {
    let w = blank.slice(0, bend ? blank.length : plain);
    for (const scale of ANCHOR.scales) {
      const spread = w.map((_, i) => (i < plain ? ANCHOR.spread[i] * scale : bend));
      const fit = anchorFit(rows, yTrue, spread, w);
      w = fit.w;
      fits.push({ w, evidence: fit.evidence + (bend ? Math.log(ANCHOR.bent) : 0) });
    }
  }
  const top = Math.max(...fits.map((fit) => fit.evidence));
  const total = fits.reduce((sum, fit) => sum + Math.exp(fit.evidence - top), 0);
  return {
    knots,
    fits: fits.map((fit) => ({ w: fit.w, weight: Math.exp(fit.evidence - top) / total })).filter((fit) => fit.weight > 1e-4),
  };
}

function applyAnchored(probability, { knots, fits }) {
  const total = fits.reduce((sum, fit) => sum + fit.weight, 0);
  return probability.map((p) => {
    const row = anchorFeatures(p, knots);
    let out = 0;
    for (const { w, weight } of fits) {
      let s = row[1];
      for (let i = 0; i < w.length; i += 1) s += row[i] * w[i];
      out += weight * sigmoid(s);
    }
    return out / total;
  });
}

// Columns that common exports use. Without a header the order is probability, outcome.
const PROBABILITY_NAMES = /^(p|prob|probability|proba|score|chance|forecast|prediction|predicted|original|y_?(prob|proba|score|pred|pred_proba))$/i;
const OUTCOME_NAMES = /^(y|outcome|label|target|actual|observed|y_?(true|test))$/i;

const readOutcome = (cell) => (/^(1(\.0*)?|true)$/i.test(cell) ? 1 : /^(0(\.0*)?|false)$/i.test(cell) ? 0 : undefined);
const isValue = (cell) => cell !== "" && (!Number.isNaN(Number(cell)) || /^(nan|na|null|none|inf|true|false)$/i.test(cell));

// Reads "probability, outcome" lines. A first line with names and no values is a header.
function parseCases(text) {
  const p = [];
  const y = [];
  let columns = 2;
  let pAt = 0;
  let yAt = 1;
  const lines = text.split(/\r?\n/);
  const first = lines.findIndex((line) => line.trim());
  lines.forEach((line, index) => {
    if (!line.trim()) return;
    const cells = line.split(/[,;\t]/).map((cell) => cell.trim().replace(/^(["'])(.*)\1$/, "$2").trim());
    if (index === first && /[a-z]/i.test(line) && !cells.some(isValue)) {
      columns = cells.length;
      const named = [PROBABILITY_NAMES, OUTCOME_NAMES].map((names) => cells.findIndex((cell) => names.test(cell)));
      if (!named.includes(-1)) [pAt, yAt] = named;
      else if (columns !== 2) throw new Error("Name two of the columns probability and outcome, or keep only those two");
      return;
    }
    const score = Number(cells[pAt]);
    const label = cells.length === columns ? readOutcome(cells[yAt]) : undefined;
    if (!cells[pAt] || !(score >= 0 && score <= 1) || label === undefined) {
      throw new Error(columns === 2
        ? `Line ${index + 1} should look like 0.73,1`
        : `Line ${index + 1} needs ${columns} columns, with a probability from 0 to 1 and an outcome of 1 or 0`);
    }
    p.push(score);
    y.push(label);
  });
  if (p.length < 50) throw new Error("Paste at least 50 cases");
  if (p.length > 20000) throw new Error("Paste at most 20,000 cases");
  if (!y.includes(0) || !y.includes(1)) throw new Error("Include cases that happened and cases that did not");
  return { p, y };
}

// Five-fold check: every case is scored by a correction that never saw it. The same as check() in
// trueodds.py. Error is the squared gap summed over both outcomes, times 1,000, as in the results table.
function checkCases({ p, y }) {
  const held = p.slice();
  // Position alone could follow a sorted file, so folds use a fixed scramble.
  const fold = p.map((_, i) => (Math.imul(i + 1, 2654435761) >>> 0) % 5);
  for (let f = 0; f < 5; f += 1) {
    const train = p.map((_, i) => i).filter((i) => fold[i] !== f);
    const labels = train.map((i) => y[i]);
    if (!labels.includes(0) || !labels.includes(1)) throw new Error("Too few cases of one kind to check");
    const model = fitAnchored(train.map((i) => p[i]), labels);
    const test = p.map((_, i) => i).filter((i) => fold[i] === f);
    applyAnchored(test.map((i) => p[i]), model).forEach((value, j) => { held[test[j]] = value; });
  }
  const change = p.map((value, i) => 2000 * ((held[i] - y[i]) ** 2 - (value - y[i]) ** 2));
  const mean = change.reduce((a, b) => a + b, 0) / change.length;
  const half = 1.96 * Math.sqrt(change.reduce((a, b) => a + (b - mean) ** 2, 0) / change.length / change.length);
  const [low, high] = [mean - half, mean + half];
  const advice = high < 0 ? "adjust" : low > 0 ? "leave alone" : "no clear gain";
  return { advice, held, before: 2000 * brierScore(y, p), after: 2000 * brierScore(y, held), low, high };
}

function calibrationBins(yTrue, probability, binCount, scheme) {
  const bins = Array.from({ length: binCount }, () => ({ count: 0, sumP: 0, sumY: 0 }));
  if (scheme === "quantile") {
    const order = probability.map((value, index) => ({ value, index })).sort((a, b) => a.value - b.value);
    let firstRank = 0;
    order.forEach((item, rank) => {
      if (rank && order[rank - 1].value !== item.value) firstRank = rank;
      const bin = bins[Math.floor((firstRank * binCount) / order.length)];
      bin.count += 1;
      bin.sumP += item.value;
      bin.sumY += yTrue[item.index];
    });
  } else {
    probability.forEach((value, index) => {
      const bin = bins[Math.min(binCount - 1, Math.floor(value * binCount))];
      bin.count += 1;
      bin.sumP += value;
      bin.sumY += yTrue[index];
    });
  }
  return bins.map((bin, index) => ({
    index: index + 1,
    count: bin.count,
    meanP: bin.count ? bin.sumP / bin.count : null,
    observed: bin.count ? bin.sumY / bin.count : null,
  }));
}

function calibrationError(yTrue, probability, binCount, scheme) {
  const bins = calibrationBins(yTrue, probability, binCount, scheme);
  let ece = 0;
  let mce = 0;
  for (const bin of bins) {
    if (!bin.count) continue;
    const gap = Math.abs(bin.meanP - bin.observed);
    ece += (bin.count / yTrue.length) * gap;
    mce = Math.max(mce, gap);
  }
  return { ece, mce, bins };
}

function brierScore(yTrue, probability) {
  return probability.reduce((sum, value, index) => sum + (value - yTrue[index]) ** 2, 0) / yTrue.length;
}

function murphyDecomposition(yTrue, probability) {
  const groups = new Map();
  probability.forEach((value, index) => {
    const group = groups.get(value) || { count: 0, positives: 0 };
    group.count += 1;
    group.positives += yTrue[index];
    groups.set(value, group);
  });

  const meanY = yTrue.reduce((sum, value) => sum + value, 0) / yTrue.length;
  let reliability = 0;
  let resolution = 0;
  for (const [probabilityValue, group] of groups) {
    const weight = group.count / yTrue.length;
    const observed = group.positives / group.count;
    reliability += weight * (probabilityValue - observed) ** 2;
    resolution += weight * (observed - meanY) ** 2;
  }
  const uncertainty = meanY * (1 - meanY);
  return {
    reliability,
    resolution,
    uncertainty,
    reconstructed: reliability - resolution + uncertainty,
  };
}

function aucByRank(yTrue, probability) {
  const pairs = probability.map((score, index) => ({ score, label: yTrue[index] }));
  pairs.sort((a, b) => a.score - b.score);
  let positiveRankSum = 0;
  let positives = 0;
  for (let start = 0; start < pairs.length;) {
    let end = start + 1;
    while (end < pairs.length && pairs[end].score === pairs[start].score) end += 1;
    const averageRank = (start + 1 + end) / 2;
    for (let i = start; i < end; i += 1) {
      if (pairs[i].label === 1) {
        positiveRankSum += averageRank;
        positives += 1;
      }
    }
    start = end;
  }
  const negatives = pairs.length - positives;
  return (positiveRankSum - (positives * (positives + 1)) / 2) / (positives * negatives);
}

function metricsFor(yTrue, probability, binCount, scheme) {
  const calibration = calibrationError(yTrue, probability, binCount, scheme);
  const brier = brierScore(yTrue, probability);
  const murphy = murphyDecomposition(yTrue, probability);
  return {
    ece: calibration.ece,
    mce: calibration.mce,
    bins: calibration.bins,
    brier,
    reliability: murphy.reliability,
    resolution: murphy.resolution,
    uncertainty: murphy.uncertainty,
    reconstructed: murphy.reconstructed,
    reconstructionGap: Math.abs(brier - murphy.reconstructed),
    logLoss: binaryNll(yTrue, probability),
    auc: aucByRank(yTrue, probability),
  };
}

function validateData(artifact, modelKeys) {
  for (const split of ["calibration", "test"]) {
    const labels = artifact[split]?.y_true;
    if (!Array.isArray(labels) || !labels.includes(0) || !labels.includes(1) ||
        labels.some(y => y !== 0 && y !== 1)) {
      throw new Error(`Invalid ${split} labels`);
    }
    for (const key of modelKeys) {
      const scores = artifact.models?.[key]?.[`${split}_prob`];
      if (!Array.isArray(scores) || scores.length !== labels.length ||
          scores.some(p => !Number.isFinite(p) || p < 0 || p > 1)) {
        throw new Error(`Invalid ${key} ${split} probabilities`);
      }
    }
  }
}

function computeAnalysis(allCases, allLabels, testY, labels = allLabels.length) {
  // Rows are already in random order, so the first ones are a fair small sample.
  const model = { ...allCases, calibration_prob: allCases.calibration_prob.slice(0, labels) };
  const calibrationY = allLabels.slice(0, labels);
  const temperature = fitTemperature(model.calibration_prob, calibrationY);
  const blocks = fitIsotonic(model.calibration_prob, calibrationY);
  return {
    model,
    temperature,
    blocks,
    calibrationNllRaw: binaryNll(calibrationY, model.calibration_prob),
    calibrationNllTemperature: binaryNll(
      calibrationY,
      temperatureScale(model.calibration_prob, temperature)
    ),
    probabilities: {
      raw: model.test_prob,
      temperature: temperatureScale(model.test_prob, temperature),
      isotonic: applyIsotonic(model.test_prob, blocks),
      anchored: applyAnchored(model.test_prob, fitAnchored(model.calibration_prob, calibrationY)),
    },
    yTrue: testY,
  };
}

function svgElement(name, attributes = {}, text = "") {
  const element = document.createElementNS(svgNS, name);
  Object.entries(attributes).forEach(([key, value]) => element.setAttribute(key, value));
  if (text) element.textContent = text;
  return element;
}

function renderChart(metricSets) {
  const svg = $("reliability-chart");
  svg.textContent = "";
  svg.append(
    svgElement("title", { id: "chart-title" }, "Predicted and actual shares with group sizes"),
    svgElement(
      "desc",
      { id: "chart-description" },
      "Compare the original forecast and both adjustments with actual earnings. Bars show the number of people per group."
    )
  );

  const left = 205;
  const top = 28;
  const plotSize = 350;
  const plotRight = left + plotSize;
  const plotBottom = top + plotSize;
  const histogramTop = 430;
  const histogramHeight = 72;
  const axisColor = "var(--grid)";
  const mutedColor = "var(--ink)";

  for (let tick = 0; tick <= 5; tick += 1) {
    const value = tick / 5;
    const x = left + value * plotSize;
    const y = plotBottom - value * plotSize;
    svg.append(
      svgElement("line", { x1: x, y1: top, x2: x, y2: plotBottom, stroke: axisColor }),
      svgElement("line", { x1: left, y1: y, x2: plotRight, y2: y, stroke: axisColor }),
      svgElement("text", { x, y: plotBottom + 22, "text-anchor": "middle", fill: mutedColor, class: "svg-number" }, value.toFixed(1)),
      svgElement("text", { x: left - 12, y: y + 4, "text-anchor": "end", fill: mutedColor, class: "svg-number" }, value.toFixed(1))
    );
  }

  svg.append(
    svgElement("line", {
      x1: left,
      y1: plotBottom,
      x2: plotRight,
      y2: top,
      stroke: "var(--ink)",
      "stroke-dasharray": "5 5",
      "stroke-width": 1.5,
    }),
    svgElement("text", { x: (left + plotRight) / 2, y: 416, "text-anchor": "middle", fill: mutedColor, class: "svg-label" }, "Average predicted chance"),
    svgElement("text", { x: 150, y: (top + plotBottom) / 2, transform: `rotate(-90 150 ${(top + plotBottom) / 2})`, "text-anchor": "middle", fill: mutedColor, class: "svg-label" }, "Share above $50K"),
    svgElement("text", { x: left, y: 416, fill: mutedColor, class: "svg-label" }, "Group sizes")
  );

  const maxCount = Math.max(
    1,
    ...SERIES.flatMap((series) => metricSets[series.key].bins.map((bin) => bin.count))
  );
  const binCount = metricSets.raw.bins.length;
  const groupWidth = plotSize / binCount;
  const barWidth = Math.max(1.5, (groupWidth - 3) / SERIES.length);

  SERIES.forEach((series, seriesIndex) => {
    const bins = metricSets[series.key].bins;
    const points = bins
      .filter((bin) => bin.count)
      .map((bin) => `${left + bin.meanP * plotSize},${plotBottom - bin.observed * plotSize}`)
      .join(" ");
    svg.appendChild(svgElement("polyline", {
      points,
      fill: "none",
      stroke: series.color,
      "stroke-width": 2.75,
      "stroke-linejoin": "round",
      "stroke-linecap": "round",
    }));

    bins.forEach((bin, index) => {
      if (bin.count) {
        svg.appendChild(svgElement("circle", {
          cx: left + bin.meanP * plotSize,
          cy: plotBottom - bin.observed * plotSize,
          r: 3.5,
          fill: "var(--page)",
          stroke: series.color,
          "stroke-width": 2,
        }));
      }
      const height = (bin.count / maxCount) * histogramHeight;
      svg.appendChild(svgElement("rect", {
        x: left + index * groupWidth + 2 + seriesIndex * barWidth,
        y: histogramTop + histogramHeight - height,
        width: barWidth,
        height,
        fill: series.color,
      }));
    });
  });

  svg.append(
    svgElement("line", { x1: left, y1: histogramTop + histogramHeight, x2: plotRight, y2: histogramTop + histogramHeight, stroke: mutedColor }),
    svgElement("text", { x: left - 12, y: histogramTop + 4, "text-anchor": "end", fill: mutedColor, class: "svg-number" }, String(maxCount)),
    svgElement("text", { x: left - 12, y: histogramTop + histogramHeight + 4, "text-anchor": "end", fill: mutedColor, class: "svg-number" }, "0")
  );
}

function appendCells(row, values) {
  values.forEach((value) => {
    const cell = document.createElement("td");
    cell.textContent = value;
    row.appendChild(cell);
  });
}

function renderReliabilityTable(metricSets) {
  const body = document.querySelector("#reliability-table tbody");
  body.textContent = "";
  SERIES.forEach((series) => {
    metricSets[series.key].bins.forEach((bin) => {
      const row = document.createElement("tr");
      const method = document.createElement("td");
      method.textContent = series.label;
      row.appendChild(method);
      appendCells(row, [
        String(bin.index),
        bin.count ? bin.meanP.toFixed(4) : "empty",
        bin.count ? bin.observed.toFixed(4) : "empty",
        String(bin.count),
      ]);
      body.appendChild(row);
    });
  });
}

function formatMetric(value, key) {
  if (key === "reconstructionGap") return value < 1e-12 ? value.toExponential(1) : value.toFixed(10);
  return value.toFixed(4);
}

function formatDelta(value) {
  if (Math.abs(value) < 5e-8) return "0.0000";
  return `${value > 0 ? "+" : ""}${value.toFixed(4)}`;
}

function renderMetrics(metricSets) {
  const rows = [
    ["ECE, lower", "ece", -1],
    ["MCE, lower", "mce", -1],
    ["Brier score, lower", "brier", -1],
    ["Murphy reliability, lower", "reliability", -1],
    ["Murphy resolution, higher", "resolution", 1],
    ["Murphy uncertainty", "uncertainty", 0],
    ["REL - RES + UNC", "reconstructed", -1],
    ["Reconstruction gap", "reconstructionGap", -1],
    ["Log loss, lower", "logLoss", -1],
    ["Rank AUC, higher", "auc", 1],
  ];
  const body = document.querySelector("#metrics-table tbody");
  body.textContent = "";
  rows.forEach(([label, key, direction]) => {
    const raw = metricSets.raw[key];
    const row = document.createElement("tr");
    const heading = document.createElement("th");
    heading.scope = "row";
    heading.textContent = label;
    row.appendChild(heading);
    appendCells(row, [formatMetric(raw, key)]);
    SERIES.slice(1).forEach((series) => {
      const delta = metricSets[series.key][key] - raw;
      appendCells(row, [formatMetric(metricSets[series.key][key], key), formatDelta(delta)]);
      if (direction && Math.abs(delta) >= 5e-8) {
        row.lastElementChild.className = delta * direction > 0 ? "delta-better" : "delta-worse";
      }
    });
    body.appendChild(row);
  });
}

function decisionStats(yTrue, probability, falsePositiveCost, falseNegativeCost) {
  const threshold = falsePositiveCost / (falsePositiveCost + falseNegativeCost);
  let predictedPositive = 0;
  let falsePositive = 0;
  let falseNegative = 0;
  let expectedCost = 0;
  probability.forEach((value, index) => {
    const predictsPositive = value >= threshold;
    if (predictsPositive) {
      predictedPositive += 1;
      falsePositive += yTrue[index] === 0 ? 1 : 0;
      expectedCost += (1 - value) * falsePositiveCost;
    } else {
      falseNegative += yTrue[index] === 1 ? 1 : 0;
      expectedCost += value * falseNegativeCost;
    }
  });
  return {
    predictedPositive,
    falsePositive,
    falseNegative,
    expectedCost: (expectedCost / yTrue.length) * 100,
    observedCost:
      ((falsePositive * falsePositiveCost + falseNegative * falseNegativeCost) / yTrue.length) * 100,
  };
}

function renderDecision() {
  if (!currentAnalysis) return;
  const falsePositiveCost = Math.max(0.1, Number($("false-positive-cost").value) || 0.1);
  const falseNegativeCost = Math.max(0.1, Number($("false-negative-cost").value) || 0.1);
  const threshold = falsePositiveCost / (falsePositiveCost + falseNegativeCost);
  $("optimal-threshold").textContent = threshold.toFixed(4);

  const stats = {};
  SERIES.forEach((series) => {
    stats[series.key] = decisionStats(
      currentAnalysis.yTrue,
      currentAnalysis.probabilities[series.key],
      falsePositiveCost,
      falseNegativeCost
    );
  });

  const body = document.querySelector("#decision-table tbody");
  body.textContent = "";
  SERIES.forEach((series) => {
    const item = stats[series.key];
    const delta = item.observedCost - stats.raw.observedCost;
    const row = document.createElement("tr");
    const heading = document.createElement("th");
    heading.scope = "row";
    heading.textContent = series.label;
    row.appendChild(heading);
    appendCells(row, [
      String(item.predictedPositive),
      String(item.falsePositive),
      String(item.falseNegative),
      item.expectedCost.toFixed(2),
      item.observedCost.toFixed(2),
      formatDelta(delta),
    ]);
    if (series.key !== "raw" && Math.abs(delta) >= 0.005) {
      row.lastElementChild.className = delta < 0 ? "delta-better" : "delta-worse";
    }
    body.appendChild(row);
  });
  syncUrl();
}

function currentBinning() {
  return document.querySelector('input[name="binning"]:checked').value;
}

function syncUrl() {
  const url = new URL(location.href);
  url.searchParams.set("model", $("model-select").value);
  url.searchParams.set("binning", currentBinning());
  url.searchParams.set("bins", $("bin-count").value);
  url.searchParams.set("labels", $("label-count").value);
  url.searchParams.set("fp", $("false-positive-cost").value);
  url.searchParams.set("fn", $("false-negative-cost").value);
  history.replaceState(null, "", url);
}

function restoreControlsFromUrl() {
  const params = new URLSearchParams(location.search);
  if (Object.hasOwn(data.models, params.get("model"))) $("model-select").value = params.get("model");

  const bins = Number(params.get("bins"));
  if (bins >= 5 && bins <= 20) $("bin-count").value = String(Math.round(bins));

  const labels = params.get("labels");
  if (Array.from($("label-count").options, (option) => option.value).includes(labels)) $("label-count").value = labels;

  const binning = params.get("binning");
  if (binning === "width" || binning === "quantile") {
    document.querySelector(`input[name="binning"][value="${binning}"]`).checked = true;
  }

  for (const [parameter, id] of [["fp", "false-positive-cost"], ["fn", "false-negative-cost"]]) {
    const value = Number(params.get(parameter));
    if (value > 0) $(id).value = String(value);
  }
}

function render() {
  const binCount = Number($("bin-count").value);
  $("bin-count-value").textContent = String(binCount);
  const scheme = currentBinning();
  const metricSets = {};
  SERIES.forEach((series) => {
    metricSets[series.key] = metricsFor(
      currentAnalysis.yTrue,
      currentAnalysis.probabilities[series.key],
      binCount,
      scheme
    );
    console.assert(
      metricSets[series.key].reconstructionGap < 1e-9,
      `${series.label}: Murphy terms did not reconstruct Brier`
    );
  });
  renderChart(metricSets);
  renderReliabilityTable(metricSets);
  renderMetrics(metricSets);
  renderDecision();
}

function selectModel() {
  const key = $("model-select").value;
  const labels = Number($("label-count").value) || data.calibration.y_true.length;
  cache[`${key}/${labels}`] ??= computeAnalysis(data.models[key], data.calibration.y_true, data.test.y_true, labels);
  currentAnalysis = cache[`${key}/${labels}`];
  $("temperature-value").textContent = `T = ${currentAnalysis.temperature.toFixed(4)}`;
  $("temperature-nll").textContent =
    `${currentAnalysis.calibrationNllRaw.toFixed(4)} to ${currentAnalysis.calibrationNllTemperature.toFixed(4)}`;
  $("isotonic-blocks").textContent = String(currentAnalysis.blocks.length);
  $("calibration-count").textContent = labels.toLocaleString("en-US");
  $("fit-strip").hidden = false;
  $("status").textContent = `${currentAnalysis.model.label}, evaluated on ${data.test.y_true.length.toLocaleString()} cases set aside for testing.`;
  render();
}

function runSelfTests() {
  let passed = 0;
  let failed = 0;
  const check = (name, condition) => {
    console.assert(condition, `TrueOdds self-test failed: ${name}`);
    if (condition) passed += 1;
    else failed += 1;
  };

  const calibratedP = [0.25, 0.25, 0.25, 0.25, 0.75, 0.75, 0.75, 0.75];
  const calibratedY = [0, 0, 0, 1, 0, 1, 1, 1];
  check("perfect calibration has ECE near zero", calibrationError(calibratedY, calibratedP, 4, "width").ece < 1e-12);

  check("constant 0.5 balanced predictor has Brier 0.25", Math.abs(brierScore([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) - 0.25) < 1e-12);

  const decomposition = murphyDecomposition(calibratedY, calibratedP);
  check("Murphy terms reconstruct Brier", Math.abs(brierScore(calibratedY, calibratedP) - decomposition.reconstructed) < 1e-9);

  // Hand-worked PAVA: labels 0,1,0,1 pool the middle violation to 0.5,0.5.
  const pavaBlocks = fitIsotonic([1, 2, 3, 4], [0, 1, 0, 1]);
  const pavaOutput = applyIsotonic([1, 2, 3, 4], pavaBlocks);
  check("PAVA is monotone and matches hand example",
    pavaOutput.every((value, index) => index === 0 || value >= pavaOutput[index - 1]) &&
    pavaOutput.every((value, index) => Math.abs(value - [0, 0.5, 0.5, 1][index]) < 1e-12));

  const identityInput = [0.1, 0.5, 0.9];
  const identityOutput = temperatureScale(identityInput, 1);
  const overconfidentP = [0.02, 0.15, 0.9, 0.1, 0.85, 0.98];
  const overconfidentY = [0, 0, 0, 1, 1, 1];
  const fittedTemperature = fitTemperature(overconfidentP, overconfidentY);
  check("temperature identity and fitted NLL reduction",
    identityOutput.every((value, index) => Math.abs(value - identityInput[index]) < 1e-12) &&
    binaryNll(overconfidentY, temperatureScale(overconfidentP, fittedTemperature)) <
      binaryNll(overconfidentY, overconfidentP));

  const tieFreeP = [0.1, 0.2, 0.8, 0.9];
  const tieFreeY = [0, 0, 1, 1];
  const isotonicP = applyIsotonic(tieFreeP, fitIsotonic(tieFreeP, tieFreeY));
  check("AUC invariant after isotonic on tie-free ordered case",
    Math.abs(aucByRank(tieFreeY, tieFreeP) - aucByRank(tieFreeY, isotonicP)) < 1e-12);

  const summary = `TrueOdds self-test: ${passed}/${passed + failed} passed`;
  if (failed) console.error(summary);
  else console.log(summary);
  return failed === 0;
}

function runOwnCheck(event) {
  event.preventDefault();
  const message = $("own-message");
  $("own-result").hidden = true;
  message.classList.remove("error");
  let cases;
  try {
    cases = parseCases($("own-cases").value);
    const result = checkCases(cases);
    const model = fitAnchored(cases.p, cases.y);
    message.textContent = {
      adjust: "Adjust these odds.",
      "leave alone": "Leave these odds alone.",
      "no clear gain": "No clear gain. Leave these odds alone for now.",
    }[result.advice];
    const change = result.after - result.before;
    $("own-before").textContent = result.before.toFixed(1);
    $("own-after").textContent = result.after.toFixed(1);
    $("own-range").textContent = `Change ${change > 0 ? "+" : ""}${change.toFixed(1)} points, 95% range ${result.low.toFixed(1)} to ${result.high.toFixed(1)}. ${cases.p.length.toLocaleString("en-US")} cases, each scored by a correction that never saw it.`;
    const steps = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95];
    const moved = applyAnchored(steps, model);
    const body = document.querySelector("#own-map tbody");
    body.textContent = "";
    steps.forEach((value, i) => {
      const row = document.createElement("tr");
      appendCells(row, [`${Math.round(100 * value)}%`, `${(100 * moved[i]).toFixed(1)}%`]);
      body.appendChild(row);
    });
    const fine = applyAnchored(Array.from({ length: 101 }, (_, i) => i / 100), model);
    $("own-order").hidden = fine.every((value, i) => i === 0 || value > fine[i - 1] - 0.0005);
    const adjusted = applyAnchored(cases.p, model);
    const lines = ["original,adjusted,outcome", ...cases.p.map((value, i) => `${value},${adjusted[i].toFixed(6)},${cases.y[i]}`)];
    URL.revokeObjectURL($("own-download").href);
    $("own-download").href = URL.createObjectURL(new Blob([lines.join("\n") + "\n"], { type: "text/csv" }));
    $("own-result").hidden = false;
  } catch (error) {
    message.textContent = `${error.message}.`;
    message.classList.add("error");
  }
}

function initOwnCheck() {
  $("own-form").addEventListener("submit", runOwnCheck);
  $("own-file").addEventListener("change", async (event) => {
    const file = event.target.files[0];
    if (file) $("own-cases").value = await file.text();
  });
  $("own-example").addEventListener("click", () => {
    if (!data) return;
    const p = data.models.naive_bayes.calibration_prob;
    $("own-cases").value = ["probability,outcome", ...p.slice(0, 300).map((v, i) => `${v},${data.calibration.y_true[i]}`)].join("\n");
    $("own-form").requestSubmit();
  });
}

async function init() {
  initOwnCheck();
  try {
    const response = await fetch("data/adult.json");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    data = await response.json();
    validateData(data, Array.from($("model-select").options, option => option.value));
    restoreControlsFromUrl();
    selectModel();
  } catch (error) {
    $("status").textContent = `We couldn’t load the predictions (${error.message}). Try reopening the project website.`;
    $("status").classList.add("error");
    return;
  }

  $("model-select").addEventListener("change", selectModel);
  $("label-count").addEventListener("change", selectModel);
  $("bin-count").addEventListener("input", render);
  document.querySelectorAll('input[name="binning"]').forEach((input) => input.addEventListener("change", render));
  $("false-positive-cost").addEventListener("input", renderDecision);
  $("false-negative-cost").addEventListener("input", renderDecision);

  if (new URLSearchParams(location.search).get("selftest") === "1") runSelfTests();
}

if (hasDOM) document.addEventListener("DOMContentLoaded", init);
if (!hasDOM && typeof module !== "undefined" && require.main === module) {
  process.exitCode = runSelfTests() ? 0 : 1;
}
if (typeof module !== "undefined") {
  module.exports = {
    applyAnchored,
    checkCases,
    fitAnchored,
    parseCases,
    applyIsotonic,
    aucByRank,
    binaryNll,
    calibrationError,
    computeAnalysis,
    decisionStats,
    fitIsotonic,
    fitTemperature,
    metricsFor,
    murphyDecomposition,
    temperatureScale,
    validateData,
  };
}
