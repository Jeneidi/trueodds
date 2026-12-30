"use strict";

const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const test = require("node:test");
const { applyAnchored, calibrationError, checkCases, computeAnalysis, decisionStats, fitAnchored, metricsFor, parseCases, validateData } = require("../app");
const data = require("../data/adult.json");
const fixture = require("./anchored_fixture.json");
const final = require("../bench/results/final.json");
const drift = require("../bench/results/drift.json");
const readme = readFileSync("README.md", "utf8");
const site = readFileSync("index.html", "utf8");
const y = data.test.y_true;
const cal = data.calibration.y_true;
const bayes = data.models.naive_bayes;

test("quantile ties", () => {
  for (const labels of [[0, 0, 1, 1], [0, 1, 0, 1]]) {
    const { ece, mce } = calibrationError(labels, [0.5, 0.5, 0.5, 0.5], 2, "quantile");
    assert.equal(ece, 0);
    assert.equal(mce, 0);
  }
});

test("bad artifact", () => {
  const keys = Object.keys(data.models);
  validateData(data, keys);
  for (const corrupt of [
    d => delete d.models.forest,
    d => d.test.y_true[1] = 2,
    d => d.calibration.y_true.fill(0),
    d => d.models.forest.calibration_prob[0] = null,
    d => d.models.boosting.test_prob.pop(),
    d => d.models.logistic.test_prob[1] = 1.1,
  ]) {
    const copy = structuredClone(data);
    corrupt(copy);
    assert.throws(() => validateData(copy, keys));
  }
});

test("held-out predictions", () => {
  const model = { calibration_prob: [0.1, 0.4, 0.4, 0.9], test_prob: [0, 0.3, 0.4, 1] };
  const fit = labels => computeAnalysis(model, [0, 1, 0, 1], labels).probabilities;
  const scores = fit([1, 0, 1, 0]);
  assert.deepEqual(scores.raw, model.test_prob);
  assert.deepEqual(scores.isotonic, [0, 0.5, 0.5, 1]);
  assert.deepEqual(scores, fit([0, 1, 0, 1]));
  const few = computeAnalysis(bayes, cal, y, 100);
  assert.deepEqual(few.probabilities, computeAnalysis(bayes, cal.slice(0, 100), y).probabilities);
});

test("same cases", () => {
  const { probabilities: { raw, isotonic } } = computeAnalysis(bayes, cal, y);
  const rows = ["test_index,raw,isotonic,y_true"];
  let before = 0, after = 0, positives = 0;
  raw.forEach((p, i) => {
    if (p < 0.7 || p >= 0.8) return;
    rows.push([i, p, isotonic[i], y[i]].join(","));
    before += p;
    after += isotonic[i];
    positives += y[i];
  });
  const n = rows.length - 1;
  const percent = sum => Math.round(100 * sum / n) + "%";
  assert.ok(site.includes(`Raw forecast ${percent(before)}. Observed ${percent(positives)}.`));
  assert.ok(site.includes(`Isotonic forecast ${percent(after)}. Observed ${percent(positives)}.`));
  assert.ok(site.includes(`${positives} of ${n}`));
  assert.ok(readme.includes(`same ${n} test`));
  assert.ok(readme.includes(`from ${percent(before)} to ${percent(after)}`));
  assert.ok(readme.includes(`${positives} cases (${percent(positives)})`));
  assert.equal(readFileSync("data/paired.csv", "utf8"), rows.join("\n") + "\n");
});

test("published scores", () => {
  assert.deepEqual([data.fit_n, cal.length, y.length], [29305, 9754, 9752]);
  assert.match(site, /name="binning" value="width" checked/);
  assert.match(site, /id="bin-count"[^>]*value="10"/);
  assert.deepEqual(Object.keys(data.models).sort(), ["boosting", "forest", "logistic", "naive_bayes"]);
  const scores = {};
  for (const [key, model] of Object.entries(data.models)) {
    const { probabilities } = computeAnalysis(model, cal, y);
    scores[key] = {};
    for (const [method, label] of [["raw", "Raw"], ["temperature", "Temp"], ["isotonic", "Iso"]]) {
      const result = metricsFor(y, probabilities[method], 10, "width");
      scores[key][method] = result;
      const values = [result.ece, result.brier, result.logLoss, result.auc].map(x => x.toFixed(4));
      const row = "| " + [model.label, label, ...values].join(" | ") + " |";
      assert.ok(readme.includes(row), row);
      assert.ok(result.reconstructionGap < 1e-12);
    }
  }
  const { raw, temperature, isotonic } = scores.naive_bayes;
  assert.equal(raw.ece, Math.max(...Object.values(scores).map(s => s.raw.ece)));
  assert.equal(raw.auc, temperature.auc);
  assert.ok(site.includes(temperature.ece.toFixed(4)));
  assert.ok(site.includes(`from ${raw.auc.toFixed(4)} to ${isotonic.auc.toFixed(4)}`));
  const reduction = (100 * (1 - isotonic.ece / raw.ece)).toFixed(1) + "%";
  for (const text of [readme, site]) {
    for (const value of [raw.ece.toFixed(4), isotonic.ece.toFixed(4), reduction, y.length.toLocaleString("en-US")]) {
      assert.ok(text.includes(value), value);
    }
  }
});

test("threshold equality", () => {
  const stats = decisionStats([0, 1], [0.25, 0.2], 1, 3);
  assert.equal(stats.predictedPositive, 1);
  assert.equal(stats.observedCost, 200);
  assert.ok(site.includes("at least C<sub>FP</sub>"));
});

test("browser and Python give the same anchored odds", () => {
  for (const [name, expected] of Object.entries(fixture.expected)) {
    const [key, n] = name.split("/");
    const fit = fitAnchored(data.models[key].calibration_prob.slice(0, n), cal.slice(0, n));
    applyAnchored(fixture.ask, fit).forEach((p, i) => assert.ok(Math.abs(p - expected[i]) < 2e-6, `${name} ${p} ${expected[i]}`));
  }
});

test("pasted cases", () => {
  const good = "p,y\n" + "0.7,1\n0.2;0\n".repeat(30);
  assert.deepEqual(parseCases(good).p.length, 60);
  for (const bad of ["0.7,1", good + "1.2,1", good + "0.4,2", good + "0.4", good + ",1", "0.5,1\n".repeat(60)]) {
    assert.throws(() => parseCases(bad));
  }
});

test("the check scores each case without using its outcome", () => {
  const p = bayes.calibration_prob.slice(0, 300);
  const before = checkCases({ p, y: cal.slice(0, 300) });
  assert.ok(before.after < before.before && before.low > 0);
  const flipped = cal.slice(0, 300);
  flipped[7] = 1 - flipped[7];
  assert.equal(checkCases({ p, y: flipped }).held[7], before.held[7]);
});

test("published benchmark numbers match the saved scores", () => {
  const signed = v => (v > 0 ? "+" : "") + v.toFixed(2);
  const { brier, worse, worse_by_1: clearly } = final;
  for (const [method, name] of [["anchored", "TrueOdds"], ["picker_cautious", "Cautious picker"],
    ["temperature", "Temperature scaling"], ["quadratic + svs", "structured vector scaling (more)"],
    ["beta", "Beta calibration"], ["isotonic", "Isotonic regression"]]) {
    const cells = [signed(brier[method].mean), worse[method].mean.toFixed(0) + "%", clearly[method].mean.toFixed(0) + "%"];
    assert.ok(readme.split("\n").some(line => line.includes(name) && line.includes(cells.join(" | "))), method);
    assert.ok(site.includes(cells.map(c => `<td>${c}</td>`).join("")), method);
  }
  for (const text of [readme, site]) {
    assert.ok(text.includes(`${clearly.anchored.mean.toFixed(0)}% of the time`));
    assert.ok(text.includes(`${clearly.isotonic.mean.toFixed(0)}% of the time`));
    assert.ok(text.includes(final.calibration_error_removed.anchored[0].toFixed(0) + "%"));
  }
  assert.ok(readme.includes(signed(drift.brier["chained anchored"].mean)));
  assert.ok(readme.includes(signed(drift.brier["fresh beta"].mean)));
});
