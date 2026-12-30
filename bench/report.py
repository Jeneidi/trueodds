"""Turn saved scores into the published tables. Intervals resample whole dataset families."""

import csv
import gzip
import json
import sys
from collections import defaultdict

import numpy as np

SMALL = (100, 300, 1000)
# The best-ranked published methods cover two classes or more than two, so they are joined.
JOINED = {"quadratic + sms": ("quadratic", "sms"), "quadratic + svs": ("quadratic", "svs")}


def read(path):
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rt") as handle:
        rows = list(csv.DictReader(handle))
    for r in rows:
        r["size"], r["classes"] = int(r["size"]), int(r["classes"])
        for k in ("brier", "logloss", "cal_error"):
            r[k] = float(r[k])
    extra = [{**r, "method": name} for name, parts in JOINED.items() for r in rows if r["method"] in parts]
    return rows + extra


def by_family(rows, value, sizes=SMALL):
    """{method: {family: mean}}: draws, then models and sizes, then families."""
    cells = defaultdict(list)
    for r in rows:
        if r["size"] in sizes:
            cells[r["method"], r["family"], r["dataset"], r["model"], r["size"]].append(value(r))
    out = defaultdict(lambda: defaultdict(list))
    for (method, family, *_), v in cells.items():
        out[method][family].append(np.mean(v))
    return {m: {f: float(np.mean(v)) for f, v in d.items()} for m, d in out.items()}


def interval(diffs, seed=0):
    diffs = np.asarray(diffs)
    means = diffs[np.random.default_rng(seed).integers(0, len(diffs), (10_000, len(diffs)))].mean(1)
    return [round(float(v), 2) for v in (diffs.mean(), *np.percentile(means, [2.5, 97.5]))]


def compare(rows, value, ours, sizes=SMALL):
    table = by_family(rows, value, sizes)
    out = {}
    for method, families in table.items():
        shared = sorted(set(families) & set(table[ours]))
        out[method] = {"mean": round(float(np.mean([families[f] for f in shared])), 2),
                       "ours_minus": interval([table[ours][f] - families[f] for f in shared]),
                       "families": len(shared)}
    return out


def share_removed(rows, method, seed=0):
    """Percent of the squared calibration error of the raw odds that a method removes."""
    table = by_family(rows, lambda r: r["cal_error"])
    raw, new = (np.array([table[m][f] for f in sorted(table["raw"])]) for m in ("raw", method))
    pick = np.random.default_rng(seed).integers(0, len(raw), (10_000, len(raw)))
    draws = 100 * (1 - new[pick].mean(1) / raw[pick].mean(1))
    return [round(float(v), 1) for v in (100 * (1 - new.mean() / raw.mean()), *np.percentile(draws, [2.5, 97.5]))]


def summarise(rows, ours="anchored"):
    raw = {}
    for r in rows:
        if r["method"] == "raw":
            raw[r["source"], r["dataset"], r["model"], r["size"], r["repeat"]] = r
    for r in rows:
        base = raw[r["source"], r["dataset"], r["model"], r["size"], r["repeat"]]
        r["gain"] = 1000 * (r["brier"] - base["brier"])
        r["gain_log"] = 1000 * (r["logloss"] - base["logloss"])
    views = {
        "brier": lambda r: r["gain"],
        "logloss": lambda r: r["gain_log"],
        "calibration_error": lambda r: 1000 * r["cal_error"],
        "worse": lambda r: 100.0 * (r["gain"] > 1e-9),
        "worse_by_1": lambda r: 100.0 * (r["gain"] > 1),
    }
    out = {name: compare(rows, f, ours) for name, f in views.items()}
    sizes = sorted({r["size"] for r in rows})
    out["by_size"] = {str(s): {n: compare(rows, views[n], ours, (s,)) for n in ("brier", "worse", "worse_by_1")}
                      for s in sizes}
    groups = {"two classes": lambda r: r["classes"] == 2, "more classes": lambda r: r["classes"] > 2}
    for source in sorted({r["source"] for r in rows}):
        groups[source] = lambda r, source=source: r["source"] == source
    out["by_group"] = {g: compare([r for r in rows if keep(r)], views["brier"], ours) for g, keep in groups.items()}
    return out


def show(title, table):
    print(f"\n{title}\n{'method':20}{'mean':>9}   ours minus this (95% interval)")
    for m, v in sorted(table.items(), key=lambda kv: kv[1]["mean"]):
        d = v["ours_minus"]
        print(f"{m:20}{v['mean']:9.2f}   {d[0]:7.2f} ({d[1]:.2f} to {d[2]:.2f})  n={v['families']}")


if __name__ == "__main__":
    *paths, target = sys.argv[1:]
    all_rows = [r for path in paths for r in read(path)]
    main = "chained anchored" if any(r["method"] == "chained anchored" for r in all_rows) else "anchored"
    result = summarise(all_rows, main)
    if main == "anchored":
        result["calibration_error_removed"] = {
            m: share_removed(all_rows, m) for m in ("anchored", "temperature", "picker_cautious", "beta", "isotonic")}
        print(result["calibration_error_removed"])
    for name in ("brier", "logloss", "calibration_error", "worse", "worse_by_1"):
        show(name, result[name])
    for size, tables in result["by_size"].items():
        show(f"brier, labels {size}", tables["brier"])
    for group, tables in result["by_group"].items():
        show(f"brier, {group}", tables)
    with open(target, "w") as handle:
        json.dump(result, handle, indent=1, sort_keys=True)
        handle.write("\n")
