"""Turn saved scores into the published tables. Intervals resample whole dataset families."""

import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SMALL = (100, 300, 1000)
BOOSTED = ("CatBoost", "LightGBM", "XGBoost")
# NASA software defect sets. Another one, pc2, is on the development side.
SOFTWARE_DEFECTS = ("mc\\d", "jm1")
# The best-ranked published methods cover two classes or more than two, so they are joined: (two, more).
# The last pair was put together by a reviewer after the results were known. It is the closest rival.
JOINED = {"quadratic + sms": ("quadratic", "sms"), "quadratic + svs": ("quadratic", "svs"),
          "picker_cautious + svs": ("picker_cautious", "svs")}


def read(path):
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rt") as handle:
        rows = list(csv.DictReader(handle))
    for r in rows:
        r["size"], r["classes"] = int(r["size"]), int(r["classes"])
        for k in ("brier", "logloss", "cal_error"):
            r[k] = float(r[k])
    extra = [{**r, "method": name} for name, parts in JOINED.items() for r in rows
             if r["method"] == parts[r["classes"] > 2]]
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
        "worse_by_5": lambda r: 100.0 * (r["gain"] > 5),
    }
    out = {name: compare(rows, f, ours) for name, f in views.items()}
    sizes = sorted({r["size"] for r in rows})
    out["by_size"] = {str(s): {n: compare(rows, views[n], ours, (s,)) for n in ("brier", "worse", "worse_by_1")}
                      for s in sizes}
    groups = {"two classes": lambda r: r["classes"] == 2, "more classes": lambda r: r["classes"] > 2}
    if ours == "anchored":
        groups["boosted trees"] = lambda r: r["model"] in BOOSTED
        groups["no software defects"] = lambda r: r["family"] not in SOFTWARE_DEFECTS
    for source in sorted({r["source"] for r in rows}):
        groups[source] = lambda r, source=source: r["source"] == source
    out["by_group"] = {g: compare([r for r in rows if keep(r)], views["brier"], ours) for g, keep in groups.items()}
    return out


def spread(rows, method="anchored"):
    """How uneven the gain is across families. Needs the gains that summarise() adds."""
    gains = sorted(by_family([r for r in rows if r["method"] == method], lambda r: r["gain"])[method].values())
    return {"median": round(float(np.median(gains)), 2),
            "without_five_largest": round(float(np.mean(gains[5:])), 2)}


def advice(rows, path):
    """The site's check as its own policy: correct only when it says adjust. Two classes."""
    key = ("source", "dataset", "model", "size", "repeat")
    with gzip.open(path, "rt") as handle:
        said = {tuple(r[k] for k in key): r["advice"] for r in csv.DictReader(handle)}
    rows = [{**r, "said": said[tuple(str(r[k]) for k in key)]} for r in rows
            if r["classes"] == 2 and r["size"] in SMALL and r["method"] in ("raw", "anchored", "picker_cautious", "temperature")]
    follow = [{**r, "method": "advice"} for r in rows
              if r["method"] == ("anchored" if r["said"] == "adjust" else "raw")]
    out = {"tasks": len({tuple(r[k] for k in key[:3]) for r in rows}), "policies": summarise(rows + follow, "advice"), "said": {}}
    for size in ("all", *SMALL):
        fits = [r for r in rows if r["method"] == "anchored" and size in ("all", r["size"])]
        out["said"][str(size)] = {
            word: {"fits": len(g), "helped": round(100 * float(np.mean([v < 0 for v in g])), 1),
                   "mean": round(float(np.mean(g)), 2), "worst": round(max(g), 2)}
            for word in sorted({r["said"] for r in fits}) if (g := [r["gain"] for r in fits if r["said"] == word])}
    # How often "adjust" was right. The interval resamples whole families, since their fits are alike.
    right = defaultdict(list)
    for r in rows:
        if r["method"] == "anchored" and r["said"] == "adjust":
            right[r["family"]].append(r["gain"] < 0)
    count = np.array([(sum(v), len(v)) for _, v in sorted(right.items())])
    draws = count[np.random.default_rng(0).integers(0, len(count), (10_000, len(count)))].sum(1)
    out["adjust_right"] = {"families": len(count), "percent": [round(float(v), 1) for v in (
        100 * count[:, 0].sum() / count[:, 1].sum(), *np.percentile(100 * draws[:, 0] / draws[:, 1], [2.5, 97.5]))]}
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
        result["spread"] = spread(all_rows)
        print(result["spread"])
        saved = Path(paths[0]).with_name("advice.csv.gz")
        if saved.exists():
            result["advice"] = advice(all_rows, saved)
            print(json.dumps(result["advice"]["said"], indent=1))
            for name in ("brier", "worse", "worse_by_1", "worse_by_5"):
                show(f"advice policy, two classes, {name}", result["advice"]["policies"][name])
    for name in ("brier", "logloss", "calibration_error", "worse", "worse_by_1", "worse_by_5"):
        show(name, result[name])
    for size, tables in result["by_size"].items():
        show(f"brier, labels {size}", tables["brier"])
    for group, tables in result["by_group"].items():
        show(f"brier, {group}", tables)
    with open(target, "w") as handle:
        json.dump(result, handle, indent=1, sort_keys=True)
        handle.write("\n")
