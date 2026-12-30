"""Score every method on one side of the split and save one row per fit."""

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np  # noqa: E402

from data import load, task_index  # noqa: E402
from methods import METHODS, brier, logloss  # noqa: E402

SIZES = (100, 300, 1000, 0)  # 0 means every calibration case, up to MAX_CAL
REPEATS = 3
MAX_CAL = MAX_TEST = 10_000
BINARY_ONLY, MULTI_ONLY = ("quadratic", "venn_abers"), ("svs", "sms")


def debiased_error(p, y, bins=15):
    """Squared top-class calibration error, equal-count bins, less its sampling noise (Kumar et al. 2019)."""
    if p.shape[1] == 2:
        conf, hit = p[:, 1], (y == 1).astype(float)
    else:
        conf, hit = p.max(1), (p.argmax(1) == y).astype(float)
    total = 0.0
    for part in np.array_split(np.argsort(conf, kind="stable"), bins):
        rate = hit[part].mean()
        total += len(part) / len(y) * ((conf[part].mean() - rate) ** 2 - rate * (1 - rate) / (len(part) - 1))
    return total


def draws(task, cal_y, repeats=REPEATS):
    """Random calibration subsets, the same for every method."""
    rng = np.random.default_rng(zlib.crc32(f"{task['source']}/{task['dataset']}".encode()))
    for size in SIZES:
        n = min(size or MAX_CAL, len(cal_y))
        for repeat in range(repeats if size else 1):
            for _ in range(100):
                rows = rng.choice(len(cal_y), n, replace=False)
                if len(np.unique(cal_y[rows])) > 1:
                    break
            yield size, repeat, rows


def score_task(task, names):
    cal_p, cal_y, test_p, test_y = load(task)
    if len(test_y) > MAX_TEST:
        keep = np.random.default_rng(0).choice(len(test_y), MAX_TEST, replace=False)
        test_p, test_y = test_p[keep], test_y[keep]
    out = []
    for size, repeat, rows in draws(task, cal_y):
        for name in names:
            if name in BINARY_ONLY and task["classes"] > 2 or name in MULTI_ONLY and task["classes"] == 2:
                continue
            start = time.perf_counter()
            q = METHODS[name](cal_p[rows], cal_y[rows], test_p)
            q = np.clip(q, 1e-6, 1)  # the same floor for every method, so log loss stays finite
            q = q / q.sum(1, keepdims=True)
            out.append({**{k: task[k] for k in ("source", "dataset", "family", "model", "classes")},
                        "size": size, "repeat": repeat, "method": name,
                        "brier": brier(q, test_y), "logloss": logloss(q, test_y),
                        "cal_error": debiased_error(q, test_y), "seconds": time.perf_counter() - start})
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("dev", "final"))
    parser.add_argument("--methods", nargs="*", default=list(METHODS))
    parser.add_argument("--classes", choices=("two", "all"), default="all")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    tasks = [t for t in task_index() if t["split"] == args.split and (args.classes == "all" or t["classes"] == 2)]
    writer = None
    with open(args.out, "w", newline="") as handle, ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(score_task, t, args.methods) for t in tasks]
        for i, job in enumerate(as_completed(jobs), 1):
            rows = job.result()
            if writer is None:
                writer = csv.DictWriter(handle, rows[0], lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            if i % 20 == 0:
                print(f"{i}/{len(tasks)}", flush=True)


if __name__ == "__main__":
    main()
