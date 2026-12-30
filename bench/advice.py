"""What the check would advise for each benchmark fit: the same draws as run.py, one row per fit."""

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import csv  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

from data import load, task_index  # noqa: E402
import methods  # noqa: E402,F401  puts the project folder on the path
from run import draws  # noqa: E402
from trueodds import check  # noqa: E402


def advise(task):
    cal_p, cal_y, _, _ = load(task)
    out = []
    for size, repeat, rows in draws(task, cal_y):
        if not size:
            continue
        try:
            advice = check(cal_p[rows], cal_y[rows])["advice"]
        except ValueError:  # one class is missing from a fold, so the site refuses to check
            advice = "cannot check"
        out.append({**{k: task[k] for k in ("source", "dataset", "family", "model", "classes")},
                    "size": size, "repeat": repeat, "advice": advice})
    return out


if __name__ == "__main__":
    side, target = sys.argv[1:]
    # Two classes only, as on the site.
    tasks = [t for t in task_index() if t["split"] == side and t["classes"] == 2]
    with open(target, "w", newline="") as handle, ProcessPoolExecutor(2) as pool:
        writer = None
        for i, rows in enumerate(pool.map(advise, tasks), 1):
            writer = writer or csv.DictWriter(handle, rows[0], lineterminator="\n")
            if i == 1:
                writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            if i % 20 == 0:
                print(f"{i}/{len(tasks)}", flush=True)
