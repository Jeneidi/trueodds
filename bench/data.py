"""Saved predictions from CalArena (CC BY 4.0), split into development and final parts.

Each task is one (dataset, model) pair with calibration and test predictions made by the
benchmark's authors. The split uses only names and sizes, never predictions or labels.
"""

import csv
import hashlib
import re
import urllib.request
from pathlib import Path

import numpy as np

CACHE = Path(__file__).resolve().parent / "cache"
URL = "https://huggingface.co/datasets/probkit/CalArena/resolve/main/"
SHA256 = {
    "tabrepo-binary": "bcaf98fe90c69f034a3d8c7ede1f36c111f086e40966c5b071d9e6816319b420",
    "tabrepo-multiclass": "b1c5bee20a4d2ff323f02fcf0ca46047edf40b5b88b86230de956f42935ba3c2",
    "tabarena-binary": "083cefbf16d29f98f8a60604c638a6af8f1d6e31ce7624621486e3843950a33a",
    "tabarena-multiclass": "20436ec54517acec5c5536914d704ba2bcdfdb7d3541517ab4eee682f87200a7",
    "cv-binary": "89144bdac8d434aaa20b44168afa4caebc4fcd22c965da52977897276831e12c",
    "cv-multiclass": "cceb62d1305d2fc780172bc9f6ec38c749000db8c3227cb49d3a727ca25f1c35",
}
MIN_CAL, MIN_TEST, MAX_CLASSES = 1000, 500, 26
# Datasets cut from one source count as one unit, on one side of the split.
FAMILIES = [
    "volcanoes", "GAMETES", "OVA_", "fri_", "autoUniv", "pc\\d", "kc\\d", "mc\\d", "cpu_", "bank32nh|bank8FM",
    "puma", "delta_|ailerons", "wine-quality", "led24|LED", "madelon|madeline", "Satellite|satimage",
]


def family(name):
    for pattern in FAMILIES:
        if re.match(pattern, name):
            return pattern
    return name


def fetch(name, folder=CACHE):
    folder.mkdir(exist_ok=True)
    for suffix in (".h5", "-experiments.csv"):
        path = folder / (name + suffix)
        if not path.exists():
            with urllib.request.urlopen(URL + name + suffix, timeout=300) as response:
                path.write_bytes(response.read())
    if hashlib.sha256((folder / f"{name}.h5").read_bytes()).hexdigest() != SHA256[name]:
        raise ValueError(f"{name}.h5 does not match its recorded checksum")


def task_index():
    """Every eligible task with its side of the split."""
    rows = []
    for source in SHA256:
        with open(CACHE / f"{source}-experiments.csv") as handle:
            for row in csv.DictReader(handle):
                rows.append({
                    "source": source, "dataset": row["dataset"], "model": row["model"],
                    "family": family(row["dataset"]), "classes": int(row.get("n_classes", 2)),
                    "cal": int(row["cal_size"]), "test": int(row["test_size"]),
                })
    # Any dataset that appears in the modern-model or vision benchmarks is final only.
    modern = {r["family"] for r in rows if not r["source"].startswith("tabrepo")}
    for r in rows:
        half = hashlib.sha256(("trueodds-2026:" + r["family"]).encode()).digest()[0] % 2
        r["split"] = "final" if r["family"] in modern or half else "dev"
    return [r for r in rows
            if r["cal"] >= MIN_CAL and r["test"] >= MIN_TEST and r["classes"] <= MAX_CLASSES]


def load(task):
    import h5py
    with h5py.File(CACHE / f"{task['source']}.h5") as handle:
        group = handle[task["dataset"]][task["model"]]
        out = [group[k][()] for k in ("probas_cal", "labels_cal", "probas_test", "labels_test")]
    for i in (0, 2):
        p = np.asarray(out[i], dtype=float)
        if p.ndim == 1 or p.shape[1] == 1:
            p = np.column_stack([1 - p.ravel(), p.ravel()])
        out[i] = p / p.sum(1, keepdims=True)
        out[i + 1] = np.asarray(out[i + 1]).astype(int).ravel()
    return out


if __name__ == "__main__":
    for source in SHA256:
        fetch(source)
    tasks = task_index()
    for side in ("dev", "final"):
        for source in SHA256:
            chosen = [t for t in tasks if t["split"] == side and t["source"] == source]
            print(side, source, len(chosen), "tasks", sorted({t["dataset"] for t in chosen}))
        print(side, "families:", len({t["family"] for t in tasks if t["split"] == side}))
    with open(Path(__file__).with_name("split.csv"), "w", newline="") as out:
        writer = csv.DictWriter(out, tasks[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(tasks)
