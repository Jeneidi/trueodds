"""A real drift test: city records, a model trained and calibrated years earlier, a few fresh labels.

Months from each source's start: train 0-17, old calibration 18-23, fresh calibration 39-41,
two empty months so fresh labels are known in time, test 44-49.
"""

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import csv  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import urllib.parse  # noqa: E402
import urllib.request  # noqa: E402
import zlib  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.compose import make_column_transformer  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder  # noqa: E402

from data import CACHE  # noqa: E402
from methods import brier, logloss, temperature, beta, isotonic, anchored  # noqa: E402
from run import debiased_error  # noqa: E402

PER_MONTH = 1500
WINDOWS = {"train": (0, 18), "old": (18, 24), "fresh": (39, 42), "test": (44, 50)}


def days(row, start, end):
    if not row.get(end):
        return None
    return (np.datetime64(row[end][:19]) - np.datetime64(row[start][:19])) / np.timedelta64(1, "D")


def is_in(field, *values):
    return lambda r: int(any(v in r.get(field, "").lower() for v in values)) if r.get(field) else None


def within(start, end, limit):
    """1 if closed within the limit. Never closed counts as 0."""
    return lambda r: int((d := days(r, start, end)) is not None and 0 <= d <= limit)


def outcome(field):
    def label(r):
        text = r.get(field, "").lower()
        if not text:
            return None
        for i, key in enumerate(("adopt", "transfer", "return", "euth")):
            if key in text or (key == "return" and "rto" in text) or (key == "euth" and "euthan" in text):
                return i
        return 4
    return label


# name: split, host, id, date field, first month, label, extra fields the label needs, features, filter
SOURCES = {
    "chicago_crimes": ("dev", "data.cityofchicago.org", "ijzp-q8t2", "date", "2018-01",
                       lambda r: int(r["arrest"]) if "arrest" in r else None, ["arrest"],
                       ["primary_type", "description", "location_description", "domestic", "district"], ""),
    "kansas_city_311": ("dev", "data.kcmo.org", "d4px-6rwg", "open_date_time", "2021-04",
                        within("open_date_time", "resolved_date", 7), ["resolved_date"],
                        ["issue_type", "issue_sub_type", "report_source", "council_district", "department_work_group"], ""),
    "la_crime": ("dev", "data.lacity.org", "2nrs-mtv8", "date_occ", "2020-01",
                 is_in("status_desc", "arrest"), ["status_desc"],
                 ["area_name", "crm_cd_desc", "vict_sex", "vict_age", "premis_desc", "weapon_desc", "time_occ"], ""),
    "chicago_food": ("final", "data.cityofchicago.org", "4ijn-s7e5", "inspection_date", "2018-01",
                     is_in("results", "fail"), ["results"],
                     ["facility_type", "risk", "zip", "inspection_type"], ""),
    "chicago_crashes": ("final", "data.cityofchicago.org", "85ca-t3if", "crash_date", "2018-01",
                        is_in("crash_type", "injury and"), ["crash_type"],
                        ["posted_speed_limit", "traffic_control_device", "weather_condition", "lighting_condition",
                         "first_crash_type", "trafficway_type", "roadway_surface_cond", "prim_contributory_cause",
                         "num_units", "street_direction"], ""),
    "austin_animals": ("final", "data.austintexas.gov", "9t4d-g238", "datetime", "2018-01",
                       outcome("outcome_type"), ["outcome_type"],
                       ["animal_type", "age_upon_outcome", "breed", "color"], ""),
    "nyc_collisions": ("final", "data.cityofnewyork.us", "h9gi-nx95", "crash_date", "2018-01",
                       lambda r: int(float(r.get("number_of_persons_injured") or 0) > 0), ["number_of_persons_injured"],
                       ["borough", "crash_time", "contributing_factor_vehicle_1", "contributing_factor_vehicle_2",
                        "vehicle_type_code1", "vehicle_type_code2"], ""),
    "nyc_311": ("final", "data.cityofnewyork.us", "erm2-nwe9", "created_date", "2020-01",
                within("created_date", "closed_date", 3), ["closed_date"],
                ["agency", "complaint_type", "descriptor", "location_type", "borough", "open_data_channel_type"], ""),
    "sonoma_animals": ("final", "data.sonomacounty.ca.gov", "924a-vesw", "intake_date", "2018-01",
                       outcome("outcome_type"), ["outcome_type", "outcome_date"],
                       ["type", "breed", "color", "sex", "size", "intake_type", "intake_subtype", "intake_condition",
                        "intake_jurisdiction"], ""),
    "norfolk_animals": ("final", "data.norfolk.gov", "vfm4-5wv6", "intake_date", "2018-01",
                        outcome("outcome_type"), ["outcome_type", "outcome_date"],
                        ["animal_type", "sex", "years_old", "primary_breed", "primary_color", "intake_type",
                         "intake_subtype"], ""),
    "dallas_animals": ("final", "www.dallasopendata.com", "uyte-zi7f", "intake_date", "2022-10",
                       outcome("outcome_type"), ["outcome_type", "outcome_date"],
                       ["animal_type", "animal_breed", "intake_type", "intake_subtype", "reason", "intake_condition",
                        "chip_status", "animal_origin"], ""),
    "sf_ambulances": ("final", "data.sf.gov", "nuek-vuh3", "received_dttm", "2018-01",
                      lambda r: int(bool(r.get("transport_dttm"))), ["transport_dttm"],
                      ["call_type", "original_priority", "call_type_group", "battalion", "station_area",
                       "neighborhoods_analysis_boundaries"], "unit_type='MEDIC'"),
    "montgomery_crashes": ("final", "data.montgomerycountymd.gov", "bhju-22kf", "crash_date_time", "2018-01",
                           is_in("acrs_report_type", "injury", "fatal"), ["acrs_report_type"],
                           ["hit_run", "route_type", "collision_type", "weather", "surface_condition", "light",
                            "traffic_control", "driver_substance_abuse", "junction", "number_of_lanes"], ""),
}


def fetch(name):
    split, host, ident, date, first, _, extra, features, where = SOURCES[name]
    path = CACHE / f"shift-{name}.json.gz"
    if path.exists():
        return
    start, rows = np.datetime64(first), {}
    for window, (a, b) in WINDOWS.items():
        rows[window] = []
        for m in range(a, b):
            lo, hi = (start + np.timedelta64(k, "M") for k in (m, m + 1))
            clause = f"{date} >= '{lo}-01T00:00:00' AND {date} < '{hi}-01T00:00:00'" + (f" AND {where}" if where else "")
            query = {"$select": ",".join([date, *extra, *features]), "$where": clause,
                     "$order": ":id", "$limit": PER_MONTH}
            url = f"https://{host}/resource/{ident}.json?" + urllib.parse.urlencode(query)
            request = urllib.request.Request(url, headers={"User-Agent": "calibration-bench"})
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(request, timeout=180) as response:
                        rows[window] += json.load(response)
                    break
                except OSError:
                    if attempt == 3:
                        raise
    with gzip.open(path, "wt") as handle:
        json.dump(rows, handle)


def known_in_time(row, window, first):
    """Keep a row only if its outcome was recorded before the next step needed it."""
    limit = {"train": 18, "old": 39, "fresh": 44}.get(window)
    done = row.get("outcome_date")
    return not (limit and done) or np.datetime64(done[:10]) < np.datetime64(first) + np.timedelta64(limit, "M")


def table(name):
    _, _, _, date, first, label, _, features, _ = SOURCES[name]
    with gzip.open(CACHE / f"shift-{name}.json.gz", "rt") as handle:
        rows = json.load(handle)
    out = {}
    for window, items in rows.items():
        kept = [(r, y) for r in items if (y := label(r)) is not None and known_in_time(r, window, first)]
        stamp = [np.datetime64(r[date][:19]) for r, _ in kept]
        hour = [str(t.astype("datetime64[h]").astype(int) % 24) for t in stamp]
        weekday = [str((t.astype("datetime64[D]").astype(int) + 3) % 7) for t in stamp]
        x = [[str(r.get(f) or "missing")[:60] for f in features] + [h, w] for (r, _), h, w in zip(kept, hour, weekday)]
        out[window] = np.array(x, dtype=object), np.array([y for _, y in kept])
    return out


def models(columns):
    every = list(range(columns))
    trees = make_pipeline(
        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan, max_categories=200, min_frequency=5),
        HistGradientBoostingClassifier(categorical_features=every, learning_rate=0.05, max_iter=400,
                                       early_stopping=True, random_state=0))
    net = make_pipeline(
        make_column_transformer((OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20), every)),
        MLPClassifier((128, 64), early_stopping=True, alpha=1e-3, random_state=0, max_iter=60))
    return {"boosted trees": trees, "neural net": net}


def score_source(name):
    parts = table(name)
    classes = np.unique(parts["train"][1])
    code = {c: i for i, c in enumerate(classes)}
    for w, (x, y) in parts.items():
        ok = np.isin(y, classes)
        parts[w] = x[ok], np.array([code[v] for v in y[ok]])
    ours, out = anchored(), []
    for model_name, model in models(parts["train"][0].shape[1]).items():
        model.fit(*parts["train"])
        p = {w: model.predict_proba(parts[w][0]).astype(float) for w in ("old", "fresh", "test")}
        y = {w: parts[w][1] for w in p}
        fixed = {"raw": p["test"], "old beta": beta(p["old"], y["old"], p["test"]),
                 "old anchored": ours(p["old"], y["old"], p["test"])}
        fresh_moved = ours(p["old"], y["old"], p["fresh"])
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        for size in (100, 300, 1000):
            for repeat in range(5):
                rows = rng.choice(len(y["fresh"]), min(size, len(y["fresh"])), replace=False)
                a, b = p["fresh"][rows], y["fresh"][rows]
                if len(np.unique(b)) < 2:
                    continue
                both = np.concatenate([p["old"], a]), np.concatenate([y["old"], b])
                results = {**fixed, "fresh temperature": temperature(a, b, p["test"]), "fresh beta": beta(a, b, p["test"]),
                           "fresh isotonic": isotonic(a, b, p["test"]), "fresh anchored": ours(a, b, p["test"]),
                           "pooled beta": beta(*both, p["test"]), "pooled anchored": ours(*both, p["test"]),
                           "chained anchored": ours(fresh_moved[rows], b, fixed["old anchored"])}
                for method, q in results.items():
                    q = np.clip(q, 1e-6, 1)
                    q = q / q.sum(1, keepdims=True)
                    out.append({"source": "shift", "dataset": name, "family": name, "model": model_name,
                                "classes": len(classes), "size": size, "repeat": repeat, "method": method,
                                "brier": brier(q, y["test"]), "logloss": logloss(q, y["test"]),
                                "cal_error": debiased_error(q, y["test"]), "seconds": 0})
    sizes = {w: len(v[1]) for w, v in parts.items()}
    return name, sizes, out


if __name__ == "__main__":
    chosen = [n for n, s in SOURCES.items() if s[0] == sys.argv[1]]
    if len(sys.argv) == 2:  # download only
        for n in chosen:
            fetch(n)
            print(n, flush=True)
        sys.exit()
    with open(sys.argv[2], "w", newline="") as handle, ProcessPoolExecutor(4) as pool:
        writer = None
        for n, sizes, rows in pool.map(score_source, chosen):
            print(n, sizes, flush=True)
            writer = writer or csv.DictWriter(handle, rows[0], lineterminator="\n")
            if handle.tell() == 0:
                writer.writeheader()
            writer.writerows(rows)
