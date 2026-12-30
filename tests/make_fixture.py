"""Write the Python results that tests/app.test.js holds the browser version to."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trueodds import Anchored  # noqa: E402

data = json.loads((ROOT / "data/adult.json").read_text())
ask = [0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1]
out = {"ask": ask, "expected": {}}
for key, model in data["models"].items():
    for n in (100, 1000):
        fit = Anchored().fit(model["calibration_prob"][:n], data["calibration"]["y_true"][:n])
        out["expected"][f"{key}/{n}"] = [round(v, 6) for v in fit.predict(ask).tolist()]
(ROOT / "tests/anchored_fixture.json").write_text(json.dumps(out, indent=1) + "\n")
