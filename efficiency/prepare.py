"""Share the notebook development split across optional experiments."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from RunHomeLoan import run


def prepare(namespace, callback=None):
    namespace["payment_callback"] = callback
    run(namespace, development=True)
    spec = json.loads((namespace["folder"] / "selection.json").read_text())
    assert list(namespace["X_val"]) == spec["features"]
    assert len(namespace["y_val"]) == 61502
