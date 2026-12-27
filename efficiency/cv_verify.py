"""Independently verify saved metrics, selection, and fitted model metadata."""

import sys, json, joblib, numpy as np, pandas as pd
from pathlib import Path

out = Path("efficiency/cv_run")
s = json.loads((out / "settings.json").read_text())
m = joblib.load(out / "candidate.joblib")
assert (
    list(m.feature_names_in_) == s["features"]
    and m.named_steps["model"].n_estimators_ == s["trees"]
)
f = pd.read_csv(out / "folds.csv")
assert len(f) == 9 and f.groupby("config").AUC.mean().idxmax() == s["selected"]
v = pd.read_csv(out / "validation.csv")
assert len(v) == 9 and (v.TP + v.FN == 4965).all() and (v.TN + v.FP == 56537).all()
for key, values in dict(
    accuracy=(v.TP + v.TN) / 61502,
    precision=v.TP / v.reviews,
    recall=v.TP / 4965,
    F1=2 * v.TP / (v.reviews + 4965),
).items():
    np.testing.assert_allclose(v[key], values)
print("Verified", len(s["features"]), "features and", s["trees"], "trees")
