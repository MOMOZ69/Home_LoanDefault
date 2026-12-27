"""Audit the stored completed trials and summary metrics from the project root."""

import json, sqlite3, sys
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

root = Path("efficiency/optuna_run")
df = pd.read_csv(root / "trials.csv")
with sqlite3.connect((root / "study.db").resolve().as_uri() + "?mode=ro", uri=True) as conn:
    assert (
        conn.execute("select count(*) from trials where state='COMPLETE'").fetchone()[0] == 30
    )
assert len(df) == df.trial.nunique() == 30
folds = df[["fold_1", "fold_2", "fold_3"]]
assert np.isfinite(folds).all().all()
np.testing.assert_allclose(folds.mean(axis=1), df.mean_auc)
meta = json.loads((root / "settings.json").read_text())
assert meta["trial"] == df.loc[df.mean_auc.idxmax(), "trial"]
model = joblib.load(root / "best.joblib")
assert list(model.feature_names_in_) == meta["columns"]
params = model.named_steps["model"].get_params()
for key, value in meta["parameters"].items():
    assert params[key] == value, key
scores = pd.read_csv(root / "validation.csv")
assert (scores.TP + scores.FP == 6646).all() and (scores.TP + scores.FN == 4965).all()
assert (scores.TN + scores.FP == 56537).all()
for col, expected in dict(
    accuracy=(scores.TP + scores.TN) / 61502,
    precision=scores.TP / 6646,
    recall=scores.TP / 4965,
    F1=2 * scores.TP / (6646 + 4965),
).items():
    np.testing.assert_allclose(scores[col], expected)
check = pd.read_csv(root / "verification.csv")
print("Verified 30 trials, 90 scores, model, schema and validation counts")
print("Largest fold difference", abs(check.pipeline_auc - check.search_auc).max())
