"""Use the fitted LightGBM candidates with the original model on prepared applicant rows."""

from pathlib import Path
import joblib
import numpy as np


def tree_mean(applicants):
    root = Path(__file__).resolve().parents[1]
    paths = [
        root / "step6_results/Tuned.joblib",
        root / "efficiency/candidates/Compact.joblib",
        root / "efficiency/candidates/Regularized.joblib",
    ]
    return np.mean(
        [joblib.load(path).predict_proba(applicants)[:, 1] for path in paths], axis=0
    )
