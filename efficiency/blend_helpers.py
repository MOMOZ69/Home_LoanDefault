"""Keep string categories in the first columns for CatBoost."""


def cat_frame(x, columns):
    cat = x[columns].astype("string").fillna("__missing__").astype(str)
    return cat.join(x.drop(columns=columns).astype(float))


def score_blend(frame, directory):
    """Score prepared rows with the fitted pipelines and locked weights."""
    from pathlib import Path
    import json, joblib

    root = Path(directory)
    settings = json.loads((root / "settings.json").read_text())
    if list(frame) != settings["columns"]:
        raise ValueError("Expected the exact prepared feature list in settings.json")
    return sum(
        weight * joblib.load(root / (name + ".joblib")).predict_proba(frame)[:, 1]
        for name, weight in settings["weights"].items()
        if weight
    )
