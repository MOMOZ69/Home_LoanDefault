"""Feature experiments using the original notebook split and fitted benchmark."""

import json

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer
from feature_inputs import history, augment

out = Path("efficiency/features")
out.mkdir(exist_ok=True)
base = joblib.load(folder / "Tuned.joblib")
val_probs["Original"] = predict(base, X_val)
ref = pd.read_csv(folder / "validation.csv", index_col=0).loc["Tuned"]
np.testing.assert_allclose(metrics(y_val, val_probs["Original"])["AP"], ref.AP)
folder = out
print("Building historical features")
extra = history(DATA_DIR)
for split in [X_train, X_val]:
    assert split.index.is_unique


def enriched(x):
    return augment(x, extra)


xt, xv = map(enriched, [X_train, X_val])
assert list(xt) == list(xv) and xt.index.equals(y_train.index) and xv.index.equals(y_val.index)
new = list(xt.columns[len(X_train.columns) :])
print(new)
(out / "columns.json").write_text(json.dumps(list(xt.columns), indent=2))
prep = clone(tree_prep)
prep.transformers = list(prep.transformers) + [
    ("added", FunctionTransformer(np.asarray, kw_args={"dtype": "float64"}), new)
]
X_train, X_val = xt, xv
for name, settings in [
    ("Extended", {}),
    (
        "ExtendedReg",
        dict(
            n_estimators=260,
            learning_rate=0.045,
            num_leaves=24,
            reg_lambda=8,
            colsample_bytree=0.65,
            random_state=73,
        ),
    ),
]:
    pipe = build(prep, clone(base.named_steps["model"]).set_params(**settings))
    benchmark(name, pipe, model__categorical_feature=cat_idx)
    reloaded = joblib.load(out / (name + ".joblib"))
    np.testing.assert_allclose(predict(reloaded, X_val), val_probs[name])
    pd.Series(
        pipe.named_steps["model"].booster_.feature_importance("gain"),
        index=cat_cols + num_cols + new,
    ).sort_values(ascending=False).to_csv(out / (name + "_gain.csv"))
exec(Path("efficiency/feature_report.py").read_text())
