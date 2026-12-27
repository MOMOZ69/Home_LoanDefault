"""Fold-local preprocessing and training-only weight selection."""

import itertools

baseline = joblib.load(out / "candidate.joblib")
prep = clone(baseline.named_steps["prep"])
prep.transformers = list(prep.transformers) + [
    (
        "recent",
        FunctionTransformer(np.asarray, kw_args={"dtype": "float64"}),
        list(xt.columns[215:]),
    )
]
models = {"LightGBM": clone(baseline.named_steps["model"])}
if "--full" in sys.argv:
    from catboost import CatBoostClassifier
    from xgboost import XGBClassifier

    models["CatBoost"] = CatBoostClassifier(
        iterations=450,
        learning_rate=0.055,
        depth=6,
        l2_leaf_reg=6,
        thread_count=4,
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
    )
    models["XGBoost"] = XGBClassifier(
        n_estimators=360,
        max_depth=5,
        learning_rate=0.05,
        min_child_weight=12,
        reg_lambda=10,
        colsample_bytree=0.7,
        tree_method="hist",
        n_jobs=4,
        random_state=42,
    )
    work = work / "full"
    work.mkdir(exist_ok=True)
else:
    models["HistGB"] = HistGradientBoostingClassifier(
        categorical_features=cat_idx,
        max_iter=200,
        max_leaf_nodes=20,
        learning_rate=0.065,
        l2_regularization=8,
        min_samples_leaf=150,
        early_stopping=False,
        random_state=42,
    )


def fit_model(name, rows):
    estimator = clone(models[name])
    transformer = clone(prep)
    options = {}
    if name == "LightGBM":
        options = {"model__categorical_feature": cat_idx}
    elif name == "CatBoost":
        # Preserve categorical labels using strings, including missing values.
        transformer = cat_transform()
        estimator.set_params(cat_features=cat_idx)
    elif name == "XGBoost":
        transformer = clone(linear_prep)
        transformer.transformers = list(transformer.transformers) + [
            ("extra", SimpleImputer(strategy="median"), list(xt.columns[165:]))
        ]
    pipeline = Pipeline([("prep", transformer), ("model", estimator)])
    with threadpool_limits(limits=4):
        pipeline.fit(xt.iloc[rows], y_train.iloc[rows], **options)
    return pipeline


def cat_transform():
    from sklearn.preprocessing import FunctionTransformer
    from blend_helpers import cat_frame

    return FunctionTransformer(cat_frame, kw_args={"columns": cat_cols})


def probability(pipe, rows):
    with threadpool_limits(limits=4):
        return predict(pipe, rows)


oof = pd.DataFrame(index=range(len(xt)), columns=list(models), dtype=float)
fold_scores = []
for fold, (a, v) in enumerate(
    StratifiedKFold(3, shuffle=True, random_state=42).split(xt, y_train)
):
    for name in models:
        print("Fitting", fold, name)
        fitted = fit_model(name, a)
        p = probability(fitted, xt.iloc[v])
        oof.loc[v, name] = p
        fold_scores.append(dict(fold=fold, model=name, **metrics(y_train.iloc[v], p)))
        print(fold_scores[-1])
        pd.DataFrame(fold_scores).to_csv(work / "folds.csv", index=False)
        del fitted
assert np.isfinite(oof.to_numpy()).all()
grid = []
for w in itertools.product(range(11), repeat=len(models)):
    if sum(w) != 10:
        continue
    weights = np.array(w) / 10
    p = oof.to_numpy() @ weights
    grid.append(dict(zip(models, weights), **metrics(y_train, p)))
rank = pd.DataFrame(grid).sort_values(["AUC", "AP"], ascending=False)
rank.to_csv(work / "weights.csv", index=False)
best = rank.iloc[0]
print("Training choice", best)
ps = {"Previous": probability(baseline, xv.iloc[:, :215])}
for name in models:
    fitted = fit_model(name, np.arange(len(xt)))
    path = work / (name + ".joblib")
    joblib.dump(fitted, path, compress=2)
    ps[name] = probability(fitted, xv)
    np.testing.assert_allclose(ps[name], probability(joblib.load(path), xv))
ps["Blend"] = sum(best[name] * ps[name] for name in models)
exec(Path("efficiency/blend_report.py").read_text())
