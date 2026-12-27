"""Validation is evaluated after the training-only Optuna study is locked."""

import json

from blend_helpers import score_blend

winner["feature_pre_filter"] = False
if pipeline.named_steps["model"].get_params().get("feature_pre_filter") is not False:
    pipeline = clone(pipeline).set_params(model__feature_pre_filter=False)
    pipeline.fit(xt, y_train, model__categorical_feature=cat_idx)
    joblib.dump(pipeline, dest / "best.joblib", compress=2)
checks = []
for j, (a, v) in enumerate(
    StratifiedKFold(3, shuffle=True, random_state=42).split(xt, y_train)
):
    check = clone(pipeline)
    check.fit(xt.iloc[a], y_train.iloc[a], model__categorical_feature=cat_idx)
    actual = roc_auc_score(y_train.iloc[v], predict(check, xt.iloc[v]))
    expected = study.best_trial.user_attrs["fold_" + str(j + 1)]
    checks.append(dict(fold=j + 1, search_auc=expected, pipeline_auc=actual))
    print("Pipeline verification", checks[-1])
    del check
pd.DataFrame(checks).to_csv(dest / "verification.csv", index=False)
loaded = joblib.load(dest / "best.joblib")
with threadpool_limits(limits=4):
    p_new = predict(loaded, xv)
    np.testing.assert_allclose(p_new, predict(pipeline, xv), atol=1e-12, rtol=0)
    predictions = {
        "Baseline": predict(reference, xv),
        "TwoModel": score_blend(xv, work),
        "ThreeModel": score_blend(xv, work / "full"),
        "Optuna": p_new,
    }
print("Saved model scores verified")
y = y_val.to_numpy()
k = 6646
orders = {}
rows = []
for name, p in predictions.items():
    order = np.argsort(-p)
    orders[name] = order
    t = p[order[k - 1]]
    tn, fp, fn, tp = confusion_matrix(y, p >= t).ravel()
    assert tp + fp == k
    half = p[order[y[order].cumsum().searchsorted(y.sum() / 2)]]
    rows.append(
        dict(
            model=name,
            **metrics(y, p),
            accuracy=(tp + tn) / len(y),
            precision=tp / k,
            recall=tp / y.sum(),
            F1=2 * tp / (k + y.sum()),
            TP=tp,
            FP=fp,
            TN=tn,
            FN=fn,
            cutoff=t,
            reviews_for_half=(p >= half).sum()
        )
    )
table = pd.DataFrame(rows).set_index("model")
table.to_csv(dest / "validation.csv")
print(table.to_string())
np.testing.assert_array_equal(table.TP.iloc[:3], [1939, 1943, 1937])
rng = np.random.default_rng(42)
draws = []
for _ in range(1000):
    counts = np.bincount(rng.integers(len(y), size=len(y)), minlength=len(y))
    hits = {}
    for name, order in orders.items():
        w = counts[order]
        last = w.cumsum().searchsorted(k)
        w[last] = k - w[:last].sum()
        hits[name] = w[: last + 1] @ y[order[: last + 1]]
    draws.append(hits)
samples = pd.DataFrame(draws)
interval = samples.rsub(samples.Optuna, axis=0).quantile([0.025, 0.975]).T
interval.to_csv(dest / "intervals.csv")
print(interval)
metadata = dict(
    columns=list(xt),
    trial=study.best_trial.number,
    mean_auc=study.best_value,
    parameters=winner,
    capacity=k,
    seed=42,
    folds=3,
    validation_rows=len(y),
    training_rows=len(xt),
    versions=dict(
        optuna=optuna.__version__, lightgbm=lgb.__version__, sklearn=sklearn.__version__
    ),
)
(dest / "settings.json").write_text(json.dumps(metadata, indent=2))
print("Complete")
