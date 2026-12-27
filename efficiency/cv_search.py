exec(Path("efficiency/timing_features.py").read_text())
xt = enrich(X_train)
assert xt.index.equals(y_train.index)
prev = joblib.load(old / "ExtendedReg.joblib")
prep = clone(prev.named_steps["prep"])
prep.transformers = list(prep.transformers) + [
    (
        "timing",
        FunctionTransformer(np.asarray, kw_args={"dtype": "float64"}),
        list(xt.columns[186:]),
    )
]
configs = [(16, 0.055, 10, 0.65), (32, 0.05, 12, 0.55), (48, 0.045, 20, 0.8)]


def candidate(i, n):
    leaves, lr, reg, frac = configs[i]
    return clone(prev.named_steps["model"]).set_params(
        n_estimators=n,
        num_leaves=leaves,
        learning_rate=lr,
        reg_lambda=reg,
        colsample_bytree=frac,
        random_state=42,
        metric="auc",
    )


oof = np.zeros((len(xt), len(configs)))
cv = []
for fold, (a, v) in enumerate(
    StratifiedKFold(3, shuffle=True, random_state=42).split(xt, y_train)
):
    transformer = clone(prep)
    train = transformer.fit_transform(xt.iloc[a])
    valid = transformer.transform(xt.iloc[v])
    for i in range(len(configs)):
        m = candidate(i, 360)
        m.fit(
            train,
            y_train.iloc[a],
            categorical_feature=cat_idx,
            eval_set=[(valid, y_train.iloc[v])],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        p = m.booster_.predict(valid, num_threads=4, num_iteration=m.best_iteration_)
        oof[v, i] = p
        cv.append(
            dict(fold=fold, config=i, trees=m.best_iteration_, **metrics(y_train.iloc[v], p))
        )
        print(cv[-1])
        pd.DataFrame(cv).to_csv(out / "folds.csv", index=False)
    del train, valid
means = pd.DataFrame(cv).groupby("config").mean()
i = int(means.AUC.idxmax())
n = round(means.loc[i, "trees"])
print("Chosen", i, n)
pipe = build(prep, candidate(i, n))
pipe.fit(xt, y_train, model__categorical_feature=cat_idx)
joblib.dump(pipe, out / "candidate.joblib", compress=2)
exec(Path("efficiency/cv_report.py").read_text())
