"""Compare locked models and cutoffs, without reading test labels."""

import json

xv = enrich(X_val)
assert list(xv) == list(xt) and xv.index.equals(y_val.index)
loaded = joblib.load(out / "candidate.joblib")
pred = predict(loaded, xv)
np.testing.assert_allclose(pred, predict(pipe, xv))
ps = {
    "Original": predict(joblib.load(folder / "Tuned.joblib"), X_val),
    "ExtendedReg": predict(prev, xv.iloc[:, :186]),
    "Candidate": pred,
}
y = y_val.to_numpy()
k = 6646
oof_p = oof[:, i]
pr, rc, th = precision_recall_curve(y_train, oof_p)
f = 2 * pr * rc / np.maximum(pr + rc, 1e-15)
rules = {
    "training_f1": float(th[f[:-1].argmax()]),
    "training_half_recall": float(th[np.where(rc[:-1] >= 0.5)[0][-1]]),
    "default": 0.5,
}
(out / "settings.json").write_text(
    json.dumps(
        dict(
            features=list(xt),
            configs=configs,
            selected=i,
            trees=n,
            thresholds=rules,
            versions=[sklearn.__version__, lgb.__version__],
        ),
        indent=2,
    )
)
rows = []


def record(name, p, rule, t):
    tn, fp, fn, tp = confusion_matrix(y, p >= t).ravel()
    rows.append(
        dict(
            model=name,
            rule=rule,
            threshold=t,
            **metrics(y, p),
            reviews=tp + fp,
            TP=tp,
            FP=fp,
            FN=fn,
            TN=tn,
            accuracy=(tp + tn) / len(y),
            precision=tp / max(1, tp + fp),
            recall=tp / y.sum(),
            F1=2 * tp / (2 * tp + fp + fn)
        )
    )


orders = {}
for name, p in ps.items():
    order = np.argsort(-p)
    orders[name] = order
    record(name, p, "capacity", p[order[k - 1]])
    assert rows[-1]["reviews"] == k
    record(name, p, "descriptive_half", p[order[y[order].cumsum().searchsorted(y.sum() / 2)]])
assert rows[0]["TP"] == 1846 and rows[2]["TP"] == 1867
for rule, t in rules.items():
    record("Candidate", pred, rule, t)
results = pd.DataFrame(rows)
results.to_csv(out / "validation.csv", index=False)
print(results.to_string(index=False))
rng = np.random.default_rng(42)
samples = []
for _ in range(1000):
    counts = np.bincount(rng.integers(len(y), size=len(y)), minlength=len(y))
    hits = {}
    for name, order in orders.items():
        w = counts[order]
        last = w.cumsum().searchsorted(k)
        w[last] = k - w[:last].sum()
        hits[name] = w[: last + 1] @ y[order[: last + 1]]
    samples.append(hits)
samples = pd.DataFrame(samples)
bounds = samples.rsub(samples.Candidate, axis=0).quantile([0.025, 0.975]).T
bounds.to_csv(out / "intervals.csv")
print(bounds)
print("Complete")
