"""Compare all candidates on an equal-sized review queue."""

import json

y = y_val.to_numpy()
k = 6646
rows = []
orders = {}
if work.name == "full" and (work.parent / "settings.json").exists():
    from blend_helpers import score_blend

    with threadpool_limits(limits=4):
        ps["PriorBlend"] = score_blend(xv, work.parent)
for label, p in ps.items():
    order = np.argsort(-p)
    orders[label] = order
    t = p[order[k - 1]]
    tn, fp, fn, tp = confusion_matrix(y, p >= t).ravel()
    assert tp + fp == k
    half = p[order[y[order].cumsum().searchsorted(y.sum() / 2)]]
    rows.append(
        dict(
            model=label,
            **metrics(y, p),
            accuracy=(tp + tn) / len(y),
            precision=tp / k,
            recall=tp / y.sum(),
            F1=2 * tp / (k + y.sum()),
            TP=tp,
            FP=fp,
            TN=tn,
            FN=fn,
            reviews_for_half=(p >= half).sum()
        )
    )
table = pd.DataFrame(rows).set_index("model")
assert table.loc["Previous", "TP"] == 1915
np.testing.assert_allclose(table.loc["Previous", "AUC"], 0.7855316735873366)
table.to_csv(work / "validation.csv")
print(table.to_string())
(work / "settings.json").write_text(
    json.dumps(
        dict(columns=list(xt), weights={n: float(best[n]) for n in models}, capacity=k),
        indent=2,
    )
)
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
if "PriorBlend" in samples:
    samples.sub(samples.PriorBlend, axis=0).quantile([0.025, 0.975]).T.to_csv(
        work / "vs_prior_blend.csv"
    )
interval = samples.sub(samples.Previous, axis=0).quantile([0.025, 0.975]).T
interval.to_csv(work / "intervals.csv")
print(interval)
print("Complete")
from blend_helpers import score_blend

with threadpool_limits(limits=4):
    np.testing.assert_allclose(score_blend(xv, work), ps["Blend"])
print("Reloaded blend verified")
