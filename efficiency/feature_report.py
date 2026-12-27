y = y_val.to_numpy()
k = int(ref.flagged)
orders = {}
rows = []
for name, p in val_probs.items():
    order = np.argsort(-p)
    orders[name] = order
    hits = y[order].cumsum()
    half = hits.searchsorted(y.sum() / 2) + 1
    tp = hits[k - 1]
    assert (p >= p[order[k - 1]]).sum() == k
    rows.append(
        dict(
            model=name,
            **metrics(y, p),
            TP=tp,
            FP=k - tp,
            FN=y.sum() - tp,
            accuracy=1 - (k + y.sum() - 2 * tp) / len(y),
            precision=tp / k,
            recall=tp / y.sum(),
            cutoff=p[order[k - 1]],
            reviews_for_half=(p >= p[order[half - 1]]).sum()
        )
    )
table = pd.DataFrame(rows).set_index("model")
assert table.loc["Original", "TP"] == 1846
print(table.to_string())
table.to_csv(out / "validation.csv")
pd.DataFrame(scores).T.to_csv(out / "timing.csv")
rng = np.random.default_rng(42)
draws = []
for _ in range(1000):
    w = np.bincount(rng.integers(len(y), size=len(y)), minlength=len(y))
    row = {}
    for name, order in orders.items():
        c = w[order]
        last = c.cumsum().searchsorted(k)
        c[last] = k - c[:last].sum()
        row[name] = c[: last + 1] @ y[order[: last + 1]]
    draws.append(row)
d = pd.DataFrame(draws)
interval = d.sub(d.Original, axis=0).quantile([0.025, 0.975]).T
interval.to_csv(out / "intervals.csv")
print(interval)
print("Complete")
