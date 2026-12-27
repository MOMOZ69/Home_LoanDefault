"""Compare ranking rules at equal review capacity. Keep tied scores together."""

base = pd.read_csv(folder / "validation.csv", index_col=0)
limit = int(base.loc["Tuned", "flagged"])
for name, p in scores.items():
    np.testing.assert_allclose(
        average_precision_score(y_val, p), base.loc[name, "AP"], atol=1e-9
    )
tuned = joblib.load(folder / "Tuned.joblib")
matrix = tuned.named_steps["prep"].transform(X_val)
booster = tuned.named_steps["model"].booster_
times = {140: [], 100: []}
for runs in [(140, 100), (100, 140), (140, 100), (100, 140)]:
    for trees in runs:
        start = perf_counter()
        prob = booster.predict(matrix, num_iteration=trees, num_threads=4)
        times[trees].append(perf_counter() - start)
        if trees == 140:
            np.testing.assert_allclose(prob, scores["Tuned"])
        else:
            scores["Tuned100"] = prob
print("Median seconds for trees only", {n: float(np.median(t)) for n, t in times.items()})
scores["Tuned+HistGB"] = (scores["Tuned"] + scores["HistGB"]) / 2
scores["Tuned+Logistic"] = (scores["Tuned"] + scores["Logistic"]) / 2
rows = []
for name, p in scores.items():
    order = np.argsort(-p)
    sorted_p = p[order]
    k = np.flatnonzero(np.r_[sorted_p[:-1] != sorted_p[1:], True]) + 1
    tp = y_val.to_numpy()[order].cumsum()[k - 1]
    total = int(y_val.sum())
    for scenario, j in [
        ("current_capacity", k.searchsorted(limit, side="right") - 1),
        ("half_of_defaults", tp.searchsorted(total / 2)),
    ]:
        assert j >= 0
        threshold = sorted_p[k[j] - 1]
        tn, fp, fn, hits = confusion_matrix(y_val, p >= threshold).ravel()
        assert hits == tp[j] and hits + fp == k[j]
        rows.append(
            dict(
                scenario=scenario,
                model=name,
                threshold=threshold,
                reviews=k[j],
                TP=hits,
                FP=fp,
                FN=fn,
                TN=tn,
                precision=hits / k[j],
                recall=hits / total,
            )
        )
result = pd.DataFrame(rows)
assert result.iloc[0].TP == base.loc["Tuned", "TP"]
result.to_csv("efficiency/validation.csv", index=False)
print(result.to_string(index=False))

from review import review_flags

for name, trees in [("Tuned", None), ("Tuned100", 100)]:
    p, flags = review_flags(tuned, X_val, limit, trees)
    np.testing.assert_allclose(p, scores[name])
    expected = result[(result.model == name) & (result.scenario == "current_capacity")].iloc[0]
    assert flags.sum() == expected.reviews and y_val.to_numpy()[flags].sum() == expected.TP
print("Review checks passed")
