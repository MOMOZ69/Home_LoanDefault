"""Executed by improve.py after notebook preprocessing."""

out = Path("efficiency/candidates")
out.mkdir(exist_ok=True)
original = folder
folder = out
for name in ["Tuned", "Logistic"]:
    val_probs[name] = predict(joblib.load(original / (name + ".joblib")), X_val)
ref = pd.read_csv(original / "validation.csv", index_col=0)
for name, p in val_probs.items():
    np.testing.assert_allclose(average_precision_score(y_val, p), ref.loc[name, "AP"])
capacity = int(ref.loc["Tuned", "flagged"])
y = y_val.to_numpy()


def report():
    rows = []
    for name, p in val_probs.items():
        cutoff = np.partition(p, -capacity)[-capacity]
        flag = p >= cutoff
        assert flag.sum() == capacity
        tn, fp, fn, tp = confusion_matrix(y, flag).ravel()
        rows.append(
            dict(
                model=name,
                **metrics(y, p),
                TP=tp,
                FP=fp,
                FN=fn,
                TN=tn,
                precision=tp / capacity,
                recall=tp / y.sum(),
                F1=2 * tp / (capacity + y.sum()),
                cutoff=cutoff
            )
        )
    frame = pd.DataFrame(rows).set_index("model")
    assert frame.loc["Tuned", "TP"] == 1846
    frame.to_csv(out / "validation.csv")
    print(frame.round(5).to_string())


report()


def light_model(**params):
    config = dict(
        n_estimators=160,
        learning_rate=0.055,
        num_leaves=24,
        min_child_samples=100,
        reg_lambda=3,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=4,
        verbosity=-1,
        force_col_wise=True,
    )
    return build(tree_prep, lgb.LGBMClassifier(**{**config, **params}))


for name, leaves, trees, seed in [("Compact", 12, 320, 42), ("Regularized", 24, 260, 73)]:
    pipe = light_model(
        n_estimators=trees,
        learning_rate=0.045,
        num_leaves=leaves,
        min_child_samples=200,
        reg_lambda=8,
        colsample_bytree=0.65,
        random_state=seed,
    )
    benchmark(name, pipe, model__categorical_feature=cat_idx)
    report()
val_probs["TreeMean"] = np.mean(
    [val_probs[n] for n in ["Tuned", "Compact", "Regularized"]], axis=0
)
report()
for c, weight in [(0.01, None), (1.0, None), (0.1, "balanced")]:
    name = "Balanced" if weight else "Logistic_" + str(c)
    pipe = build(
        linear_prep, LogisticRegression(C=c, class_weight=weight, max_iter=400, tol=1e-4)
    )
    benchmark(name, pipe)
    print("Iterations", pipe.named_steps["model"].n_iter_)
    report()
for name, p in val_probs.items():
    if name in ["TreeMean", "Tuned", "Logistic"]:
        continue
    check = joblib.load(out / (name + ".joblib"))
    np.testing.assert_allclose(predict(check, X_val.iloc[:256]), p[:256])
print("Verified saved candidates")
from ensemble import tree_mean

np.testing.assert_allclose(tree_mean(X_val), val_probs["TreeMean"])
# Paired applicant bootstrap. Reselect the highest scores in each resample.
orders = {name: np.argsort(-p) for name, p in val_probs.items()}
rng = np.random.default_rng(42)
samples = []
for _ in range(500):
    count = np.bincount(rng.integers(len(y), size=len(y)), minlength=len(y))
    hits = {}
    for name, order in orders.items():
        ranked = order[: capacity * 2]
        if count[ranked].sum() < capacity:
            ranked = order
        weights = count[ranked]
        last = weights.cumsum().searchsorted(capacity)
        weights[last] = capacity - weights[:last].sum()
        hits[name] = weights[: last + 1] @ y[ranked[: last + 1]]
    samples.append(hits)
bootstrap = pd.DataFrame(samples)
delta = bootstrap.sub(bootstrap.Tuned, axis=0).quantile([0.025, 0.975]).T
delta.to_csv(out / "delta_intervals.csv")
pd.DataFrame(scores).T.to_csv(out / "training.csv")
print(delta)
print("Complete")
