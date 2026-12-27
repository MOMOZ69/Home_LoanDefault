from prepare import prepare

prepare(globals())
scores = {}
with threadpool_limits(limits=4):
    for name in ["Tuned", "LightGBM", "HistGB", "Logistic"]:
        model = joblib.load(folder / (name + ".joblib"))
        t = perf_counter()
        scores[name] = predict(model, X_val)
        print(name, perf_counter() - t, metrics(y_val, scores[name]))
        del model
exec(Path("efficiency/compare.py").read_text())
