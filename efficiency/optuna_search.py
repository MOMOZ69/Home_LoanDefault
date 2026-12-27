"""Called by blend_train.py --optuna after preparing the original development split."""

import json

import optuna
import gc
from sklearn.model_selection import StratifiedKFold

dest = Path("efficiency/optuna_run")
dest.mkdir(exist_ok=True)
assert list(xt) == json.loads((work / "settings.json").read_text())["columns"]
reference = joblib.load(work / "LightGBM.joblib")
prep = clone(reference.named_steps["prep"])
optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(
    study_name="home_loan_auc",
    direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=42),
    storage="sqlite:///" + (dest / "study.db").resolve().as_posix(),
    load_if_exists=True,
)
if not study.trials:
    study.enqueue_trial(
        dict(
            n_estimators=346,
            learning_rate=0.05,
            max_depth=-1,
            num_leaves=32,
            min_child_samples=200,
            reg_alpha=0.0,
            reg_lambda=12.0,
            subsample=1.0,
            colsample_bytree=0.55,
        )
    )


def completed():
    return [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]


def export_trials():
    pd.DataFrame(
        [
            dict(
                trial=t.number,
                mean_auc=t.value,
                seconds=t.duration.total_seconds(),
                **t.user_attrs,
                **t.params
            )
            for t in completed()
        ]
    ).to_csv(dest / "trials.csv", index=False)


folds = []
if len(completed()) < 30:
    for j, (a, v) in enumerate(
        StratifiedKFold(3, shuffle=True, random_state=42).split(xt, y_train)
    ):
        print("Preparing fold", j + 1)
        transform = clone(prep)
        train = transform.fit_transform(xt.iloc[a])
        data = lgb.Dataset(
            train,
            label=y_train.iloc[a].to_numpy(),
            categorical_feature=cat_idx,
            params=dict(feature_pre_filter=False, num_threads=4, verbosity=-1),
        ).construct()
        del train
        folds.append((data, transform.transform(xt.iloc[v]), y_train.iloc[v].to_numpy()))


def objective(trial):
    params = dict(
        n_estimators=trial.suggest_int("n_estimators", 180, 500),
        learning_rate=trial.suggest_float("learning_rate", 0.025, 0.10, log=True),
        max_depth=trial.suggest_categorical("max_depth", [-1, 6, 8, 10]),
        num_leaves=trial.suggest_int("num_leaves", 12, 48),
        min_child_samples=trial.suggest_int("min_child_samples", 80, 480),
        reg_alpha=trial.suggest_float("reg_alpha", 0, 6),
        reg_lambda=trial.suggest_float("reg_lambda", 1, 35, log=True),
        subsample=trial.suggest_float("subsample", 0.7, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.35, 0.85),
    )
    n = params.pop("n_estimators")
    params.update(
        objective="binary",
        metric="None",
        random_state=42,
        num_threads=4,
        verbosity=-1,
        force_col_wise=True,
        feature_pre_filter=False,
        subsample_freq=int(params["subsample"] < 1),
    )
    values = []
    for j, (data, X, y) in enumerate(folds):
        m = lgb.train(params, data, num_boost_round=n)
        auc = float(roc_auc_score(y, m.predict(X, num_threads=4)))
        values.append(auc)
        trial.set_user_attr("fold_" + str(j + 1), auc)
        print("Trial", trial.number, "fold", j + 1, "AUC", round(auc, 6))
    return float(np.mean(values))


def checkpoint(study, trial):
    export_trials()
    print("Completed", len(completed()), "best", study.best_trial.number, study.best_value)


if len(completed()) < 30:
    study.optimize(objective, n_trials=30 - len(completed()), callbacks=[checkpoint])
assert len(completed()) == 30
export_trials()
folds.clear()
gc.collect()
winner = study.best_params.copy()
winner["feature_pre_filter"] = False
winner["subsample_freq"] = int(winner["subsample"] < 1)
print("Refitting", winner)
pipeline = clone(reference).set_params(**{"model__" + k: v for k, v in winner.items()})
pipeline.fit(xt, y_train, model__categorical_feature=cat_idx)
joblib.dump(pipeline, dest / "best.joblib", compress=2)
exec(Path("efficiency/optuna_report.py").read_text())
