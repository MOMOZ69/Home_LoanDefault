"""Reuse the prior 215 features and add recent history without test scoring."""

import json

exec(Path("efficiency/timing_features.py").read_text())
work = Path("efficiency/blend")
work.mkdir(exist_ok=True)
trend = pd.concat(windows, verify_integrity=True)
for a, c in [("Q1", "Q2"), ("H1", "H2")]:
    for col in ["LATE", "DAYS", "COUNT", "AMOUNT"]:
        trend[a + "_CHANGE_" + col] = trend[a + "_" + col] - trend[c + "_" + col]
card = pd.read_csv(
    DATA_DIR / "credit_card_balance.csv",
    usecols=[
        client,
        "MONTHS_BALANCE",
        "AMT_BALANCE",
        "AMT_CREDIT_LIMIT_ACTUAL",
        "AMT_DRAWINGS_ATM_CURRENT",
        "AMT_DRAWINGS_CURRENT",
        "SK_DPD",
    ],
)
card = card[card.MONTHS_BALANCE.between(-12, -1)].copy()
card["util"] = card.AMT_BALANCE / card.AMT_CREDIT_LIMIT_ACTUAL.where(
    card.AMT_CREDIT_LIMIT_ACTUAL > 0
)
cg = card.groupby(client).agg(
    CASH=("AMT_DRAWINGS_ATM_CURRENT", "sum"),
    TOTAL=("AMT_DRAWINGS_CURRENT", "sum"),
    PEAK_UTIL=("util", "max"),
    CARD_ARREARS=("SK_DPD", "max"),
)
cg["CASH_SHARE"] = cg.CASH / cg.TOTAL.where(cg.TOTAL > 0)
cg["UTIL_CHANGE"] = (
    card[card.MONTHS_BALANCE >= -3].groupby(client).util.mean()
    - card[card.MONTHS_BALANCE < -3].groupby(client).util.mean()
)
del card


def assemble(frame):
    return enrich(frame).join(trend).join(cg)


xt, xv = map(assemble, [X_train, X_val])
assert list(xt) == list(xv) and xt.index.equals(y_train.index) and xv.index.equals(y_val.index)
assert list(xt)[:215] == json.loads((out / "settings.json").read_text())["features"]
print("Prepared", xt.shape, xv.shape)
runner = "optuna_search.py" if "--optuna" in sys.argv else "blend_fit.py"
exec((Path("efficiency") / runner).read_text())
