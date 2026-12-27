"""Training-only model selection followed by one validation comparison."""

from sklearn.model_selection import StratifiedKFold
from feature_inputs import history, augment

out = Path("efficiency/cv_run")
out.mkdir(exist_ok=True)
old = Path("efficiency/features")
print("Building dated bureau and repayment summaries")
bureau_rows = pd.read_csv(
    DATA_DIR / "bureau.csv",
    usecols=[
        client,
        "DAYS_CREDIT",
        "DAYS_CREDIT_UPDATE",
        "DAYS_ENDDATE_FACT",
        "CREDIT_ACTIVE",
        "CREDIT_TYPE",
        "AMT_CREDIT_SUM",
        "AMT_CREDIT_SUM_DEBT",
        "AMT_CREDIT_MAX_OVERDUE",
    ],
)
b = bureau_rows.query("DAYS_CREDIT < 0 and DAYS_CREDIT_UPDATE <= 0").copy()
del bureau_rows
b["closed"] = b.DAYS_ENDDATE_FACT.where(b.DAYS_ENDDATE_FACT.between(-20000, -1))
b["active_amt"] = b.AMT_CREDIT_SUM.where(b.CREDIT_ACTIVE.eq("Active"))
b["recent"] = b.DAYS_CREDIT.ge(-180)
br = b.groupby(client).agg(
    B_FIRST=("DAYS_CREDIT", "min"),
    B_LAST=("DAYS_CREDIT", "max"),
    B_MEAN=("DAYS_CREDIT", "mean"),
    B_CLOSED=("closed", "max"),
    B_UPDATE=("DAYS_CREDIT_UPDATE", "max"),
    B_TYPES=("CREDIT_TYPE", "nunique"),
    B_ACTIVE_AMOUNT=("active_amt", "sum"),
    B_RECENT=("recent", "sum"),
    B_MAX=("AMT_CREDIT_SUM", "max"),
    B_AVG=("AMT_CREDIT_SUM", "mean"),
    B_OVER=("AMT_CREDIT_MAX_OVERDUE", "max"),
)
del b
pay = pd.concat(blocks, verify_integrity=True)
extra = history(DATA_DIR)


def enrich(frame):
    z = augment(frame, extra).join(pay).join(br)
    z["PAY_TO_INCOME"] = z.YR_AMOUNT / z.AMT_INCOME_TOTAL.where(z.AMT_INCOME_TOTAL > 0)
    z["LATE_CHANGE"] = z.YR_LATE - z.INST_LATE_RATE
    z["ANNUITY_CHANGE"] = z.AMT_ANNUITY / z.PAY_AMOUNT.where(z.PAY_AMOUNT > 0)
    return z
