import pandas as pd
import numpy as np


def history(data):
    key = "SK_ID_CURR"
    df = pd.read_csv(
        data / "previous_application.csv",
        usecols=[
            key,
            "DAYS_DECISION",
            "AMT_CREDIT",
            "AMT_ANNUITY",
            "NAME_CONTRACT_STATUS",
            "CNT_PAYMENT",
        ],
    )
    df = df.loc[df.DAYS_DECISION < 0].copy()
    df["refused"] = df.NAME_CONTRACT_STATUS.eq("Refused")
    df["approved"] = df.NAME_CONTRACT_STATUS.eq("Approved")
    df["last_refusal"] = df.DAYS_DECISION.where(df.refused)
    df["approved_credit"] = df.AMT_CREDIT.where(df.approved)
    df["approved_payment"] = df.AMT_ANNUITY.where(df.approved)
    g = df.groupby(key)
    a = g.agg(
        LAST_DECISION=("DAYS_DECISION", "max"),
        LAST_REFUSAL=("last_refusal", "max"),
        FIRST_DECISION=("DAYS_DECISION", "min"),
        MAX_APPROVED=("approved_credit", "max"),
        AVG_PAYMENT=("approved_payment", "mean"),
        AVG_TERM=("CNT_PAYMENT", "mean"),
    )
    b = (
        df[df.DAYS_DECISION >= -180]
        .groupby(key)
        .agg(
            RECENT_REQUESTS=("refused", "size"),
            RECENT_REFUSALS=("refused", "sum"),
            RECENT_APPROVALS=("approved", "sum"),
        )
    )
    return a.join(b)


def augment(x, extra):
    z = x.join(extra, validate="one_to_one")

    def ratio(a, b):
        return a.div(b.where(b > 0))

    z["PAYMENT_COUNT_PROXY"] = ratio(z.AMT_CREDIT, z.AMT_ANNUITY)
    z["GOODS_GAP"] = z.AMT_CREDIT - z.AMT_GOODS_PRICE
    z["DEBT_INCOME"] = ratio(z.BUR_DEBT, z.AMT_INCOME_TOTAL)
    z["ACTIVE_SHARE"] = ratio(z.BUR_ACTIVE, z.BUR_ACCOUNTS)
    z["NEW_SHARE"] = ratio(z.BUR_NEW_365D, z.BUR_ACCOUNTS)
    z["PAYMENT_CHANGE"] = ratio(z.AMT_ANNUITY, z.AVG_PAYMENT)
    z["CREDIT_CHANGE"] = ratio(z.AMT_CREDIT, z.MAX_APPROVED)
    z["LATE_COUNT"] = (z.INST_LATE_RATE * z.INST_TIMED).round()
    z["MEAN_WHEN_LATE"] = ratio(z.INST_MEAN_DPD, z.INST_LATE_RATE)
    ext = z[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    z["EXT_MEAN"] = ext.mean(axis=1)
    z["EXT_SPREAD"] = ext.std(axis=1)
    z["EXT_PRODUCT"] = ext.prod(axis=1, min_count=3)
    return z
