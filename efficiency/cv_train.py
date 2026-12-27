"""Collect repayment timing features one batch at a time."""

from pathlib import Path
import pandas as pd

blocks = []


def timing(b, delay):
    t = b[["due", "amount", "late", "last_day", "dpd"]].copy()
    t["delay"] = delay
    t["early"] = (-delay).clip(lower=0)
    t["severe"] = (delay >= 7).astype(float).where(delay.notna())
    t["late_date"] = t.due.where(delay > 0)
    t["version"] = b.index.get_level_values("NUM_INSTALMENT_VERSION")
    g = t.groupby(level=0)
    full = g.agg(
        PAY_EARLY=("early", "mean"),
        PAY_SD=("delay", "std"),
        PAY_LAST=("last_day", "max"),
        PAY_FIRST=("due", "min"),
        PAY_LAST_LATE=("late_date", "max"),
        PAY_VERSION=("version", "max"),
        PAY_SEVERE=("severe", "mean"),
        PAY_AMOUNT=("amount", "mean"),
        PAY_PEAK=("amount", "max"),
    )
    recent = (
        t[t.due >= -365]
        .groupby(level=0)
        .agg(
            YR_DUE=("due", "size"),
            YR_DELAY=("delay", "mean"),
            YR_ARREARS=("dpd", "max"),
            YR_LATE=("late", "mean"),
            YR_AMOUNT=("amount", "sum"),
            YR_EARLY=("early", "mean"),
        )
    )
    blocks.append(full.join(recent))


if __name__ == "__main__":
    from prepare import prepare

    prepare(globals(), timing)
    exec(Path("efficiency/cv_search.py").read_text())
