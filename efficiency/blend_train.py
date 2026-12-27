"""Reuse notebook and CV aggregation, intercept per-installment history before disposal."""

from pathlib import Path

windows = []


def trends(b, delay):
    t = b[["due", "late", "dpd", "amount"]].copy()
    t["signed"] = delay
    tables = []
    for lo, hi, name in [
        (-90, 0, "Q1"),
        (-180, -90, "Q2"),
        (-180, 0, "H1"),
        (-365, -180, "H2"),
    ]:
        z = (
            t[(t.due > lo) & (t.due <= hi)]
            .groupby(level=0)
            .agg(
                LATE=("late", "mean"),
                COUNT=("due", "size"),
                DAYS=("signed", "mean"),
                MAX=("dpd", "max"),
                AMOUNT=("amount", "sum"),
            )
        )
        tables.append(z.add_prefix(name + "_"))
    windows.append(pd.concat(tables, axis=1))


from cv_train import timing, blocks
from prepare import prepare


def collect(batch, delay):
    timing(batch, delay)
    trends(batch, delay)


prepare(globals(), collect)
exec(Path("efficiency/blend_data.py").read_text())
