"""Build as-of panels from long-format releases, without revised future values."""

import pandas as pd
import argparse


def asof(df, cutoff, first=False):
    data = df.copy()
    for key in ["published", "period"]:
        data[key] = pd.to_datetime(data[key])
    keep = data[(data.published <= cutoff) & (data.period <= cutoff)]
    keep = keep.sort_values("published").drop_duplicates(
        ["series", "period"], keep="first" if first else "last"
    )
    return keep.pivot(index="period", columns="series", values="value").sort_index()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("cutoff")
    p.add_argument("--first", action="store_true")
    a = p.parse_args()
    asof(pd.read_csv(a.csv), a.cutoff, a.first).to_csv("snapshot.csv")
