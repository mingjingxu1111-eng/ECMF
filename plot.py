from pathlib import Path
import argparse
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import TARGETS


def plot(path):
    scores = pd.read_csv(path / "metrics.csv")
    data = pd.read_csv(path / "base/holdout/clean/predictions.csv")
    fig, axes = plt.subplots(4, 1, figsize=(11, 11), layout="constrained")
    f = scores.query("metric=='f1'").sort_values("value")
    axes[0].bar(f.model, f.value, color="#267875")
    axes[0].set(ylabel="Positive F1", ylim=(0, 1))
    for ax, t in zip(axes[1:], TARGETS):
        ax.plot(data[t], color="#202842", label="Observed", lw=2)
        for m, c in [("persistence", "#898989"), ("rf", "#287877"), ("transformer", "#cf562c")]:
            if m + "_" + t in data:
                ax.plot(data[m + "_" + t], label=m, color=c)
        ax.set_xticks(range(0, len(data), 4), data.target[::4])
        ax.set_ylabel(t.upper() + " (%)")
        ax.grid(axis="y", alpha=0.2)
    axes[1].legend(ncol=4)
    fig.savefig(path / "holdout.png", dpi=180)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    plot(p.parse_args().path)
