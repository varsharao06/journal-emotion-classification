"""Render learning curves and grouped validation errors from aggregate counts."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import LinearSegmentedColormap


def plot(report, path=None):
    colors = ["#142f47", "#047965", "#be5625"]
    with plt.rc_context({"font.family": "DejaVu Sans", "text.color": colors[0],
                         "axes.labelcolor": colors[0], "xtick.color": colors[0],
                         "ytick.color": colors[0], "svg.hashsalt": "journal",
                         "svg.fonttype": "none", "axes.spines.top": False,
                         "axes.spines.right": False}):
        fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5))
        fig.subplots_adjust(left=.07, bottom=.18, top=.78, right=.99, wspace=.36)
        x, train_acc, val_acc = np.array(report["curve"]).T
        a.plot(x, train_acc, "o--", color=colors[2], label="Training", linewidth=2)
        a.plot(x, val_acc, "o-", color=colors[1], label="Validation", linewidth=2.6)
        a.set(ylim=(0.32, 1.05), xlim=(x[0]-72, x[-1]+72))
        a.set_xticks(x, labels=[round(v) for v in x])
        a.set_xlabel("Mean training rows per fold", labelpad=10)
        a.yaxis.set_major_formatter(PercentFormatter(1))
        for i, j in zip(x, val_acc):
            a.text(i, j-.07, f"{j:.1%}", ha="center", color=colors[1], weight="bold")
        a.grid(axis="y", color="#e4ebf1")
        a.set_axisbelow(True)
        a.spines[["left", "bottom"]].set_visible(False)
        a.legend(loc="upper left", bbox_to_anchor=(0,.89), frameon=False, ncol=2)
        cm = np.array(report["matrix"])
        cmap = LinearSegmentedColormap.from_list("ink", ["#f2f7fa", "#86c4bc", "#005453"])
        b.imshow(cm, cmap=cmap, vmin=0, aspect="auto")
        labels = report["labels"]
        b.set_xticks(range(len(labels)), labels, rotation=28, ha="right", fontsize=9)
        b.set_yticks(range(len(labels)), labels)
        b.spines[:].set_visible(False)
        for axis in (a, b):
            axis.tick_params(length=0, pad=7)
        for (i, j), n in np.ndenumerate(cm):
            b.text(j, i, str(n), ha="center", va="center",
                   color="white" if i == j else colors[0], weight="bold" if i == j else "normal")
        for pos, title, subtitle in [
            (.04, "Learning curve", "State accuracy across five grouped folds"),
            (.54, "Where predictions differ", "Rows show labeled states. Columns show predictions.")]:
            fig.text(pos, .91, title, size=16, weight="bold")
            fig.text(pos, .84, subtitle, size=11)
        if path:
            fig.savefig(path, bbox_inches="tight", metadata={"Date": None})
        return fig


if __name__ == "__main__":
    plot(json.loads(Path("runs/metrics.json").read_text()), "runs/performance.svg")
