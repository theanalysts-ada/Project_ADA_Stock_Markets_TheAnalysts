import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from src.visualization.plots import BUY_HOLD, DAY, NIGHT

# Figure sizes, line widths and colours below are display choices only.
LIGHT = {"color": BUY_HOLD, "lw": 7, "alpha": 0.35}  # 5th-95th percentile of the placebo scores
DARK = {"color": BUY_HOLD, "lw": 7, "alpha": 0.8}  # 25th-75th percentile
DOT = {"color": DAY, "markeredgecolor": "black"}  # observed score


def plot_pair_scores(results: list[dict], column: str, test: dict, scale: float, xlabel: str,
                     title: str | None = None) -> plt.Figure:
    """Observed score of each pair against the range of its placebo scores, and the pooled score at the bottom.

    Args:
        results: List of outputs of load_results.
        column: "score" or "volume_score".
        test: Output of pooled_test with keep_draws=True, for the same column.
        scale: Factor applied to the values for display (100 for percentage points, 1 for log volume).
        xlabel: Label of the horizontal axis.
        title: Plot title.

    Returns:
        The figure.
    """
    names = [f"{r['buzz']} / {r['receiver']}" for r in results] + ["pooled"]
    observed = [r["real"][column] for r in results] + [test["score"]]
    placebos = [r["placebos"][column].dropna() for r in results] + [test["draws"]]

    fig, ax = plt.subplots(figsize=(8, 5.2))
    rows = np.arange(len(names))[::-1]
    for y, value, null in zip(rows, observed, placebos):
        low, q1, q3, high = np.percentile(np.asarray(null) * scale, [5, 25, 75, 95])
        ax.plot([low, high], [y, y], solid_capstyle="butt", **LIGHT)
        ax.plot([q1, q3], [y, y], solid_capstyle="butt", **DARK)
        ax.plot(value * scale, y, "o", ms=8, zorder=3, **DOT)
    # Reference line: zero for the overnight score, the mean of the pooled placebos for the volume score
    ax.axvline(0 if column == "score" else test["placebo_mean"] * scale, color="grey", lw=0.8, ls="--")
    ax.axhline(0.5, color="black", lw=0.6)  # separates the pairs from the pooled line
    ax.set_yticks(rows, names)
    ax.set_xlabel(xlabel)
    ax.set_title(title or "")

    # Legend entries without data
    ax.plot([], [], "o", label="observed (spikes of A)", **DOT)
    ax.plot([], [], label="placebos: 5th-95th percentile", **LIGHT)
    ax.plot([], [], label="placebos: 25th-75th percentile", **DARK)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=9, frameon=False)  # below the plot
    fig.tight_layout()
    return fig


def plot_pooled_null(test: dict, title: str | None = None) -> plt.Figure:
    """Histogram of the pooled placebo scores, with the observed pooled score and the smallest effect seen reliably.

    Args:
        test: Output of pooled_test with keep_draws=True for the overnight score (decimal form).
        title: Plot title.

    Returns:
        The figure.
    """
    draws = test["draws"] * 100
    threshold = np.percentile(draws, 95)  # a pooled score above it is in the top 5 % of chance: significant

    fig, ax = plt.subplots(figsize=(8, 4.5))
    _, _, bars = ax.hist(draws, bins=50, color=BUY_HOLD, edgecolor="white", label="what chance alone gives (placebos)")
    for bar in bars:
        if bar.get_x() + bar.get_width() / 2 >= threshold:
            bar.set_facecolor(NIGHT)
    ax.axvline(test["score"] * 100, color=DAY, lw=2.5,
               label=f"our result: {test['score'] * 100:.2f} points (p = {test['p']:.2f})")
    ax.axvline(test["min_detectable"] * 100, color="black", lw=1.5, ls="--",
               label=f"effect the test sees reliably: {test['min_detectable'] * 100:.2f}")

    # The dark bars get their own legend entry, second in the list
    handles, labels = ax.get_legend_handles_labels()
    handles.insert(1, Patch(facecolor=NIGHT, edgecolor="white"))
    labels.insert(1, f"significant zone (top 5 % of chance, above {threshold:.2f})")
    ax.legend(handles, labels, fontsize=9)
    ax.set_xlabel("Pooled score: excess overnight return (percentage points)")
    ax.set_ylabel("Number of draws")
    ax.set_title(title or "")
    fig.tight_layout()
    return fig
