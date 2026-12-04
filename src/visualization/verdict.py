import matplotlib.pyplot as plt
import numpy as np

from src.visualization.plots import BUY_HOLD, ETF, NIGHT, STOCK


def plot_wealth_after_costs(series, title):
    """Figure V1: value of $1 held overnight after each cost, and buy-and-hold."""
    fig, axes = plt.subplots(1, len(series), sharey=True, figsize=(5.2 * len(series), 4.6))
    for ax, (name, wealth) in zip(np.atleast_1d(axes), series.items()):
        costs = [c for c in wealth.columns if c.endswith(" bp")]
        for c, alpha in zip(costs, np.linspace(1, 0.3, len(costs))):  # lighter = higher cost
            ax.plot(wealth["date"], wealth[c], color=NIGHT, alpha=alpha, label=f"Overnight, {c}")
        ax.plot(wealth["date"], wealth["buy_hold"], color=BUY_HOLD, ls="--", label="Buy and hold, no cost")
        ax.axhline(1, color="black", lw=0.8)
        ax.set(yscale="log", title=name, xlabel="Date")
    np.atleast_1d(axes)[0].set_ylabel("Value of $1 (log scale)")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0))
    fig.suptitle(title)
    return fig


def plot_witness(auc, coefs, title):
    """Figure V2: AUC of the model each test year, and the mean weight of each feature."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6), width_ratios=[1, 1.2])
    left.bar(auc.index, auc, color=NIGHT)
    left.axhline(0.5, color="black", lw=0.8)
    left.set(ylim=(0.45, max(0.6, auc.max() + 0.01)), xticks=auc.index[::2], title="Predictive power (0.5 = coin toss)",
             xlabel="Test year", ylabel="AUC")
    weights = coefs.mean().sort_values()
    right.barh(weights.index, weights, xerr=coefs.std()[weights.index], color=NIGHT)
    right.axvline(0, color="black", lw=0.8)
    right.set(title="Weight of each clue (standardised)", xlabel="Mean coefficient ± std across years")
    fig.suptitle(title)
    return fig


def plot_strategies(books, title, cost_bp=5):
    """Figure V3: value of $1 for each strategy, without costs and after cost_bp per round trip."""
    fig, ax = plt.subplots()
    for (name, r), color in zip(books.items(), [BUY_HOLD, STOCK, ETF, NIGHT]):
        held, r = r.notna(), r.fillna(0)  # no stock held: cash, no cost
        ax.plot(r.index, (1 + r).cumprod(), color=color, label=f"{name}, no cost")
        ax.plot(r.index, ((1 + r) * (1 - cost_bp / 1e4 * held)).cumprod(), color=color, ls="--",
                label=f"{name}, {cost_bp} bp")
    ax.axhline(1, color="black", lw=0.8)
    ax.set(yscale="log", title=title, xlabel="Date", ylabel="Value of $1 (log scale)")
    ax.legend(ncol=2, fontsize=9)
    return fig
