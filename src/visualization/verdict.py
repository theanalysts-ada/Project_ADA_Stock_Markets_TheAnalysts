import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.visualization.plots import BUY_HOLD, DAY, ETF, NIGHT, STOCK


def plot_wealth_after_costs(series: dict[str, pd.DataFrame], title: str) -> plt.Figure:
    """Figure V1: value of $1 held overnight after each cost, and buy-and-hold.

    Args:
        series: Dictionary {name: output of wealth_after_costs}, one panel per entry.
        title: Title of the figure.

    Returns:
        The figure.
    """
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


def plot_witness(auc: pd.Series, coefs: pd.DataFrame, title: str) -> plt.Figure:
    """Figure V2: AUC of the model each test year, and the mean weight of each feature.

    Args:
        auc: AUC by test year, output of walk_forward.
        coefs: Coefficients by test year and feature, output of walk_forward.
        title: Title of the figure.

    Returns:
        The figure.
    """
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


def plot_lineup(table: pd.DataFrame, title: str) -> plt.Figure:
    """Figure V0: share of the stock-nights, of the night return and of the night - day gap of each suspect.

    Args:
        table: Output of lineup.
        title: Title of the figure.

    Returns:
        The figure.
    """
    t = table.drop("All stock-nights").iloc[::-1]
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for k, (col, color) in enumerate([("share of the nights (%)", BUY_HOLD), ("share of the night return (%)", STOCK),
                                      ("share of the gap (%)", NIGHT)]):
        ax.barh(y + 0.27 * (1 - k), t[col], height=0.27, color=color, label=col.replace(" (%)", "").capitalize())
    ax.axvline(0, color="black", lw=0.8)
    ax.set(yticks=y, yticklabels=t.index, xlabel="%", title=title)
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    return fig


def plot_sharper_witness(auc_old: pd.Series, auc_new: pd.Series, importance: pd.Series, title: str) -> plt.Figure:
    """Figure V3: AUC of the two models each test year, and the clues the new model relies on most.

    Args:
        auc_old: AUC by test year of the logistic regression, output of walk_forward.
        auc_new: AUC by test year of the gradient boosting, output of boosted_witness.
        importance: Drop in AUC by clue, output of clue_importance.
        title: Title of the figure.

    Returns:
        The figure.
    """
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    left.bar(auc_old.index - 0.2, auc_old, width=0.4, color=BUY_HOLD, label="Logistic regression")
    left.bar(auc_new.index + 0.2, auc_new, width=0.4, color=NIGHT, label="Gradient boosting")
    left.axhline(0.5, color="black", lw=0.8)
    left.set(ylim=(0.45, 0.6), xticks=auc_new.index[::2], title="Predictive power (0.5 = coin toss)",
             xlabel="Test year", ylabel="AUC")
    left.legend(fontsize=9)
    top = importance.sort_values().tail(10)
    right.barh(top.index, top, color=NIGHT)
    right.set(title="Most useful clues, 2020", xlabel="Drop in AUC when the clue is shuffled")
    fig.suptitle(title)
    return fig


def plot_strategies(books: dict[str, pd.Series], title: str, cost_bp: int = 5) -> plt.Figure:
    """Figure V4: value of $1 for each strategy, without costs and after cost_bp per round trip.

    Args:
        books: Output of strategy_books (night return of each strategy, NaN = no stock held).
        title: Title of the figure.
        cost_bp: Cost per round trip (bp), paid only on nights with a stock held.

    Returns:
        The figure.
    """
    fig, ax = plt.subplots()
    for (name, r), color in zip(books.items(), [BUY_HOLD, STOCK, ETF, NIGHT, DAY]):
        held, r = r.notna(), r.fillna(0)  # no stock held: cash, no cost
        ax.plot(r.index, (1 + r).cumprod(), color=color, label=f"{name}, no cost")
        ax.plot(r.index, ((1 + r) * (1 - cost_bp / 1e4 * held)).cumprod(), color=color, ls="--",
                label=f"{name}, {cost_bp} bp")
    ax.axhline(1, color="black", lw=0.8)
    ax.set(yscale="log", title=title, xlabel="Date", ylabel="Value of $1 (log scale)")
    ax.legend(ncol=2, fontsize=9)
    return fig
