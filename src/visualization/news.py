import matplotlib.pyplot as plt
import pandas as pd

from src.visualization.plots import BUY_HOLD, DAY, NIGHT


# Figure sizes, fonts, offsets and rounding below are display choices only.
def plot_filing_times(profile: pd.DataFrame) -> plt.Figure:
    """Figure N1: time of the day at which 8-Ks are filed (New York time).

    Args:
        profile: Share of filings per half-hour slot, from filing_time_profile.

    Returns:
        The figure.
    """
    fig, ax = plt.subplots()
    # 9.5 and 16 encode the reference US session, 09:30 to 16:00 New York time.
    ax.axvspan(9.5, 16, color=DAY, alpha=0.12, label="Trading session (9:30–16:00)")
    slots = profile.index
    # Offsets 0.14/0.36 and width 0.22 fit two bars inside each half-hour slot.
    ax.bar(slots + 0.14, profile["earnings"], width=0.22, color=NIGHT, label="Earnings 8-Ks (item 2.02)")
    ax.bar(slots + 0.36, profile["other 8-K"], width=0.22, color=BUY_HOLD, label="Other 8-Ks")
    ax.set(xlim=(0, 24), xticks=range(0, 25, 2), title="When do firms file their news?",
           xlabel="Filing time, New York (30-minute slots)", ylabel="Share of filings (%)")
    ax.legend(loc="upper left")
    return fig


def plot_news_exclusions(gaps: pd.DataFrame) -> plt.Figure:
    """Annualized gaps and their 21-session block-bootstrap intervals.

    Args:
        gaps: Gap tables from session_gap_table, for "With dividends" and "Price only" (first index level).

    Returns:
        The figure.
    """
    fig, ax = plt.subplots(figsize=(8.2, 4.5), layout="constrained")
    baseline = gaps.loc["With dividends"]
    y = list(range(len(baseline)))[::-1]
    for offset, label, color in [(0.12, "With dividends", NIGHT), (-0.12, "Price only", DAY)]:
        data = gaps.loc[label]
        ax.hlines([i + offset for i in y], data["CI low"], data["CI high"], color=color)
        ax.plot(data["gap (%)"], [i + offset for i in y], "o", color=color, label=label)
    ax.axvline(0, color=BUY_HOLD, ls="--", lw=1)
    ax.set(yticks=y, yticklabels=baseline.index,
           xlabel="Annualized overnight − intraday gap (%) · 95% interval")
    ax.legend()
    return fig


def plot_news_types(news_types: dict[str, pd.DataFrame | pd.Series]) -> plt.Figure:
    """Figure N5: reaction size of each news type, and its weight in the overnight return.

    Args:
        news_types: Output of run_news_types.

    Returns:
        The figure.
    """
    reactions = news_types["reactions"].xs("absolute", level="outcome")["coef (bp)"].unstack("half")
    premium = news_types["premium"].drop(index="No overnight 8-K", errors="ignore")
    order = news_types["profile"].index[::-1]
    reactions, premium = reactions.reindex(order), premium.reindex(order)
    y = range(len(order))

    fig, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(11, 0.45 * len(order) + 1.5))
    # Offsets of 0.2 and bar height 0.4 fit the night and day bars inside one row.
    left.barh([v + 0.2 for v in y], reactions["night"], height=0.4, color=NIGHT,
              label="Filed at night → overnight return")
    left.barh([v - 0.2 for v in y], reactions["day"], height=0.4, color=DAY,
              label="Filed in the day → intraday return")
    left.set(yticks=list(y), yticklabels=order, title="How big is the price move?",
             xlabel="Extra absolute return vs same-date stocks (bp)")
    left.legend(loc="best", fontsize=9)
    right.barh(list(y), premium["overnight ratio"], color=NIGHT)
    right.axvline(1, color=BUY_HOLD, ls="--", lw=1)
    right.set(title="Weight in the overnight return", xlabel="Share of overnight returns / share of stock-days")
    for ax in (left, right):
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig
