import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.news import corporate_news_flags
from src.analysis.news_study import news_inputs
from src.config import STUDY_START_YEAR

# Return units: x100 for %, x10000 for bp; rounding only controls displayed precision.


def market_adjust(df, market="SPY"):
    """Add market-adjusted returns: the return of each stock minus the return of the market on the same date.

    Spikes cluster on days when the whole market moves, so the raw returns around a spike mix
    the stock's own move with the market's. We use SPY as the market, as in Part II.

    Args:
        df: Prices with ticker, date, r_night and r_day.
        market: Ticker used as the market.

    Returns:
        df with two new columns: r_night_mkt and r_day_mkt.
    """
    spy = df[df["ticker"] == market].set_index("date")
    df["r_night_mkt"] = df["r_night"] - df["date"].map(spy["r_night"])
    df["r_day_mkt"] = df["r_day"] - df["date"].map(spy["r_day"])
    return df


def add_news_flags(df):
    """Split the attention spikes into spikes with an 8-K and quiet spikes, with the 8-K data of Part IV.

    Only the stocks verified in Part IV have 8-K data; their other spikes are in neither group.

    Args:
        df: Prices with ticker, date and spike (output of abnormal_volume).

    Returns:
        df with two new columns:
        spike_news (an 8-K was filed in the session of the spike) and
        spike_quiet (no 8-K within two sessions of the spike, the quiet window of Part IV).
    """
    # 8-K filings of Part IV, placed in their trading session
    identity, windows, assigned = news_inputs(df["date"].max())

    # Only the spike days need a flag
    spikes = df.loc[df["spike"], ["ticker", "date"]].copy()
    spikes["ticker"] = spikes["ticker"].astype(str)
    flags = corporate_news_flags(spikes, identity, assigned, windows)
    flags.index = spikes.index  # the merge keeps the order of the spikes

    df["spike_news"] = False
    df["spike_quiet"] = False
    # Missing flag = stock not covered by the 8-K data: it goes in neither group
    df.loc[spikes.index, "spike_news"] = flags["observed_filing"].fillna(False).to_numpy(dtype=bool)
    df.loc[spikes.index, "spike_quiet"] = flags["quiet_2"].fillna(False).to_numpy(dtype=bool)
    return df


def clustered_ci95(values, dates):
    """Half-width of the 95% confidence interval of a mean, clustered by date.

    Spikes of the same date are not independent (a market-wide day moves all of them together),
    so we add up the deviations of each date before squaring them:
        se = sqrt(sum over dates of (sum of the deviations of that date)^2) / n

    Args:
        values: One value per event.
        dates: Date of each event, aligned with values.

    Returns:
        1.96 * se, with the usual small-sample factor G / (G - 1), G = number of dates.
    """
    deviations = values - values.mean()
    by_date = deviations.groupby(dates.to_numpy()).sum()
    n_dates = len(by_date)
    if n_dates < 2:
        return np.nan
    se = np.sqrt((by_date ** 2).sum()) / len(values)
    se = se * np.sqrt(n_dates / (n_dates - 1))
    return 1.96 * se


# Five sessions on either side show roughly one trading week before and after a spike.
def event_study(df, window=5, start_year=STUDY_START_YEAR, drop_flags=None, event_col="spike",
                night_col="r_night", day_col="r_day"):
    """Average night and day returns in the days around each event.

    Args:
        df: Prices with ticker, date, the return columns, event_col and the flag columns.
        window: Number of days to look at before and after each event.
        start_year: Data before this year is ignored.
        drop_flags: List of flag columns; returns on flagged rows are ignored.
        event_col: Column that is True on event days (e.g. spike, spike_quiet).
        night_col, day_col: Returns used (e.g. r_night_mkt and r_day_mkt for market-adjusted returns).

    Returns:
        A table with, for each day and each return type: mean, median, 95% CI clustered by date
        (ci95), the usual 95% CI that treats events as independent (ci95_iid) and the number of events.
    """
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    # Rows we don't trust: before start_year, or with a quality flag
    bad = df["date"].dt.year < start_year
    if drop_flags is not None:
        for flag in drop_flags:
            bad = bad | df[flag]

    # Erase their returns but keep the rows, so that "day +1" is still the next trading day
    returns = df[[night_col, day_col]].astype(float)
    returns.loc[bad] = np.nan

    # The events are the event days we trust
    is_event = df[event_col] & (bad == False)
    event_dates = df.loc[is_event, "date"]

    results = []
    for k in range(-window, window + 1):
        # Return k days after each row (k days before if k < 0), within the same ticker
        shifted = returns.groupby(df["ticker"], observed=True).shift(-k)[is_event]
        for col, name in [(night_col, "r_night"), (day_col, "r_day")]:
            values = shifted[col].dropna()
            results.append({
                "day": k,
                "return": name,
                "mean": values.mean(),
                "median": values.median(),
                "ci95": clustered_ci95(values, event_dates[values.index]),
                # 1.96 is the standard-normal cutoff for an approximate two-sided 95% interval.
                "ci95_iid": 1.96 * values.std() / np.sqrt(len(values)),
                "n": len(values),
            })
    return pd.DataFrame(results)


def hangover_table(results):
    """Key numbers of several event studies: day +1 compared with the days before the spike.

    Args:
        results: Dictionary {name: output of event_study}.

    Returns:
        One row per study, in %: the usual level (mean of days -5 to -2) and day +1, for the
        night and the day, with the clustered 95% CI of day +1 and the number of events.
    """
    rows = {}
    for name, res in results.items():
        row = {}
        for ret, label in [("r_night", "night"), ("r_day", "day")]:
            part = res[res["return"] == ret].set_index("day")
            before = part.loc[-5:-2, "mean"].mean()
            row[f"{label} before"] = 100 * before
            row[f"{label} +1"] = 100 * part.loc[1, "mean"]
            row[f"{label} +1 CI ±"] = 100 * part.loc[1, "ci95"]
            row[f"{label} +1 excess"] = 100 * (part.loc[1, "mean"] - before)
        row["events"] = int(res.loc[(res["day"] == 1) & (res["return"] == "r_night"), "n"].iloc[0])
        rows[name] = row
    return pd.DataFrame.from_dict(rows, orient="index").round(3)


def plot_event_study(res, stat="mean", title=None):
    """Plot the night and day returns around spikes.

    Args:
        res: Output of event_study.
        stat: "mean" (with 95% confidence intervals clustered by date) or "median".
        title: Plot title.

    Returns:
        The figure.
    """
    night = res[res["return"] == "r_night"]
    day = res[res["return"] == "r_day"]

    fig, ax = plt.subplots(figsize=(8, 4))
    if stat == "mean":
        ax.errorbar(night["day"], night["mean"] * 100, yerr=night["ci95"] * 100, marker="o", capsize=3, label="Night")
        ax.errorbar(day["day"], day["mean"] * 100, yerr=day["ci95"] * 100, marker="o", capsize=3, label="Day")
    else:
        ax.plot(night["day"], night["median"] * 100, marker="o", label="Night")
        ax.plot(day["day"], day["median"] * 100, marker="o", label="Day")

    ax.axhline(0, color="grey")
    ax.axvline(0, color="grey", linestyle="--")
    ax.set_xlabel("Days relative to the volume spike")
    ax.set_ylabel(stat + " return (%)")
    ax.set_title(title)
    ax.legend()
    return fig
