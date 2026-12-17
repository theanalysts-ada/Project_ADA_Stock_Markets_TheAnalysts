import numpy as np
import pandas as pd

from src.analysis.news import corporate_news_flags
from src.analysis.news_study import news_inputs
from src.config import STUDY_START_YEAR
from src.data.sample import in_study_sample
from src.features.volume import abnormal_volume

# Return units: x100 for %, x10000 for bp; rounding only controls displayed precision.

# Rows left out of the event studies: outside the main sample, or an open equal to a close (stale price)
DROP_FLAGS = ["out_of_sample", "open_equals_prev_close", "open_equals_close"]


def crowd_panel(prices: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Prices ready for the event studies of Part V.

    The rows outside the main sample are flagged, not removed, so "day +1" stays the next session.

    Args:
        prices: Flagged prices (add_returns, add_price_night, add_dollar_volume, flag_suspicious).
        meta: Metadata from load_metadata.

    Returns:
        prices with out_of_sample, the spikes (3 times the usual volume), market-adjusted returns and 8-K flags.
    """
    prices["out_of_sample"] = ~in_study_sample(prices, meta)
    return add_news_flags(market_adjust(abnormal_volume(prices, threshold=3)))


def market_adjust(df: pd.DataFrame, market: str = "SPY") -> pd.DataFrame:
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


def add_news_flags(df: pd.DataFrame) -> pd.DataFrame:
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


def clustered_ci95(values: pd.Series, dates: pd.Series) -> float:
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
def event_study(df: pd.DataFrame, window: int = 5, start_year: int = STUDY_START_YEAR,
                drop_flags: list[str] | None = None, event_col: str = "spike", night_col: str = "r_night",
                day_col: str = "r_day") -> pd.DataFrame:
    """Average night and day returns in the days around each event.

    Args:
        df: Prices with ticker, date, the return columns, event_col and the flag columns.
        window: Number of days to look at before and after each event.
        start_year: Data before this year is ignored.
        drop_flags: List of flag columns; returns on flagged rows are ignored.
        event_col: Column that is True on event days (e.g. spike, spike_quiet).
        night_col: Night return used (e.g. r_night_mkt for market-adjusted returns).
        day_col: Day return used (e.g. r_day_mkt for market-adjusted returns).

    Returns:
        A table with, for each day and each return type: mean, median, 95% CI clustered by date
        (ci95) and the number of events.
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
                "n": len(values),
            })
    return pd.DataFrame(results)


def hangover_table(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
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


def crowd_studies(prices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The event studies of Part V: all spikes, market-adjusted, with or without an 8-K, without
    dividends, and spikes of 2 or 5 times the usual volume.

    Args:
        prices: Output of crowd_panel.

    Returns:
        Dictionary {name: output of event_study}.
    """
    studies = {
        "all spikes": event_study(prices, drop_flags=DROP_FLAGS),
        "market-adjusted": event_study(prices, drop_flags=DROP_FLAGS, night_col="r_night_mkt", day_col="r_day_mkt"),
        "with an 8-K": event_study(prices, drop_flags=DROP_FLAGS, event_col="spike_news"),
        "quiet (no 8-K)": event_study(prices, drop_flags=DROP_FLAGS, event_col="spike_quiet"),
        "without dividends": event_study(prices, drop_flags=DROP_FLAGS, night_col="r_night_price"),
    }
    for t in [2, 5]:
        studies[f"threshold {t}"] = event_study(abnormal_volume(prices, threshold=t), drop_flags=DROP_FLAGS)
    return studies
