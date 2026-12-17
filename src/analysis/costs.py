import numpy as np
import pandas as pd

from src.analysis.witness import PERIODS, TOP_LARGE, picks

# Constant of the Corwin-Schultz formula
K = 3 - 2 * np.sqrt(2)


def corwin_schultz(df: pd.DataFrame) -> pd.DataFrame:
    """Daily bid-ask spread estimated from the high and low prices of two consecutive days.

    Corwin, S. A. and Schultz, P. (2012), A simple way to estimate bid-ask spreads from daily
    high and low prices, Journal of Finance. The high of a day is often a buy (at the ask) and the
    low a sell (at the bid), so the high-low range mixes the spread and the price moves. Over two
    days the price moves grow but the spread stays the same, which separates the two.

    Args:
        df: Prices with ticker, date, high_adj, low_adj and close_adj.

    Returns:
        df sorted by ticker and date, with a column cs_spread: the spread estimated from the day
        and the day before, as a fraction of the price (0.01 = 1 %). Negative estimates are kept: they average out.
    """
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    by_ticker = df.groupby("ticker", observed=True)
    high = df["high_adj"].astype(float)
    low = df["low_adj"].astype(float)
    prev_high = by_ticker["high_adj"].shift(1).astype(float)
    prev_low = by_ticker["low_adj"].shift(1).astype(float)
    prev_close = by_ticker["close_adj"].shift(1).astype(float)

    # Overnight jump (as in the paper): if the day opens above the previous close, move today's high and
    # low down by the gap; if it opens below, move them up. Otherwise the jump would look like a spread.
    gap_up = (low - prev_close).clip(lower=0)
    gap_down = (prev_close - high).clip(lower=0)
    high = high - gap_up + gap_down
    low = low - gap_up + gap_down

    # beta: the range of each day, taken separately
    beta = np.log(high / low) ** 2 + np.log(prev_high / prev_low) ** 2
    # gamma: the range of the two days taken as one long day
    two_day_high = np.maximum(high, prev_high)
    two_day_low = np.minimum(low, prev_low)
    gamma = np.log(two_day_high / two_day_low) ** 2

    # alpha separates the spread from the price moves, then the spread follows from alpha
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / K - np.sqrt(gamma / K)
    spread = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))

    # Keep the negative estimates: they are noise, and they cancel out in the monthly mean
    df["cs_spread"] = spread
    return df


def add_spread(df: pd.DataFrame, window: int = 21) -> pd.DataFrame:
    """Cost of a round trip for each stock and day: the mean of the daily estimates of the last `window` days.

    One daily estimate is very noisy, so we average about a month of them. The mean uses only the day
    and the days before it, so it is known at the close, when the investor decides. A negative mean is set to 0.

    Args:
        df: Prices with ticker, date, high_adj, low_adj and close_adj.
        window: Number of days in the mean.

    Returns:
        df with cs_spread (daily estimate) and spread (the mean, used as the cost of a round trip).
    """
    df = corwin_schultz(df)
    df["spread"] = df.groupby("ticker", observed=True)["cs_spread"].transform(
        lambda s: s.rolling(window, min_periods=10).mean()
    ).clip(lower=0)
    return df


def stock_spreads(prices: pd.DataFrame, start: str = "2002-10-01") -> pd.DataFrame:
    """Spread of every stock and day, from a few months before the first decision night of Part VII.

    The 21-session mean needs the months before 2003, so the window starts in October 2002.

    Args:
        prices: Flagged prices with asset_type and the adjusted high, low and close.
        start: First date used.

    Returns:
        Output of add_spread for the stocks.
    """
    stocks = prices.loc[prices["asset_type"].eq("stock") & prices["date"].ge(start),
                        ["ticker", "date", "high_adj", "low_adj", "close_adj"]]
    return add_spread(stocks)


def with_spread(panel: pd.DataFrame, scores: np.ndarray, spreads: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Stock-nights of each strategy with the spread known at the close of the decision day.

    Args:
        panel: Output of decision_panel.
        scores: Output of boosted_witness.
        spreads: Output of add_spread (ticker, date, spread).

    Returns:
        Dictionary {strategy: stock-nights it holds, with a spread column}, as picks.
    """
    cost = spreads[["ticker", "date", "spread"]].assign(ticker=lambda d: d["ticker"].astype(str))
    return {name: d.merge(cost, on=["ticker", "date"], how="left") for name, d in picks(panel, scores).items()}


def net_books(panel: pd.DataFrame, scores: np.ndarray, spreads: pd.DataFrame) -> dict[str, pd.Series]:
    """Night return of each strategy after paying the estimated spread of every stock it holds.

    Buying at the close and selling at the open is one round trip: the investor pays the spread once.

    Args:
        panel: Output of decision_panel (Part VII).
        scores: Output of boosted_witness.
        spreads: Output of add_spread (ticker, date, spread).

    Returns:
        Dictionary {strategy: net night return of each night, equal-weighted}, as strategy_books.
    """
    chosen = with_spread(panel, scores, spreads)
    nights = chosen["All stocks"]["next_date"].drop_duplicates().sort_values()
    net = {name: d.assign(net=(1 + d["target"]) * (1 - d["spread"]) - 1) for name, d in chosen.items()}
    return {name: d.groupby("next_date")["net"].mean().reindex(nights) for name, d in net.items()}


def picked_spreads(panel: pd.DataFrame, scores: np.ndarray, spreads: pd.DataFrame) -> pd.DataFrame:
    """Estimated spread of the stocks held by each strategy, in basis points (1 bp = 0.01 %).

    The median is the spread of a typical stock-night. The mean is what the strategy pays on average:
    a few wide spreads raise it well above the median.

    Args:
        panel: Output of decision_panel.
        scores: Output of boosted_witness.
        spreads: Output of add_spread.

    Returns:
        One row per strategy: median and mean spread (bp), share of the cost paid on the 10 % widest
        spreads (%) and share of stock-nights without an estimate (%).
    """
    rows = {}
    for name, d in with_spread(panel, scores, spreads).items():
        s = d["spread"]
        rows[name] = {"median spread (bp)": 1e4 * s.median(), "mean spread (bp)": 1e4 * s.mean(),
                      "cost from widest 10 % (%)": 100 * s[s >= s.quantile(0.9)].sum() / s.sum(),
                      "no estimate (%)": 100 * s.isna().mean()}
    return pd.DataFrame(rows).T.round(1)


def spread_by_period(panel: pd.DataFrame, scores: np.ndarray, spreads: pd.DataFrame, strategy: str = TOP_LARGE,
                     periods: list[tuple[int, int]] = PERIODS) -> pd.Series:
    """Mean estimated spread paid by one strategy in each period, in basis points.

    Spreads fell over time, so each period's break-even cost is compared with the spread of the same period.

    Args:
        panel: Output of decision_panel.
        scores: Output of boosted_witness.
        spreads: Output of add_spread.
        strategy: Name of the strategy in picks.
        periods: (first year, last year) of each period, by year of the night.

    Returns:
        Mean spread (bp) of each period, indexed by "first–last".
    """
    d = with_spread(panel, scores, spreads)[strategy]
    year = d["next_date"].dt.year
    return pd.Series({f"{a}–{b}": 1e4 * d.loc[year.between(a, b), "spread"].mean() for a, b in periods},
                     name="mean spread (bp)").round(1)
