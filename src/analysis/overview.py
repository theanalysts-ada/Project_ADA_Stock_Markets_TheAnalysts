import pandas as pd


# Return units: x100 for %, x10000 for bp; rounding only controls displayed precision.
def tickers_per_year(prices: pd.DataFrame) -> pd.DataFrame:
    """Count the distinct tickers with at least one observation in each year.

    Args:
        prices: Table from load_prices, with ticker, date and asset_type.

    Returns:
        One row per year, columns stock and etf.
    """
    year = prices["date"].dt.year.rename("year")
    counts = prices.groupby([year, "asset_type"], observed=True)["ticker"].nunique().unstack(fill_value=0)
    return counts[["stock", "etf"]].rename_axis(columns=None)



def adjustment_example(prices: pd.DataFrame, ticker: str = "AAPL", date: str = "2020-02-07") -> pd.DataFrame:
    """Compare the raw and the adjusted overnight return of a ticker on one day (e.g. an ex-dividend date).

    Args:
        prices: Table from load_prices, with raw (open, close) and adjusted (open_adj, close_adj) prices.
        ticker: Ticker of the example.
        date: Day of the example.

    Returns:
        Rows raw and adjusted, with the previous close, the open and the overnight return (%).
    """
    rows = prices[prices["ticker"] == ticker].set_index("date").sort_index()
    i = rows.index.get_loc(pd.Timestamp(date))
    prev, day = rows.iloc[i - 1], rows.iloc[i]
    previous_close = [float(prev["close"]), float(prev["close_adj"])]
    open_ = [float(day["open"]), float(day["open_adj"])]
    overnight = [100 * (o / c - 1) for o, c in zip(open_, previous_close)]
    table = {"previous close": previous_close, "open": open_, "overnight return (%)": overnight}
    return pd.DataFrame(table, index=["raw", "adjusted"]).round(2)


def missing_values(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Count the missing values per column.

    Args:
        df: Any table.
        columns: Columns to inspect (default: all).

    Returns:
        One row per column, with the number and the share (%) of missing values.
    """
    missing = df[columns or df.columns].isna()
    return pd.DataFrame({"missing": missing.sum(), "share (%)": (100 * missing.mean()).round(2)})

RETURNS = {"r_night": "night", "r_day": "day"}
ASSETS = ["stock", "etf"]


def return_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Describe the distribution of overnight and intraday returns, for stocks and ETFs.

    Args:
        df: Table with asset_type, r_night and r_day.

    Returns:
        One row per (asset_type, return): number of observations, mean, median, standard deviation,
        1st and 99th percentiles (all in %), skewness and excess kurtosis.
    """
    stats = {}
    for asset in ASSETS:
        subset = df[df["asset_type"] == asset]
        for column, name in RETURNS.items():
            r = 100 * subset[column].dropna().astype("float64")
            stats[(asset, name)] = {
                "n": len(r), "mean (%)": r.mean(), "median (%)": r.median(), "std (%)": r.std(),
                "p1 (%)": r.quantile(0.01), "p99 (%)": r.quantile(0.99),
                "skewness": r.skew(), "excess kurtosis": r.kurt(),
            }
    table = pd.DataFrame.from_dict(stats, orient="index").rename_axis(["asset_type", "return"])
    return table.round(3)
