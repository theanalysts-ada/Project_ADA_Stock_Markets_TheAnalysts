"""Run Part IV for the notebook and website."""

import numpy as np
import pandas as pd

from src.analysis.macro import (
    expanded_macro_flags, expanded_macro_returns, macro_night_contribution, place_events, prefomc_drift,
)
from src.analysis.news import (
    TIMED_START_YEAR, assign_sessions, build_news_panel, corporate_event_books, corporate_gap_books,
    daily_mean, filing_session_distance, filing_time_profile, news_regression, session_gap_table, session_windows,
    timing_summary,
)
from src.analysis.news_types import run_news_types
from src.config import STUDY_START_YEAR
from src.data.edgar import EDGAR_DIR, load_filings, verify_identity
from src.data.macro import news_release_calendar
from src.data.quality import FILTERS, keep_mask

RETURNS = ["r_night", "r_night_price", "r_day"]
PANEL_COLUMNS = ["ticker", "date", *RETURNS]
NIGHT_VARIANTS = {"With dividends": "r_night", "Price only": "r_night_price"}
FIRST = f"{STUDY_START_YEAR}-01-01"
TIMED = f"{TIMED_START_YEAR}-01-01"


def news_inputs(end: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load verified issuers and include filings beyond the last price date.

    Args:
        end: Last price date of the study.

    Returns:
        The ticker-to-CIK table (verify_identity), the session table (session_windows)
        and the filings with their sessions (assign_sessions).
    """
    identity = verify_identity(
        pd.read_parquet(EDGAR_DIR / "mapping.parquet"), pd.read_parquet(EDGAR_DIR / "issuers.parquet"),
    )
    windows = session_windows(f"{STUDY_START_YEAR - 1}-12-01", str((end + pd.Timedelta(days=21)).date()))
    filings = load_filings()
    return identity, windows, assign_sessions(filings, windows)


def _quiet_only(books: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Keep the books that do not exclude macro releases.

    Args:
        books: Daily portfolios by name, from corporate_gap_books.

    Returns:
        The same portfolios without "Exclude macro" and "Exclude both".
    """
    return {name: book for name, book in books.items() if name not in {"Exclude macro", "Exclude both"}}


def _night_share(panel: pd.DataFrame, col: str) -> pd.Series:
    """Number and share of stock-days with an overnight 8-K, and their share of the summed returns of col.

    Only stock-days with a known filing time are used.

    Args:
        panel: Stock-day panel from build_news_panel.
        col: Overnight return column ("r_night" or "r_night_price").

    Returns:
        stock-days, share of stock-days (%) and share of summed overnight returns (%).
    """
    observed = panel.loc[panel["timed"] & ~panel["unknown"]]
    returns = observed[col].astype(float)
    filing = observed["news_night"]
    return pd.Series({
        "stock-days": int(filing.sum()),
        "share of stock-days (%)": 100 * filing.mean(),
        "share of summed overnight returns (%)": 100 * returns[filing].sum() / returns.sum(),
    })


def run_news_study(study: pd.DataFrame, prices: pd.DataFrame) -> dict:
    """Run Part IV: corporate 8-Ks, macro releases and the overnight - intraday gap.

    Use the shared study sample and the full price table for the filter checks.

    Args:
        study: Shared study sample with ticker, date, asset_type, r_night, r_night_price and r_day.
        prices: Full price table with the same columns, used for the quality-filter checks.

    Returns:
        Results by name: coverage, timing, timing_profile, period, gaps, categories, regressions,
        night_shares, news_types, date_only, selection, screens, macro_counts, macro_returns,
        macro_contribution, fomc_drift and spy_gaps (tables, except period and news_types).
    """
    end = study["date"].max()
    identity, windows, assigned = news_inputs(end)
    date_grid = windows.loc[windows["date"].between(FIRST, end), "date"]
    common_grid = date_grid[date_grid.ge(TIMED)]
    stocks = study.loc[study["asset_type"].eq("stock"), PANEL_COLUMNS]
    stocks = stocks[np.isfinite(stocks[RETURNS]).all(axis=1)]
    panel = build_news_panel(stocks, identity, assigned, windows)
    coverage = pd.DataFrame({
        "shared stocks": [stocks["ticker"].nunique(), len(stocks)],
        "covered stocks": [panel["ticker"].nunique(), len(panel)],
    }, index=["tickers", "stock-days"])
    coverage["coverage (%)"] = 100 * coverage["covered stocks"] / coverage["shared stocks"]
    timed = panel["timed"]
    ciks = panel.loc[timed, "cik"].unique()
    timed_filings = assigned[assigned["cik"].isin(ciks) & assigned["date"].between(TIMED, end)]
    timing = timing_summary(timed_filings)

    events = news_release_calendar(FIRST, str(end.date()))
    placed = place_events(events, windows)
    macro_flags = expanded_macro_flags(placed, windows)
    macro_dates = macro_flags.loc[macro_flags["macro"], "date"]
    result = {
        "coverage": coverage, "timing": timing, "timing_profile": filing_time_profile(timed_filings),
        "period": [TIMED, str(end.date())],
    }

    gaps, categories, regressions, night_shares = {}, {}, {}, {}
    for label, night_col in NIGHT_VARIANTS.items():
        gaps[label] = session_gap_table(
            corporate_gap_books(panel.loc[timed], macro_dates, night_col), common_grid,
        )
        books, contributions = corporate_event_books(panel, night_col)
        categories[label] = session_gap_table(books, common_grid).join(contributions)
        regressions[label] = news_regression(panel, night_col)
        night_shares[label] = _night_share(panel, night_col)
    for name, tables in {
        "gaps": gaps, "categories": categories, "regressions": regressions,
    }.items():
        result[name] = pd.concat(tables, names=["overnight return"])
    result["night_shares"] = pd.DataFrame(night_shares).T
    result["news_types"] = run_news_types(panel, assigned)

    # Ignore acceptance times for the date-only check.
    date_filings = assigned[["cik", "filing_date"]].drop_duplicates()
    positions = windows["date"].searchsorted(date_filings["filing_date"])
    exists = positions < len(windows)
    date_filings = date_filings.loc[exists].assign(i=positions[exists])
    panel["filing_distance"] = filing_session_distance(panel, date_filings)
    result["date_only"] = pd.concat({
        "1998–2020": session_gap_table(_quiet_only(corporate_gap_books(panel)), date_grid),
        "2003–2020": session_gap_table(_quiet_only(corporate_gap_books(panel.loc[timed])), common_grid),
    }, names=["filing-date period"])
    covered_tickers = panel["ticker"].unique()
    shared = daily_mean(stocks.loc[stocks["date"].ge(TIMED), ["date", "r_night", "r_day"]])
    result["selection"] = session_gap_table({
        "All covered": daily_mean(panel.loc[timed]), "All shared stocks": shared,
    }, common_grid)
    del stocks, panel

    # Keep the same issuers when changing the quality filter.
    sensitivity = {"liquidity": gaps["With dividends"].loc[["All covered", "Quiet ±1", "Quiet ±2", "Quiet ±5"]]}
    keys = prices["ticker"].isin(covered_tickers) & prices["asset_type"].eq("stock")
    for name in ("light", "stale"):
        keep = keys & keep_mask(prices, TIMED_START_YEAR, FILTERS[name])
        alternative = build_news_panel(prices.loc[keep, PANEL_COLUMNS], identity, assigned, windows)
        sensitivity[name] = session_gap_table(_quiet_only(corporate_gap_books(alternative)), common_grid)
        del alternative
    result["screens"] = pd.concat(sensitivity, names=["quality screen"])

    spy = study.loc[study["ticker"].eq("SPY"), ["date", *RETURNS]].sort_values("date")
    spy = spy[np.isfinite(spy[RETURNS]).all(axis=1)]
    spy_common = spy[spy["date"].ge(TIMED)]
    common_releases = placed[placed["date"].ge(TIMED)]
    result["macro_counts"] = pd.crosstab(common_releases["event"], common_releases["timing"])
    result["macro_returns"] = expanded_macro_returns(spy_common, macro_flags)
    result["macro_contribution"] = macro_night_contribution(spy_common, macro_flags)
    result["fomc_drift"] = prefomc_drift(spy, macro_flags)
    spy_gaps = {}
    for label, night_col in NIGHT_VARIANTS.items():
        all_dates = spy_common[["date", night_col, "r_day"]].rename(columns={night_col: "r_night"}).assign(n=1)
        spy_gaps[label] = session_gap_table({
            "All SPY": all_dates, "Exclude macro": all_dates[~all_dates["date"].isin(macro_dates)],
        }, common_grid, baseline="All SPY").rename(columns={"stock-days": "observations"})
    result["spy_gaps"] = pd.concat(spy_gaps, names=["overnight return"])
    return result
