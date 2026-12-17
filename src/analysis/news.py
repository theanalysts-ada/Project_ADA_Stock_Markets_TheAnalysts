import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.analysis.crime import block_indices
from src.config import STUDY_START_YEAR
from src.features.calendar import build_night_calendar
from src.features.returns import TRADING_DAYS_PER_YEAR

# Return units: x100 for %, x10000 for bp; rounding only controls displayed precision.

# Filing times exist from 2003.
TIMED_START_YEAR = 2003
# Exclude filings within two sessions on either side: allow for delayed 8-K reporting.
QUIET_WINDOW = 2


def session_windows(start_date: str, end_date: str) -> pd.DataFrame:
    """NYSE sessions with previous_close, market_open, market_close (UTC) and i (session number).

    Args:
        start_date: First calendar date, "YYYY-MM-DD".
        end_date: Last calendar date, "YYYY-MM-DD".

    Returns:
        One row per session: date, previous_close, market_open, market_close and i.
    """
    # 15 extra calendar days supply a following session to recover the last close.
    end = pd.Timestamp(end_date) + pd.Timedelta(days=15)
    cal = build_night_calendar(start_date, end.strftime("%Y-%m-%d"))
    cal = cal[["date", "previous_close", "market_open"]].copy()
    cal["market_close"] = cal["previous_close"].shift(-1)
    cal = cal[cal["date"] <= pd.Timestamp(end_date)].reset_index(drop=True)
    cal["i"] = np.arange(len(cal))
    return cal


def assign_sessions(filings: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Put each filing in the night (previous close -> open) or the day (open -> close) of a session.

    Filings without a time go to the first session on or after their date, with timing "unknown".

    Args:
        filings: Filings with accepted (UTC), filing_date and time_known, e.g. from load_filings.
        windows: Session table from session_windows.

    Returns:
        The filings that fall inside the session grid, with i, date and timing ("night", "day" or "unknown").
    """
    filings = filings.copy()
    known = filings["time_known"].to_numpy()

    accepted = filings["accepted"].dt.as_unit("ns").astype("int64").to_numpy()
    closes = windows["market_close"].dt.as_unit("ns").astype("int64").to_numpy()
    by_time = np.searchsorted(closes, accepted, side="right")
    by_date = windows["date"].searchsorted(filings["filing_date"], side="left")
    i = np.where(known, by_time, by_date)

    first_close = windows["previous_close"].iloc[0]
    first_date = first_close.tz_convert("America/New_York").tz_localize(None).normalize()
    after_start = np.where(known, filings["accepted"] >= first_close, filings["filing_date"] > first_date)
    inside = (i < len(windows)) & after_start
    filings, i, known = filings[inside].copy(), i[inside], known[inside]

    filings["i"] = i
    filings["date"] = windows["date"].to_numpy()[i]
    opens = windows["market_open"].dt.as_unit("ns").astype("int64").to_numpy()
    during_session = accepted[inside] >= opens[i]
    filings["timing"] = "night"
    filings.loc[during_session, "timing"] = "day"
    filings.loc[~known, "timing"] = "unknown"
    return filings.reset_index(drop=True)


def filing_time_profile(assigned: pd.DataFrame) -> pd.DataFrame:
    """Share of 8-Ks accepted in each 30-minute slot of the New York clock.

    Only 8-Ks with a known time, from 2003, are used.

    Args:
        assigned: Filings with sessions, from assign_sessions.

    Returns:
        One row per half-hour slot (index hour, 0 to 23.5), columns earnings and other 8-K,
        in % of the filings of each column.
    """
    keep = (assigned["form"] == "8-K") & assigned["time_known"] & (assigned["date"].dt.year >= TIMED_START_YEAR)
    eight_k = assigned[keep]
    time = eight_k["accepted_ny"]
    # 30-minute bins: two slots per hour over the 24-hour clock.
    slot = time.dt.hour + (time.dt.minute // 30) / 2
    kind = eight_k["earnings"].map({True: "earnings", False: "other 8-K"})
    counts = pd.crosstab(slot, kind)
    shares = 100 * counts / counts.sum()
    return shares.reindex(np.arange(0, 24, 0.5), fill_value=0).rename_axis("hour")


def timing_summary(assigned: pd.DataFrame) -> pd.DataFrame:
    """Share of 8-Ks filed in the night, in the trading day, or at an unknown time.

    Only 8-Ks from 2003 are used.

    Args:
        assigned: Filings with sessions, from assign_sessions.

    Returns:
        One row per group (all 8-Ks, earnings, other 8-Ks): night, day and unknown shares (%)
        and the number n of filings, rounded to 1 decimal.
    """
    eight_k = assigned[(assigned["form"] == "8-K") & (assigned["date"].dt.year >= TIMED_START_YEAR)]
    groups = {
        "all 8-Ks": eight_k,
        "earnings (item 2.02)": eight_k[eight_k["earnings"]],
        "other 8-Ks": eight_k[~eight_k["earnings"]],
    }
    rows = {}
    for name, group in groups.items():
        share = group["timing"].value_counts(normalize=True)
        rows[name] = {
            "night": 100 * share.get("night", 0),
            "day": 100 * share.get("day", 0),
            "unknown": 100 * share.get("unknown", 0),
            "n": len(group),
        }
    return pd.DataFrame.from_dict(rows, orient="index").round(1)


def build_news_panel(
    stocks: pd.DataFrame, identity: pd.DataFrame, assigned: pd.DataFrame, windows: pd.DataFrame,
    start_year: int = STUDY_START_YEAR, quiet_window: int = QUIET_WINDOW,
) -> pd.DataFrame:
    """Stock-days of verified companies, after their first EDGAR filing, with 8-K flags.

    A stock-day is quiet when the company filed nothing within quiet_window sessions.
    Night / day flags need the filing time, so they are reliable only when timed is True.

    Args:
        stocks: Stock-days with ticker, date and returns.
        identity: Ticker-to-CIK table from verify_identity.
        assigned: Filings with sessions, from assign_sessions.
        windows: Session table from session_windows.
        start_year: First year kept.
        quiet_window: Number of sessions on each side without any filing for a quiet stock-day.

    Returns:
        The stock-days with cik, i, the 8-K flags (news_night, news_day, earnings_night, earnings_day,
        unknown), filing_distance, quiet and timed.
    """
    verified = identity.loc[identity["status"] == "verified", ["ticker", "cik", "first_filing"]]
    panel = stocks.merge(verified, on="ticker")
    after_first_filing = panel["date"] >= pd.to_datetime(panel["first_filing"])
    panel = panel[(panel["date"].dt.year >= start_year) & after_first_filing]
    panel = panel.merge(windows[["date", "i"]], on="date", how="inner", validate="many_to_one")

    eight_k = assigned[assigned["form"] == "8-K"]
    is_night = eight_k["timing"] == "night"
    is_day = eight_k["timing"] == "day"
    flags = pd.DataFrame({
        "cik": eight_k["cik"],
        "i": eight_k["i"],
        "news_night": is_night,
        "news_day": is_day,
        "earnings_night": is_night & eight_k["earnings"],
        "earnings_day": is_day & eight_k["earnings"],
        "unknown": eight_k["timing"] == "unknown",
    })
    flags = flags.groupby(["cik", "i"]).any().reset_index()
    panel = panel.merge(flags, on=["cik", "i"], how="left")
    flag_cols = ["news_night", "news_day", "earnings_night", "earnings_day", "unknown"]
    panel[flag_cols] = panel[flag_cols].eq(True)
    panel["filing_distance"] = filing_session_distance(panel, assigned)
    panel["quiet"] = panel["filing_distance"].gt(quiet_window)
    panel["timed"] = panel["date"].dt.year >= TIMED_START_YEAR
    return panel.drop(columns="first_filing")


def daily_mean(df: pd.DataFrame) -> pd.DataFrame:
    """Equal-weighted overnight and intraday returns per date, with the number of stocks n.

    Args:
        df: Stock-days with date, r_night and r_day.

    Returns:
        One row per date: r_night and r_day (mean over stocks) and n.
    """
    by_date = df.groupby("date")
    daily = pd.DataFrame({"r_night": by_date["r_night"].mean(), "r_day": by_date["r_day"].mean(), "n": by_date.size()})
    return daily.reset_index()


def news_regression(panel: pd.DataFrame, night_col: str = "r_night") -> pd.DataFrame:
    """Overnight 8-K associations with signed and absolute returns, in bp, from 2003.

    The fixed effects are removed by subtracting the mean of each date; errors are clustered by date and stock.

    Args:
        panel: Stock-day panel from build_news_panel.
        night_col: Overnight return column ("r_night" or "r_night_price").

    Returns:
        One row per outcome (r_night, |r_night|) and regressor (earnings 8-K, other 8-K): coef (bp),
        95% CI, p-value and number of observations, rounded to 3 decimals.
    """
    days = panel[panel["timed"] & ~panel["unknown"]].dropna(subset=[night_col])
    r = 10000 * days[night_col].astype(float)
    earnings = days["earnings_night"]
    other = days["news_night"] & ~earnings
    clusters = np.column_stack([pd.factorize(days["date"])[0], pd.factorize(days["ticker"])[0]])

    X = pd.DataFrame({"earnings 8-K": earnings.astype(float), "other 8-K": other.astype(float)})
    X = X - X.groupby(days["date"]).transform("mean")
    rows = []
    for outcome, y in {"r_night": r, "|r_night|": r.abs()}.items():
        y = y - y.groupby(days["date"]).transform("mean")
        fit = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": clusters})
        ci = fit.conf_int()
        for name in ["earnings 8-K", "other 8-K"]:
            rows.append({
                "outcome": outcome,
                "regressor": name,
                "coef (bp)": fit.params[name],
                "CI low": ci.loc[name, 0],
                "CI high": ci.loc[name, 1],
                "p-value": fit.pvalues[name],
                "observations": int(fit.nobs),
            })
    return pd.DataFrame(rows).set_index(["outcome", "regressor"]).round(3)


def filing_session_distance(panel: pd.DataFrame, assigned: pd.DataFrame) -> np.ndarray:
    """Distance to the nearest observed filing, including amendments and untimed filings.

    Args:
        panel: Stock-days with cik and i (session number).
        assigned: Filings with cik and i, e.g. from assign_sessions.

    Returns:
        For each panel row, the number of sessions to the nearest filing of the same company
        (inf when the company has no filing).
    """
    distances = np.full(len(panel), np.inf, dtype="float32")
    sessions = {
        cik: np.unique(group["i"]) for cik, group in assigned.groupby("cik", sort=False)
    }
    offsets = panel["i"].to_numpy()
    for cik, rows in panel.groupby("cik", sort=False).indices.items():
        events = sessions.get(cik)
        if events is None:
            continue
        dates = offsets[rows]
        right = np.searchsorted(events, dates)
        before = events[np.maximum(right - 1, 0)]
        after = events[np.minimum(right, len(events) - 1)]
        distances[rows] = np.minimum(abs(dates - before), abs(dates - after))
    return distances


def corporate_news_flags(
    keys: pd.DataFrame, identity: pd.DataFrame, assigned: pd.DataFrame, windows: pd.DataFrame,
) -> pd.DataFrame:
    """Retrospective ticker-session flags, preserving all keys and missing coverage.

    The acceptance-time flags apply from 2003 when the issuer-session has no
    untimed original filing. Before then, use observed_filing or quiet_2.

    Args:
        keys: Table with ticker and date.
        identity: Ticker-to-CIK table from verify_identity.
        assigned: Filings with sessions, from assign_sessions.
        windows: Session table from session_windows.

    Returns:
        One row per (ticker, date) of keys: observed_filing, quiet_2, news_night, news_day and earnings
        (nullable booleans, missing when the stock-day is not covered or the time is not known).
    """
    keys = keys[["ticker", "date"]].drop_duplicates()
    marked = build_news_panel(keys, identity, assigned, windows)
    timed = marked["timed"] & ~marked["unknown"]
    flags = marked[["ticker", "date"]].assign(
        observed_filing=marked["filing_distance"].eq(0).astype("boolean"),
        quiet_2=marked["quiet"].astype("boolean"),
        news_night=marked["news_night"].astype("boolean").where(timed),
        news_day=marked["news_day"].astype("boolean").where(timed),
        earnings=(marked["earnings_night"] | marked["earnings_day"]).astype("boolean").where(timed),
    )
    return keys.merge(flags, on=["ticker", "date"], how="left", validate="one_to_one")


def session_gap_table(
    daily: dict[str, pd.DataFrame], sessions: pd.Series, baseline: str = "All covered",
    block: int = 21, n: int = 1000, seed: int = 0,
) -> pd.DataFrame:
    """Paired moving-block inference on consecutive NYSE sessions.

    Dates excluded by a filter stay on the sampling grid and contribute no
    observation to that portfolio's conditional mean. Both portfolios use the
    same block draws for differences. Columns prefixed abs are optional.

    Args:
        daily: Daily portfolios by name, each with date, r_night, r_day and n (e.g. from daily_mean);
            abs_night and abs_day are optional.
        sessions: Dates of the NYSE sessions used as the sampling grid (at least one block).
        baseline: Name of the reference portfolio in daily.
        block: Number of consecutive sessions in each bootstrap block.
        n: Number of bootstrap draws.
        seed: Random seed.

    Returns:
        One row per portfolio: stock-days, dates, coverage (%), night and day means (bp), annualised gap (%),
        change against the baseline (pp) and 95% bootstrap intervals (low / high columns).
    """
    days = pd.DatetimeIndex(sessions).sort_values().unique()
    if len(days) < block:
        raise ValueError("At least one block of calendar sessions is required")
    values = []
    rows = []
    annualise = 100 * TRADING_DAYS_PER_YEAR
    baseline_book = daily[baseline]
    base_n = baseline_book.loc[baseline_book["date"].isin(days), "n"].sum()
    for name, book in daily.items():
        aligned = book.set_index("date").reindex(days)
        gap = (aligned["r_night"] - aligned["r_day"]).to_numpy()
        metrics = ["r_night", "r_day", "abs_night", "abs_day"]
        estimates = aligned.reindex(columns=metrics).to_numpy(dtype=float).T
        values.append(np.vstack([annualise * gap, 1e4 * estimates]))
        row = {
            "sample": name, "stock-days": int(aligned["n"].sum()),
            "dates": int(np.isfinite(gap).sum()),
            "coverage (%)": 100 * aligned["n"].sum() / base_n,
            "night (bp)": 1e4 * aligned["r_night"].mean(),
            "day (bp)": 1e4 * aligned["r_day"].mean(),
            "gap (%)": annualise * np.nanmean(gap) if np.isfinite(gap).any() else np.nan,
        }
        for col in ("abs_night", "abs_day"):
            if col in aligned:
                row[f"{col} (bp)"] = 1e4 * aligned[col].mean()
        rows.append(row)
    values = np.array(values)
    boot = np.empty((n, len(rows), values.shape[1]))
    for draw, sampled_days in enumerate(block_indices(len(days), block, n, seed)):
        sample = values[:, :, sampled_days]
        counts = np.isfinite(sample).sum(axis=2)
        boot[draw] = np.divide(
            np.nansum(sample, axis=2), counts,
            out=np.full(counts.shape, np.nan), where=counts > 0,
        )
    base = list(daily).index(baseline)
    for i, row in enumerate(rows):
        row["change (pp)"] = row["gap (%)"] - rows[base]["gap (%)"]
        intervals = {"CI": boot[:, i, 0], "change CI": boot[:, i, 0] - boot[:, base, 0]}
        if "abs_night (bp)" in row:
            for j, label in enumerate(("night", "day", "abs_night", "abs_day"), 1):
                intervals[f"{label} CI"] = boot[:, i, j]
        for label, draws in intervals.items():
            known = draws[np.isfinite(draws)]
            lo, hi = np.percentile(known, [2.5, 97.5]) if len(known) else (np.nan, np.nan)
            row[f"{label} low"], row[f"{label} high"] = lo, hi
    return pd.DataFrame(rows).set_index("sample")


def corporate_gap_books(
    panel: pd.DataFrame, macro_dates: pd.Series | tuple = (), night_col: str = "r_night",
) -> dict[str, pd.DataFrame]:
    """Use the same stock-days for total returns and price-only returns.

    Args:
        panel: Stock-day panel from build_news_panel.
        macro_dates: Dates with a macro release, removed in "Exclude macro" and "Exclude both".
        night_col: Overnight return column ("r_night" or "r_night_price").

    Returns:
        Daily portfolios (from daily_mean) by sample: All covered, Quiet ±1, Quiet ±2, Quiet ±5,
        Exclude macro and Exclude both.
    """
    cols = ["date", "r_night", "r_night_price", "r_day"]
    valid = np.isfinite(panel[cols[1:]]).all(axis=1)
    distance = panel["filing_distance"]
    no_macro = ~panel["date"].isin(macro_dates)
    masks = {
        "All covered": valid,
        **{f"Quiet ±{k}": valid & distance.gt(k) for k in (1, 2, 5)},
        "Exclude macro": valid & no_macro,
        "Exclude both": valid & no_macro & distance.gt(2),
    }
    return {
        name: daily_mean(panel.loc[mask, ["date", night_col, "r_day"]].rename(columns={night_col: "r_night"}))
        for name, mask in masks.items()
    }


def corporate_event_books(panel: pd.DataFrame, night_col: str = "r_night") -> tuple[dict[str, pd.DataFrame], pd.Series]:
    """Exhaustive filing categories where timing is known, with earnings taking precedence.

    A same-session amendment alone is in residual. Quiet uses the primary ±2
    session window. Contributions use stock-day sums, gaps use daily portfolios.

    Args:
        panel: Stock-day panel from build_news_panel.
        night_col: Overnight return column ("r_night" or "r_night_price").

    Returns:
        Daily portfolios by category (from daily_mean, with abs_night and abs_day), and the share (%)
        of each category in the summed night returns.
    """
    eligible = panel["timed"] & ~panel["unknown"]
    eligible &= np.isfinite(panel[["r_night", "r_night_price", "r_day"]]).all(axis=1)
    earnings = panel["earnings_night"] | panel["earnings_day"]
    other = (panel["news_night"] | panel["news_day"]) & ~earnings
    quiet = panel["filing_distance"].gt(QUIET_WINDOW)
    masks = {
        "All covered": eligible, "Earnings 8-K": eligible & earnings,
        "Other 8-K": eligible & other, "Quiet ±2": eligible & quiet,
        "Nearby or amendment": eligible & ~(earnings | other | quiet),
    }
    books, contributions = {}, {}
    total = panel.loc[eligible, night_col].astype(float).sum()
    for name, mask in masks.items():
        sub = panel.loc[mask, ["date", night_col, "r_day"]].rename(columns={night_col: "r_night"})
        book = daily_mean(sub)
        magnitude = sub.set_index("date").abs().groupby(level=0).mean()
        book[["abs_night", "abs_day"]] = magnitude.reindex(book["date"]).to_numpy()
        books[name] = book
        contributions[name] = 100 * sub["r_night"].astype(float).sum() / total if total else np.nan
    return books, pd.Series(contributions, name="Share of summed night returns (%)")
