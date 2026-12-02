import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.analysis.crime import block_bootstrap_ci, night_indicator_regression
from src.config import STUDY_START_YEAR
from src.features.calendar import build_night_calendar
from src.features.returns import TRADING_DAYS_PER_YEAR, cumulative_wealth

# Return units: x100 for %, x10000 for bp; rounding only controls displayed precision.

# Filing times exist from 2003.
TIMED_START_YEAR = 2003
# Exclude filings within two sessions on either side: allow for delayed 8-K reporting.
QUIET_WINDOW = 2
# Keep coverage tables in the same order, from verified to unavailable identities.
STATUS_ORDER = ["verified", "unmatched", "name_mismatch", "foreign_filer", "no_8k", "download_failed"]


def session_windows(start_date: str, end_date: str) -> pd.DataFrame:
    """NYSE sessions with previous_close, market_open, market_close (UTC) and i (session number)."""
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


def filing_time_share_by_year(filings: pd.DataFrame) -> pd.DataFrame:
    """Number of 8-Ks per year and share of them with a recorded time."""
    eight_k = filings[filings["form"] == "8-K"]
    by_year = eight_k.groupby(eight_k["filing_date"].dt.year)
    table = pd.DataFrame({"filings": by_year.size(), "share_time_known (%)": 100 * by_year["time_known"].mean()})
    return table.rename_axis("year").round(1)


def filing_time_profile(assigned: pd.DataFrame) -> pd.DataFrame:
    """Share of 8-Ks accepted in each 30-minute slot of the New York clock."""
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
    """Share of 8-Ks filed in the night, in the trading day, or at an unknown time."""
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


def coverage_table(identity: pd.DataFrame, stocks: pd.DataFrame) -> pd.DataFrame:
    """Number of stocks and share of the study sample in each identity status."""
    rows_per_ticker = stocks.groupby("ticker", observed=True).size().rename("rows")
    table = identity.merge(rows_per_ticker, left_on="ticker", right_index=True)
    table = table.groupby("status").agg(tickers=("ticker", "size"), rows=("rows", "sum"))
    table["share of tickers (%)"] = 100 * table["tickers"] / table["tickers"].sum()
    table["share of rows (%)"] = 100 * table["rows"] / table["rows"].sum()
    order = [s for s in STATUS_ORDER if s in table.index]
    return table.loc[order].drop(columns="rows").round(1)


def build_news_panel(
    stocks: pd.DataFrame, identity: pd.DataFrame, assigned: pd.DataFrame, windows: pd.DataFrame,
    start_year: int = STUDY_START_YEAR, quiet_window: int = QUIET_WINDOW,
) -> pd.DataFrame:
    """Stock-days of verified companies, after their first EDGAR filing, with 8-K flags.

    A stock-day is quiet when the company filed nothing within quiet_window sessions.
    Night / day flags need the filing time, so they are reliable only when timed is True.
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
    """Equal-weighted overnight and intraday returns per date, with the number of stocks n."""
    by_date = df.groupby("date")
    daily = pd.DataFrame({"r_night": by_date["r_night"].mean(), "r_day": by_date["r_day"].mean(), "n": by_date.size()})
    return daily.reset_index()


def news_portfolios(panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Daily equal-weighted portfolios of all, news (8-K that day, from 2003) and quiet stock-days."""
    covered = panel.dropna(subset=["r_night", "r_day"])
    with_news = covered["timed"] & (covered["news_night"] | covered["news_day"])
    return {
        "all": daily_mean(covered),
        "news": daily_mean(covered[with_news]),
        "quiet": daily_mean(covered[covered["quiet"]]),
    }


def news_paths(portfolios: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Value of $1 invested overnight only or intraday only, in the all and quiet portfolios."""
    paths = []
    for name in ["all", "quiet"]:
        daily = portfolios[name]
        paths.append(pd.DataFrame({
            "date": daily["date"],
            "group": name,
            "night": cumulative_wealth(daily["r_night"]).to_numpy(),
            "day": cumulative_wealth(daily["r_day"]).to_numpy(),
        }))
    return pd.concat(paths, ignore_index=True)


def news_decomposition(panel: pd.DataFrame) -> pd.DataFrame:
    """Share of the nights with an 8-K and their share of the summed overnight return (from 2003).

    No share for the days: the summed intraday return is close to zero.
    """
    days = panel[panel["timed"]].dropna(subset=["r_night", "r_day"])
    r_night = days["r_night"].astype("float64")
    r_day = days["r_day"].astype("float64")
    night_8k, day_8k = days["news_night"], days["news_day"]
    parts = {
        "night with 8-K": r_night[night_8k],
        "other night": r_night[~night_8k],
        "day with 8-K": r_day[day_8k],
        "other day": r_day[~day_8k],
    }
    rows = {}
    for name, r in parts.items():
        rows[name] = {
            "observations": len(r),
            "share of observations (%)": 100 * len(r) / len(days),
            "mean (bp)": 10000 * r.mean(),
            "share of summed return (%)": 100 * r.sum() / r_night.sum() if "night" in name else np.nan,
        }
    return pd.DataFrame.from_dict(rows, orient="index").round(2)


def gap_test(daily: pd.DataFrame) -> dict:
    """Annualised night - day gap with its clustered CI and p-value (Part II regression)."""
    reg = night_indicator_regression(daily).iloc[0]
    return {
        "gap annualised (%)": reg["beta annualised (%)"],
        "CI low": reg["CI 95% low"],
        "CI high": reg["CI 95% high"],
        "p-value": reg["p-value"],
        "dates": int(reg["n days"]),
    }


def quiet_gap_tests(portfolios: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Night - day gap of the all, quiet and news portfolios, with the two tests of Part II."""
    labels = {"all": "all covered", "quiet": "quiet (no filing within 2 sessions)", "news": "with an 8-K"}
    rows = {}
    for name, label in labels.items():
        daily = portfolios[name]
        test = gap_test(daily)
        boot = block_bootstrap_ci(daily["r_night"] - daily["r_day"]).iloc[0]
        rows[label] = {
            "stock-days": int(daily["n"].sum()),
            "dates": test["dates"],
            "gap annualised (%)": test["gap annualised (%)"],
            "CI low (clustered)": test["CI low"],
            "CI high (clustered)": test["CI high"],
            "p-value": test["p-value"],
            "CI low (bootstrap)": boot["CI 95% low"],
            "CI high (bootstrap)": boot["CI 95% high"],
        }
    return pd.DataFrame.from_dict(rows, orient="index").round(3)


def timing_validation(panel: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute night and day returns with no 8-K, a night 8-K or a day 8-K (from 2003)."""
    days = panel[panel["timed"]].dropna(subset=["r_night", "r_day"])
    night_8k, day_8k = days["news_night"], days["news_day"]
    groups = {
        "no 8-K": ~(night_8k | day_8k | days["unknown"]),
        "night 8-K only": night_8k & ~day_8k,
        "day 8-K only": day_8k & ~night_8k,
    }
    rows = {}
    for name, mask in groups.items():
        rows[name] = {
            "|r_night| (bp)": 10000 * days.loc[mask, "r_night"].abs().mean(),
            "|r_day| (bp)": 10000 * days.loc[mask, "r_day"].abs().mean(),
            "n": int(mask.sum()),
        }
    return pd.DataFrame.from_dict(rows, orient="index").round(1)


def news_regression(panel: pd.DataFrame, night_col: str = "r_night") -> pd.DataFrame:
    """Overnight 8-K associations with signed and absolute returns, in bp, from 2003.

    The fixed effects are removed by subtracting the mean of each date; errors are clustered by date and stock.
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


def gap_by_issuer_group(stocks: pd.DataFrame, identity: pd.DataFrame) -> pd.DataFrame:
    """Night - day gap of equal-weighted portfolios for each kind of company."""
    verified = identity["status"] == "verified"
    groups = {
        "US filer, same ticker today": verified & (identity["match"] == "ticker"),
        "US filer, delisted or renamed since 2020": verified & (identity["match"] == "name"),
        "foreign filer (6-K / 20-F)": identity["status"] == "foreign_filer",
        "not linked to EDGAR": ~identity["status"].isin(["verified", "foreign_filer"]),
    }
    rows = {}
    for name, mask in groups.items():
        tickers = identity.loc[mask, "ticker"]
        group = stocks[stocks["ticker"].isin(tickers)].dropna(subset=["r_night", "r_day"])
        test = gap_test(daily_mean(group))
        rows[name] = {"tickers": group["ticker"].nunique(), "stock-days": len(group)}
        rows[name].update({k: v for k, v in test.items() if k != "dates"})
    return pd.DataFrame.from_dict(rows, orient="index").round(3)


def filing_session_distance(panel: pd.DataFrame, assigned: pd.DataFrame) -> np.ndarray:
    """Distance to the nearest observed filing, including amendments and untimed filings."""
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
    n: int = 1000, seed: int = 0,
) -> pd.DataFrame:
    """Paired moving-block inference on consecutive NYSE sessions.

    Dates excluded by a filter stay on the sampling grid and contribute no
    observation to that portfolio's conditional mean. Both portfolios use the
    same block draws for differences. Columns prefixed abs are optional.
    """
    days = pd.DatetimeIndex(sessions).sort_values().unique()
    if len(days) < 21:
        raise ValueError("At least 21 calendar sessions are required")
    values = []
    rows = []
    annualise = 100 * TRADING_DAYS_PER_YEAR
    base_n = daily[baseline].loc[daily[baseline]["date"].isin(days), "n"].sum()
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
    rng = np.random.default_rng(seed)
    boot = np.empty((n, len(rows), values.shape[1]))
    for draw in range(n):
        starts = rng.integers(0, len(days) - 20, size=int(np.ceil(len(days) / 21)))
        sample = values[:, :, (starts[:, None] + np.arange(21)).ravel()[:len(days)]]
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


def corporate_gap_books(panel: pd.DataFrame, macro_dates=(), night_col: str = "r_night") -> dict:
    """Equal-weight portfolios with common paired dividend-inclusive and price observations."""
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
