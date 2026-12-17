import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.analysis.news import assign_sessions

# Return units: x100 for %, x10000 for bp; rounding only controls displayed precision.


def place_events(events: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Put each macro release in the night or the day of a session, as for the 8-Ks.

    Args:
        events: Releases with event, release (time-zone aware), date and optionally scheduled,
            from news_release_calendar.
        windows: Session table from session_windows.

    Returns:
        One row per release: event, release (UTC), date, timing and scheduled.
    """
    releases = events[["event", "release", "date"]].rename(
        columns={"release": "accepted", "date": "filing_date"},
    ).reset_index(drop=True)
    releases["accepted"] = releases["accepted"].dt.tz_convert("UTC")
    releases["time_known"] = True
    releases["scheduled"] = events["scheduled"].to_numpy() if "scheduled" in events else True
    placed = assign_sessions(releases, windows)
    return placed[["event", "accepted", "date", "timing", "scheduled"]].rename(
        columns={"accepted": "release"},
    ).drop_duplicates()


def macro_flags(placed: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Flags per session: "jobs report night", "CPI night", "FOMC day", "BLS night" and "macro" (any).

    Args:
        placed: Releases placed in sessions, from place_events.
        windows: Session table from session_windows.

    Returns:
        One row per session: date and the five boolean flags.
    """
    flags = pd.DataFrame({"date": windows["date"]})
    for event, timing in [("jobs report", "night"), ("CPI", "night"), ("FOMC", "day")]:
        dates = placed.loc[(placed["event"] == event) & (placed["timing"] == timing), "date"]
        flags[f"{event} {timing}"] = flags["date"].isin(dates)
    flags["BLS night"] = flags["jobs report night"] | flags["CPI night"]
    flags["macro"] = flags["BLS night"] | flags["FOMC day"]
    return flags


def expanded_macro_flags(placed: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Per-release and union indicators on the full NYSE session grid.

    Args:
        placed: Releases placed in sessions, from place_events.
        windows: Session table from session_windows.

    Returns:
        One row per session: date, one "event half" flag per event and timing, and the union flags
        macro, macro night, BLS night and scheduled FOMC day.
    """
    flags = windows[["date"]].copy()
    for (event, half), group in placed.groupby(["event", "timing"], sort=True):
        flags[f"{event} {half}"] = flags["date"].isin(group["date"])
    flags["macro"] = flags["date"].isin(placed["date"])
    flags["macro night"] = flags["date"].isin(placed.loc[placed["timing"].eq("night"), "date"])
    flags["BLS night"] = flags["date"].isin(
        placed.loc[placed["timing"].eq("night") & placed["event"].isin(["jobs report", "CPI"]), "date"]
    )
    flags["scheduled FOMC day"] = flags["date"].isin(
        placed.loc[placed["event"].eq("FOMC") & placed["scheduled"] & placed["timing"].eq("day"), "date"]
    )
    return flags


# Five HAC lags allow dependence over roughly one trading week; a modelling choice.
def _hac_rows(y: pd.Series, x: pd.DataFrame, maxlags: int = 5) -> list[dict]:
    """Regress y (in bp) on the event flags x with HAC errors.

    Flags that are always or never true are dropped.

    Args:
        y: Returns, as decimals (converted to bp).
        x: Boolean event flags, one column per event.
        maxlags: Number of HAC lags.

    Returns:
        One row per event: event, sessions, difference (bp), CI low, CI high and p-value.
    """
    x = x.loc[:, x.any() & ~x.all()]
    fit = sm.OLS(1e4 * y.astype(float), sm.add_constant(x.astype(float))).fit(
        cov_type="HAC", cov_kwds={"maxlags": maxlags},
    )
    ci = fit.conf_int()
    return [
        {"event": name, "sessions": int(x[name].sum()), "difference (bp)": fit.params[name],
         "CI low": ci.loc[name, 0], "CI high": ci.loc[name, 1], "p-value": fit.pvalues[name]}
        for name in x
    ]


def expanded_macro_returns(spy: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """SPY release-half means and joint signed/magnitude regressions with HAC errors.

    Args:
        spy: SPY daily returns with date, r_night and r_day.
        flags: Session flags from expanded_macro_flags.

    Returns:
        One row per half, outcome (signed, absolute) and event: release mean (bp), sessions,
        difference (bp), CI low, CI high and p-value.
    """
    data = spy.merge(flags, on="date").sort_values("date").dropna(subset=["r_night", "r_day"])
    rows = []
    exclude = {"macro", "macro night", "BLS night", "scheduled FOMC day"}
    for half in ("night", "day"):
        cols = [name for name in flags if name not in exclude and name.endswith(f" {half}")]
        r = data[f"r_{half}"]
        for outcome, y in (("signed", r), ("absolute", r.abs())):
            for row in _hac_rows(y, data[cols]):
                rows.append({
                    "half": half, "outcome": outcome,
                    "release mean (bp)": 1e4 * y[data[row["event"]]].mean(), **row,
                })
    return pd.DataFrame(rows).set_index(["half", "outcome", "event"])


def macro_night_contribution(spy: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """SPY overnight log return shares, with the combined row counting a night once.

    Args:
        spy: SPY daily returns with date and r_night.
        flags: Session flags from expanded_macro_flags.

    Returns:
        One row per night flag: sessions, share of sessions (%) and share of overnight log return (%).
    """
    data = spy.merge(flags, on="date").dropna(subset=["r_night"])
    night = np.log1p(data["r_night"].astype(float))
    cols = [name for name in flags if name.endswith(" night")]
    return pd.DataFrame({
        name: {"sessions": int(data[name].sum()), "share of sessions (%)": 100 * data[name].mean(),
               "share of overnight log return (%)": 100 * night[data[name]].sum() / night.sum()}
        for name in cols
    }).T.rename_axis("release")


def prefomc_drift(spy: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """HAC contrasts for measurable returns around scheduled daytime FOMC announcements.

    Args:
        spy: SPY daily returns with date, r_night and r_day.
        flags: Session flags from expanded_macro_flags.

    Returns:
        One row per period and outcome: meeting mean (bp), sessions, difference (bp), CI low, CI high
        and p-value.
    """
    data = flags[["date", "scheduled FOMC day"]].merge(spy, on="date", how="left").sort_values("date")
    data["previous intraday"] = data["r_day"].shift()
    data["pre-release proxy"] = (1 + data["previous intraday"]) * (1 + data["r_night"]) - 1
    outcomes = {
        "Previous intraday": "previous intraday",
        "Announcement overnight": "r_night",
        "Previous open to announcement open": "pre-release proxy",
        "Announcement intraday": "r_day",
    }
    rows = []
    original_end = data["date"].le("2011-03-31")
    for period, sub in {
        "All study years": data, "Through March 2011": data[original_end],
        "After March 2011": data[~original_end],
    }.items():
        for label, column in outcomes.items():
            valid = sub.dropna(subset=[column])
            for row in _hac_rows(valid[column], valid[["scheduled FOMC day"]]):
                rows.append({
                    "period": period, "outcome": label,
                    "meeting mean (bp)": 1e4 * valid.loc[valid[row["event"]], column].mean(),
                    **{key: value for key, value in row.items() if key != "event"},
                })
    return pd.DataFrame(rows).set_index(["period", "outcome"])
