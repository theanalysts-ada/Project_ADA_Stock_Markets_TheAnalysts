import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.analysis.crime import block_bootstrap_ci
from src.analysis.macro import expanded_macro_flags, place_events
from src.analysis.news import (
    assign_sessions, build_news_panel, corporate_event_books, corporate_news_flags,
    session_gap_table, session_windows,
)
from src.data.macro import news_release_calendar
from src.visualization.news import plot_news_exclusions


def test_session_boundaries_and_missing_timestamps():
    windows = session_windows("2019-07-02", "2019-07-08")
    filings = pd.DataFrame({
        "accepted": pd.to_datetime([
            "2019-07-03 13:29Z", "2019-07-03 13:30Z", "2019-07-03 17:00Z",
            "2019-07-06 20:00Z", None,
        ], utc=True),
        "filing_date": pd.to_datetime(["2019-07-03"] * 3 + ["2019-07-06", "2019-07-04"]),
        "time_known": [True, True, True, True, False],
    })
    got = assign_sessions(filings, windows)
    assert got["timing"].tolist() == ["night", "day", "night", "night", "unknown"]
    assert got["date"].dt.day.tolist() == [3, 3, 5, 8, 5]


def test_quiet_distance_is_in_sessions_and_coverage_is_nullable():
    windows = session_windows("2019-07-01", "2019-07-12")
    dates = windows["date"]
    keys = pd.DataFrame({"ticker": ["ABC"] * 3 + ["UNCOVERED"], "date": dates.iloc[[0, 2, 5, 2]].to_numpy()})
    identity = pd.DataFrame({"ticker": ["ABC"], "cik": [1], "status": ["verified"], "first_filing": ["2010-01-01"]})
    assigned = pd.DataFrame({
        "cik": [1, 1], "i": [2, 2], "form": ["8-K", "8-K"], "timing": ["day", "night"], "earnings": [True, False],
    })
    panel = build_news_panel(keys.assign(r_night=.01, r_night_price=.008, r_day=.002), identity, assigned, windows)
    assert panel["filing_distance"].tolist() == [2, 0, 3]
    books, shares = corporate_event_books(panel)
    assert books["Earnings 8-K"]["n"].sum() == 1
    assert books["Other 8-K"].empty
    assert books["Quiet ±2"]["n"].sum() == 1
    assert shares.drop("All covered").sum() == pytest.approx(100)
    flags = corporate_news_flags(keys, identity, assigned, windows)
    assert flags["quiet_2"].iloc[:3].tolist() == [False, False, True]
    assert pd.isna(flags["observed_filing"].iloc[3])
    assert flags["news_night"].iloc[1] and flags["news_day"].iloc[1]


def test_bootstrap_matches_shared_spec_and_pairs_exclusions():
    dates = pd.bdate_range("2020-01-01", periods=84)
    days = pd.DataFrame({"date": dates, "r_night": np.linspace(-.02, .03, 84), "r_day": .002, "n": 3})
    result = session_gap_table({"All covered": days, "Same": days, "Sparse": days.iloc[::3]}, dates)
    shared = block_bootstrap_ci(days["r_night"] - days["r_day"]).iloc[0]
    assert result.loc["All covered", "CI low"] == pytest.approx(shared["CI 95% low"], abs=.005)
    assert result.loc["All covered", "CI high"] == pytest.approx(shared["CI 95% high"], abs=.005)
    assert result.loc["Same", "change CI low"] == result.loc["Same", "change CI high"] == 0
    assert result.loc["Sparse", "dates"] == 28
    assert result.loc["Sparse", "coverage (%)"] == pytest.approx(100 / 3)


def test_live_calendar_cache_keeps_overlaps_and_fomc_time():
    events = news_release_calendar("2003-01-01", "2020-04-01")
    assert set(events["event"]) == {"jobs report", "CPI", "PPI", "Retail Sales", "GDP", "FOMC"}
    march_2020 = events[events["date"].eq("2020-03-15")].iloc[0]
    assert march_2020["event"] == "FOMC"
    assert march_2020["release"].hour == 17
    assert not march_2020["scheduled"]
    windows = session_windows("2020-03-10", "2020-03-20")
    placed = place_events(events[events["date"].between("2020-03-10", "2020-03-20")], windows)
    flags = expanded_macro_flags(placed, windows).set_index("date")
    assert flags.loc["2020-03-16", "FOMC night"]
    assert flags.loc["2020-03-16", "macro"]
    assert not flags.loc["2020-03-16", "scheduled FOMC day"]
    overlap = events[events["date"].eq("2019-04-01")]
    assert overlap.loc[overlap["event"].eq("Retail Sales"), "release"].dt.hour.item() == 8



def test_macro_overlap_and_empty_calendar():
    windows = session_windows("2020-03-10", "2020-03-20")
    date = pd.Timestamp("2020-03-11")
    events = pd.DataFrame({
        "event": ["CPI", "PPI", "CPI"], "date": [date] * 3,
        "release": [pd.Timestamp("2020-03-11 08:30", tz="America/New_York")] * 3,
    })
    placed = place_events(events, windows)
    assert len(placed) == 2
    flags = expanded_macro_flags(placed, windows)
    assert flags["CPI night"].sum() == flags["PPI night"].sum() == flags["macro night"].sum() == 1
    assert place_events(events.iloc[:0], windows).empty



def test_exclusion_plot_uses_one_row_per_scenario():
    base = pd.DataFrame({"gap (%)": [2.0, 1.0], "CI low": [-1.0, -2.0], "CI high": [4.0, 3.0]},
                        index=["All covered", "Quiet ±2"])
    gaps = pd.concat({"With dividends": base, "Price only": base - 0.5})
    fig = plot_news_exclusions(gaps)
    try:
        ax = fig.axes[0]
        assert [tick.get_text() for tick in ax.get_yticklabels()] == ["All covered", "Quiet ±2"]
        assert len(ax.collections) == 2
    finally:
        plt.close(fig)
