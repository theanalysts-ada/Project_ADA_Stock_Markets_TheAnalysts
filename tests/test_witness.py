import numpy as np
import pandas as pd

from src.analysis.news import session_windows
from src.analysis.witness import FEATURES, decision_panel


def toy():
    windows = session_windows("2003-01-02", "2003-04-30")
    n = len(windows)
    prices = pd.DataFrame({
        "ticker": "ZZTOY", "date": windows["date"], "asset_type": "stock", "illiquid": False,
        "extreme_return": False, "spliced_history": False,
        "r_night": np.linspace(-0.01, 0.01, n), "r_day": 0.001, "volume": 100.0, "dollar_volume": 1e6,
    })
    prices.loc[30, "volume"] = 500.0  # attention spike in session 30
    filings = pd.DataFrame({"cik": [1], "i": [40], "ticker": ["ZZTOY"], "first_filing": ["2000-01-01"]})
    verified = filings[["ticker", "cik", "first_filing"]]
    macro = pd.DataFrame({"date": windows["date"], "macro": False})
    return prices, windows, filings, verified, macro


def test_target_is_the_next_night_and_news_is_known_at_the_close():
    prices, windows, filings, verified, macro = toy()
    panel = decision_panel(prices, windows, filings, verified, macro).set_index("date")
    dates = windows["date"]
    assert panel.loc[dates[30], "target"] == prices.loc[31, "r_night"]
    assert panel.loc[dates[30], "quiet_spike"] == 1
    # The 8-K of session 40 counts from session 40 to 42, never before
    assert panel.loc[dates[38:45], "news_recent"].tolist() == [0, 0, 1, 1, 1, 0, 0]


def test_features_do_not_use_the_future():
    prices, windows, filings, verified, macro = toy()
    before = decision_panel(prices, windows, filings, verified, macro)
    prices.loc[50:, ["r_night", "r_day", "volume"]] = [0.5, 0.5, 1e4]
    after = decision_panel(prices, windows, filings, verified, macro)
    rows = before["date"] < windows["date"][50]
    pd.testing.assert_frame_equal(before.loc[rows, FEATURES], after.loc[rows, FEATURES])
