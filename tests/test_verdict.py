import numpy as np
import pandas as pd
import pytest

from src.analysis.verdict import break_even_costs, gap_before_after, wealth_after_costs


def book(night, day, n=500):
    return pd.DataFrame({"date": pd.bdate_range("2007-01-01", periods=n), "r_night": night, "r_day": day})


def test_break_even_costs():
    table = break_even_costs({"toy": book(0.001, -0.0004)})
    assert table.loc["toy", "to $1 (bp)"] == pytest.approx(1e4 * (1 - 1 / 1.001), abs=0.01)
    assert table.loc["toy", "to buy-and-hold (bp)"] == pytest.approx(4, abs=0.01)


def test_wealth_is_back_to_one_at_break_even():
    toy = book(np.random.default_rng(0).normal(4e-4, 0.01, 500), 0.0)
    cost = break_even_costs({"toy": toy}).loc["toy", "to $1 (bp)"]
    assert wealth_after_costs(toy, [cost])[f"{cost} bp"].iloc[-1] == pytest.approx(1, abs=0.01)


def test_gap_before_after():
    toy = book(0.001, 0.0, n=1000)
    toy.loc[toy["date"] >= "2009-01-01", "r_night"] = 0.0
    row = gap_before_after({"toy": toy}).loc["toy"]
    assert row["before"] == pytest.approx(25.2) and row["after"] == 0 and row["change"] == pytest.approx(-25.2)
