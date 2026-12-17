import numpy as np
import pandas as pd

from src.analysis.crime import block_means
from src.features.returns import TRADING_DAYS_PER_YEAR

COSTS_BP = (0, 2, 5, 10, 20)  # cost per round trip, in basis points
VERDICT_BOOKS = ("SPY", "Stocks, equal-weighted")
SPLIT = "2009-01-01"  # Cliff, Cooper and Gulen published the anomaly in 2008


def gap_before_after(books: dict[str, pd.DataFrame], split: str = SPLIT) -> pd.DataFrame:
    """Annualised night - day gap (%) before and after the split, and the change with its 95 % CI.

    Args:
        books: Dictionary {name: daily table with date, r_night and r_day}.
        split: First date of the "after" period.

    Returns:
        One row per book: gap before and after, change, and the 95 % CI of the change
        (change low, change high), all in % a year.
    """
    rows = {}
    for name, book in books.items():
        gap = (book["r_night"] - book["r_day"]).astype(float)
        before = gap[book["date"] < split].dropna().to_numpy()
        after = gap[book["date"] >= split].dropna().to_numpy()
        change = block_means(after) - block_means(before)
        rows[name] = {
            "before": before.mean(), "after": after.mean(), "change": after.mean() - before.mean(),
            "change low": np.percentile(change, 2.5), "change high": np.percentile(change, 97.5),
        }
    return (TRADING_DAYS_PER_YEAR * 100 * pd.DataFrame(rows).T).round(1)


def wealth_after_costs(book: pd.DataFrame, costs_bp: tuple[int, ...] = COSTS_BP) -> pd.DataFrame:
    """Value of $1 held overnight only after a cost per round trip, and buy-and-hold.

    Args:
        book: Daily table with date, r_night and r_day.
        costs_bp: Costs per round trip (bp).

    Returns:
        One row per date: buy_hold and one column per cost ("0 bp", "2 bp", ...) with the value of $1.
    """
    book = book.dropna(subset=["r_night", "r_day"])
    night, day = book["r_night"].astype(float), book["r_day"].astype(float)
    out = pd.DataFrame({"date": book["date"], "buy_hold": ((1 + night) * (1 + day)).cumprod()})
    for c in costs_bp:
        out[f"{c} bp"] = ((1 + night) * (1 - c / 1e4)).cumprod()
    return out


def break_even(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Costs (bp) that bring $1 back to $1 and to buy-and-hold, from mean log returns [night, day].

    Args:
        m: Mean log returns, last axis [night, day] (one pair, or one pair per bootstrap sample).

    Returns:
        Break-even cost to $1 and break-even cost to buy-and-hold (bp).
    """
    # $1 after N nights at cost c: exp(N * mean log(1 + r_night)) * (1 - c)^N
    return 1e4 * (1 - np.exp(-m[..., 0])), 1e4 * (1 - np.exp(m[..., 1]))


def break_even_costs(books: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Break-even costs (bp) of trading every night, with 95 % CIs.

    Args:
        books: Dictionary {name: daily table with r_night and r_day}.

    Returns:
        One row per book: number of nights, value of $1 overnight and buy-and-hold, and the break-even
        costs to $1 and to buy-and-hold (bp) with their 95 % CIs (low, high).
    """
    rows = {}
    for name, book in books.items():
        logs = np.log1p(book[["r_night", "r_day"]].dropna().astype(float).to_numpy())
        (one, hold), (one_draws, hold_draws) = break_even(logs.mean(axis=0)), break_even(block_means(logs))
        rows[name] = {
            "nights": len(logs),
            "$1 overnight": np.exp(logs[:, 0].sum()),
            "$1 buy-and-hold": np.exp(logs.sum()),
            "to $1 (bp)": one,
            "to $1 low": np.percentile(one_draws, 2.5),
            "to $1 high": np.percentile(one_draws, 97.5),
            "to buy-and-hold (bp)": hold,
            "to buy-and-hold low": np.percentile(hold_draws, 2.5),
            "to buy-and-hold high": np.percentile(hold_draws, 97.5),
        }
    return pd.DataFrame(rows).T.round(2)
