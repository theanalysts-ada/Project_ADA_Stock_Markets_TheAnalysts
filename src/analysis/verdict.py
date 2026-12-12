import numpy as np
import pandas as pd

COSTS_BP = (0, 2, 5, 10, 20)  # cost per round trip, in basis points
VERDICT_BOOKS = ("SPY", "Stocks, equal-weighted")
SPLIT = "2009-01-01"  # Cliff, Cooper and Gulen published the anomaly in 2008


def block_means(x, block=21, n=1000, seed=0):
    """Means of n block-bootstrap samples of x (blocks of consecutive days, as in Part II)."""
    starts = np.random.default_rng(seed).integers(0, len(x) - block + 1, size=(n, len(x) // block + 1))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n, -1)[:, :len(x)]
    return x[idx].mean(axis=1)


def gap_before_after(books, split=SPLIT):
    """Annualised night - day gap (%) before and after the split, and the change with its 95 % CI."""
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
    return (252 * 100 * pd.DataFrame(rows).T).round(1)


def wealth_after_costs(book, costs_bp=COSTS_BP):
    """Value of $1 held overnight only after a cost per round trip, and buy-and-hold."""
    book = book.dropna(subset=["r_night", "r_day"])
    night, day = book["r_night"].astype(float), book["r_day"].astype(float)
    out = pd.DataFrame({"date": book["date"], "buy_hold": ((1 + night) * (1 + day)).cumprod()})
    for c in costs_bp:
        out[f"{c} bp"] = ((1 + night) * (1 - c / 1e4)).cumprod()
    return out


def break_even(m):
    """Costs (bp) that bring $1 back to $1 and to buy-and-hold, from mean log returns [night, day]."""
    # $1 after N nights at cost c: exp(N * mean log(1 + r_night)) * (1 - c)^N
    return 1e4 * (1 - np.exp(-m[..., 0])), 1e4 * (1 - np.exp(m[..., 1]))


def break_even_costs(books):
    """Break-even costs (bp) of trading every night, with 95 % CIs."""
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
