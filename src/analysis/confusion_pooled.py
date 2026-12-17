"""Part VI: does the attention of A reach B, and does B gain overnight after the spikes of A?

Specification, written before the pairs other than FORD / F were run:
    - pairs: PAIRS below, each with A = the well-known stock and B = the stock that may be bought by mistake;
    - event: a day when the volume of A is above 3 times its mean of the previous 20 sessions (as in Part V);
    - outcome: overnight return of B into the next session (day +1), minus the return of SPY on the same night,
      minus the usual value of that quantity for B;
    - events where B has an observed 8-K within 2 sessions are dropped, and events are at least 5 sessions apart;
    - placebos: the spikes of the 100 stocks closest in size to A (foreign companies excluded), used as fake
      events for the same B, with the same filters;
    - pooled score: mean of the scores of the pairs, each pair with the same weight;
    - p-value: one-sided, share of pooled placebo scores at least as large as the observed one.
"""

import numpy as np
import pandas as pd

from src.analysis.news import corporate_news_flags
from src.config import STUDY_START_YEAR
from src.data.load import load_prices
from src.data.quality import FILTERS, flag_suspicious
from src.data.sample import foreign_stocks
from src.features.returns import add_dollar_volume, add_returns
from src.features.volume import abnormal_volume

# (A, B): A is the well-known stock whose spikes are the events, B the stock that may be bought by mistake.
PAIRS = [("F", "FORD"), ("HPQ", "HP"), ("NWL", "GGG"), ("FCFS", "FCF"), ("AMSWA", "AMS"), ("TCPC", "TCP")]

# Flags of the nights of B. The liquidity filter would remove the small stocks we study, so we use
# the light filter plus the stale-open flag (open = previous close makes the overnight return wrong).
PAIR_FLAGS = FILTERS["light"] + ["open_equals_prev_close"]

MARKET = "SPY"
# Two events closer than this many sessions of B count as one (consecutive spikes overlap).
MIN_GAP = 5
# 80 % power at the 5 % level for a one-sided test: z(0.95) + z(0.80).
POWER_FACTOR = 1.645 + 0.842
SCORE_COLUMNS = ["n_events", "n_night", "score", "volume_score"]


def receiver_table(receiver: str, inputs: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
                   start_year: int = STUDY_START_YEAR) -> pd.DataFrame:
    """Sessions of B: market-adjusted overnight return, abnormal volume and nearby 8-K filings of B.

    Args:
        receiver: Ticker of B.
        inputs: Output of news_inputs.
        start_year: Sessions before this year are ignored.

    Returns:
        One row per session of B: date, r_night_mkt (flagged nights blanked, SPY subtracted), abn_volume,
        own_filing_near (observed 8-K of B within two sessions, the quiet window of Part IV) and news_covered
        (False when B is not covered by the 8-K data).
    """
    prices = load_prices(tickers=[receiver, MARKET])
    prices["ticker"] = prices["ticker"].astype(str)
    prices = flag_suspicious(add_dollar_volume(add_returns(prices)))
    market_night = prices[prices["ticker"] == MARKET].set_index("date")["r_night"].astype(float)
    rows = prices[(prices["ticker"] == receiver) & (prices["date"].dt.year >= start_year)]
    rows = abnormal_volume(rows.sort_values("date"))
    night = rows["r_night"].astype(float).where(~rows[PAIR_FLAGS].any(axis=1))
    rows["r_night_mkt"] = night - rows["date"].map(market_night).astype(float)
    rows = rows[["date", "r_night_mkt", "abn_volume"]].reset_index(drop=True)

    identity, windows, assigned = inputs
    flags = corporate_news_flags(pd.DataFrame({"ticker": receiver, "date": rows["date"]}), identity, assigned, windows)
    quiet = rows["date"].map(flags.set_index("date")["quiet_2"])
    rows["own_filing_near"] = quiet.eq(False).fillna(False).astype(bool)
    rows["news_covered"] = quiet.notna()
    return rows


def kept_events(rows: pd.DataFrame, event_dates: pd.DatetimeIndex) -> np.ndarray:
    """Events kept on the sessions of B: no 8-K of B nearby, and at least MIN_GAP sessions after the previous one.

    Args:
        rows: Output of receiver_table.
        event_dates: Dates of the events (spikes of A or of a placebo stock).

    Returns:
        Boolean array, one value per row of rows: True on the sessions kept as events.
    """
    mask = rows["date"].isin(event_dates).to_numpy() & ~rows["own_filing_near"].to_numpy()
    keep = np.zeros(len(mask), dtype=bool)
    last = -MIN_GAP
    for i in np.flatnonzero(mask):
        if i - last >= MIN_GAP:
            keep[i] = True
            last = i
    return keep


def night_after(rows: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Overnight return of B into the next session for an event on each session, and its usual value.

    Args:
        rows: Output of receiver_table.

    Returns:
        The next-night market-adjusted return for each row, and the mean of r_night_mkt over all sessions.
    """
    night = rows["r_night_mkt"].astype(float)
    return night.shift(-1).to_numpy(dtype=float), float(np.nanmean(night))


def event_scores(rows: pd.DataFrame, event_dates: pd.DatetimeIndex) -> dict:
    """Score and volume score of B for a set of event dates (decimal form: 0.01 = one point).

    Args:
        rows: Output of receiver_table.
        event_dates: Dates of the events (spikes of A or of a placebo stock).

    Returns:
        A dict: n_events, n_night (events with a valid overnight return on day +1), score (mean overnight return of
        the events minus its usual value for B) and volume_score (mean log abnormal volume of B on the event day
        minus its usual value).
    """
    events = kept_events(rows, event_dates)
    values, usual = night_after(rows)
    after = values[events]
    after = after[~np.isnan(after)]
    log_volume = np.log(rows["abn_volume"].where(rows["abn_volume"] > 0)).to_numpy(dtype=float)
    volume_event = log_volume[events]
    volume_event = volume_event[~np.isnan(volume_event)]
    return {
        "n_events": int(events.sum()),
        "n_night": len(after),
        "score": float(after.mean() - usual) if len(after) else np.nan,
        "volume_score": float(volume_event.mean() - np.nanmean(log_volume)) if len(volume_event) else np.nan,
    }


def event_table(rows: pd.DataFrame, event_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """The events kept by event_scores, one row each: date, overnight return on day +1 and its usual value.

    Args:
        rows: Output of receiver_table.
        event_dates: Dates of the events (spikes of A).

    Returns:
        One row per kept event: date, outcome (overnight return on day +1) and usual.
    """
    events = kept_events(rows, event_dates)
    values, usual = night_after(rows)
    return pd.DataFrame({"date": rows["date"][events].to_numpy(), "outcome": values[events], "usual": usual})


def stock_sizes(start_year: int = STUDY_START_YEAR) -> pd.DataFrame:
    """Median dollar volume (dollar), number of days (days) and type (is_stock) of every ticker since start_year.

    Args:
        start_year: Days before this year are ignored.

    Returns:
        One row per ticker (index: ticker as text), columns dollar, days and is_stock.
    """
    volume = load_prices(columns=["ticker", "date", "close", "volume", "asset_type"])
    volume = volume[volume["date"].dt.year >= start_year].copy()
    volume["dollar"] = volume["close"].astype(float) * volume["volume"].astype(float)
    by_ticker = volume.groupby("ticker", observed=True)
    table = pd.DataFrame({
        "dollar": by_ticker["dollar"].median(),
        "days": by_ticker["dollar"].size(),
        "is_stock": by_ticker["asset_type"].first() == "stock",
    })
    table.index = table.index.astype(str)
    return table


def pick_placebos(sizes: pd.DataFrame, buzz: str, receiver: str, n_placebos: int = 100,
                  min_days: int = 2000) -> list[str]:
    """The n stocks closest in size to A (log of the median dollar volume), without foreign companies, A and B.

    There is no dollar-volume floor: some A are small stocks, and a floor would give placebos far larger than A.

    Args:
        sizes: Output of stock_sizes.
        buzz: Ticker of A.
        receiver: Ticker of B.
        n_placebos: Number of placebo stocks.
        min_days: Minimum number of days of data for a placebo stock.

    Returns:
        Tickers of the placebo stocks, closest in size first.
    """
    eligible = sizes[(sizes["days"] >= min_days) & sizes["is_stock"] & (sizes["dollar"] > 0)]["dollar"]
    eligible = eligible[~eligible.index.isin(set(foreign_stocks()) | {buzz, receiver})]
    size_gap = (np.log(eligible) - np.log(sizes.loc[buzz, "dollar"])).abs()
    return size_gap.nsmallest(n_placebos).index.tolist()


def spike_dates(tickers: list[str], threshold: float = 3.0) -> dict[str, pd.DatetimeIndex]:
    """{ticker: dates when its volume is above `threshold` times its mean of the previous 20 sessions}.

    Args:
        tickers: Tickers to scan.
        threshold: Above this ratio, the day is a spike (as in abnormal_volume).

    Returns:
        Dictionary {ticker: spike dates}; tickers without a spike are absent.
    """
    volume = load_prices(tickers=list(tickers), columns=["ticker", "date", "volume"])
    volume["ticker"] = volume["ticker"].astype(str)
    spikes = abnormal_volume(volume, threshold=threshold)
    spikes = spikes[spikes["spike"]]
    return {ticker: pd.DatetimeIndex(group["date"]) for ticker, group in spikes.groupby("ticker")}


def pair_test(buzz: str, receiver: str, sizes: pd.DataFrame, inputs: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
              n_placebos: int = 100) -> dict:
    """Scores of B after the spikes of A and after the spikes of each placebo stock.

    Args:
        buzz: Ticker of A.
        receiver: Ticker of B.
        sizes: Output of stock_sizes.
        inputs: Output of news_inputs.
        n_placebos: Number of placebo stocks.

    Returns:
        A dict with the real scores (real), the placebo scores (placebos, one row per placebo stock), the event table
        of A (events), the sizes of A and B, and the share of sessions of B with a nearby 8-K and with 8-K coverage.
    """
    rows = receiver_table(receiver, inputs)
    placebos = pick_placebos(sizes, buzz, receiver, n_placebos)
    spikes = spike_dates([buzz] + placebos)
    empty = pd.DatetimeIndex([])
    return {
        "buzz": buzz, "receiver": receiver,
        "real": event_scores(rows, spikes.get(buzz, empty)),
        "placebos": pd.DataFrame([{"placebo": p, **event_scores(rows, spikes.get(p, empty))} for p in placebos]),
        "events": event_table(rows, spikes.get(buzz, empty)),
        "dollar_buzz": float(sizes.loc[buzz, "dollar"]), "dollar_receiver": float(sizes.loc[receiver, "dollar"]),
        "own_news_share": float(rows["own_filing_near"].mean()), "news_coverage": float(rows["news_covered"].mean()),
    }


def empirical_p(observed: float, null: np.ndarray) -> float:
    """One-sided p-value: (1 + number of null values >= observed) / (1 + number of null values).

    Args:
        observed: Observed score.
        null: Placebo scores; NaN values are ignored.

    Returns:
        The p-value.
    """
    null = np.asarray(null, dtype=float)
    null = null[~np.isnan(null)]
    return float((1 + (null >= observed).sum()) / (1 + len(null)))


def pooled_test(results: list[dict], column: str = "score", n_draws: int = 10000, seed: int = 0,
                keep_draws: bool = False) -> dict:
    """Pooled score of the pairs (equal weights) and its p-value against pooled placebo scores.

    Each draw picks one placebo score per pair at random, independently across pairs, and averages them.

    Args:
        results: List of outputs of pair_test (or load_results).
        column: "score" (overnight return) or "volume_score" (abnormal volume).
        n_draws: Number of pooled placebo scores.
        seed: Seed of the random draws.
        keep_draws: Also return the pooled placebo scores (key "draws").

    Returns:
        A dict: observed pooled score, p, mean and standard deviation of the pooled placebo scores, minimal
        detectable effect (80 % power, one-sided 5 %), the pairs used and the number of events.
    """
    rng = np.random.default_rng(seed)
    used, observed, nulls, n_events = [], [], [], 0
    for result in results:
        real = result["real"]
        placebo = result["placebos"][column].to_numpy(dtype=float)
        placebo = placebo[~np.isnan(placebo)]
        if np.isnan(real[column]) or len(placebo) == 0:
            continue
        used.append(f"{result['buzz']}/{result['receiver']}")
        observed.append(real[column])
        nulls.append(placebo)
        n_events += real["n_night"] if column == "score" else real["n_events"]
    draws = np.mean([rng.choice(null, size=n_draws) for null in nulls], axis=0)
    score = float(np.mean(observed))
    sd = float(draws.std())
    out = {
        "score": score, "p": empirical_p(score, draws), "placebo_sd": sd, "placebo_mean": float(draws.mean()),
        "min_detectable": POWER_FACTOR * sd, "pairs": used, "n_events": n_events,
    }
    if keep_draws:
        out["draws"] = draws
    return out


def results_to_table(results: list[dict]) -> pd.DataFrame:
    """Long table of the real and placebo scores of every pair (one row per pair and stock), to save as a CSV file.

    Args:
        results: List of outputs of pair_test.

    Returns:
        One row per pair and stock: A, B, kind (real or placebo), id (ticker of the event stock) and the scores.
    """
    rows = []
    for r in results:
        base = {"A": r["buzz"], "B": r["receiver"]}
        rows.append({**base, "kind": "real", "id": r["buzz"], **r["real"]})
        rows += [{**base, "kind": "placebo", "id": p["placebo"], **p[SCORE_COLUMNS]}
                 for _, p in r["placebos"].iterrows()]
    return pd.DataFrame(rows)


def load_results(table: pd.DataFrame) -> list[dict]:
    """Inverse of results_to_table: the list of results that pooled_test takes, in the order of PAIRS.

    Args:
        table: Output of results_to_table (e.g. read back from the CSV file).

    Returns:
        One dict per pair: buzz, receiver, real (dict of scores) and placebos (one row per placebo stock).
    """
    results = []
    for buzz, receiver in PAIRS:
        part = table[(table["A"] == buzz) & (table["B"] == receiver)]
        real = part[part["kind"] == "real"].iloc[0]
        placebos = part[part["kind"] == "placebo"].rename(columns={"id": "placebo"})
        results.append({
            "buzz": buzz, "receiver": receiver,
            "real": {k: (int(real[k]) if k.startswith("n_") else float(real[k])) for k in SCORE_COLUMNS},
            "placebos": placebos[["placebo"] + SCORE_COLUMNS].reset_index(drop=True),
        })
    return results


def pairs_with_names(pairs: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """The six pairs with the company names, their sizes, their events and the 8-K coverage of B.

    Args:
        pairs: pair_table.csv, written by scripts/run_confusion.py.
        meta: Metadata from load_metadata.

    Returns:
        One row per pair.
    """
    names = (meta.drop_duplicates("ticker").set_index("ticker")["security_name"]
             .str.split(r" - | Common Stock| Common Units|,", regex=True).str[0])
    return pd.DataFrame({
        "A": pairs["A"], "B": pairs["B"], "A company": pairs["A"].map(names), "B company": pairs["B"].map(names),
        "A $/day (M)": pairs["A $/day (M)"], "B $/day (M)": pairs["B $/day (M)"],
        "spike days": pairs["events"], "with a valid night": pairs["events day+1"],
        "B 8-K nearby (%)": pairs["B 8-K nearby (%)"], "8-K coverage (%)": pairs["8-K coverage (%)"],
    })


def receiver_nights(events: pd.DataFrame, receiver: str = "FORD") -> pd.Series:
    """Excess overnight return of B after each spike of A, for one pair, largest first.

    Args:
        events: events.csv, written by scripts/run_confusion.py.
        receiver: Ticker of B.

    Returns:
        Excess return of each event (points): the night after the spike minus its usual night.
    """
    rows = events[events["B"].eq(receiver)].dropna(subset=["outcome"])
    return (100 * (rows["outcome"] - rows["usual"])).sort_values(ascending=False)
