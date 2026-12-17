import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.analysis.macro import macro_flags, place_events
from src.analysis.news_study import news_inputs
from src.analysis.crime import block_means
from src.analysis.news import TIMED_START_YEAR
from src.analysis.verdict import COSTS_BP
from src.data.macro import news_release_calendar
from src.data.sample import foreign_stocks
from src.features.volume import abnormal_volume

START = f"{TIMED_START_YEAR}-01-01"  # 8-K filing times are known from 2003
FEATURES = ["r_night", "r_day", "log_abn_volume", "spike", "covered", "news_recent", "quiet_spike",
            "night_hours", "macro", "log_dollar_volume"]
# New clues of VII.3b: how the stock closed, its recent nights and days, its price, and the calendar
CLUES = FEATURES + ["clv", "clv_l1", "clv_l2", "clv_mean5", "night_l1", "night_mean5", "night_mean20",
                    "night_mean60", "night_mean120", "night_mean250", "day_mean20", "vol20", "ret5", "range_hl",
                    "log_price", "r_day_rel", "dow", "turn_month"]
# The witness's large stocks (VII.3c) and the three periods of its margin
TOP_LARGE = "Model, top 10 % of the most traded fifth"
PERIODS = [(2006, 2010), (2011, 2015), (2016, 2020)]
BOOST = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=2000, l2_regularization=1.0,
             random_state=0)  # settings of the gradient boosting (model J of scripts/witness_search.py)


def decision_inputs(
    prices: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Sessions, 8-K sessions by ticker and macro flags, from the files of Part IV.

    Args:
        prices: Daily price table with a date column (its last date sets the end of the data).

    Returns:
        windows: one row per session, with its number i and its open and close times.
        filings: 8-K filings of the verified issuers, with cik, session i, ticker and first_filing.
        verified: verified issuers, with ticker, cik and first_filing.
        macro: one row per session, with a macro flag (scheduled macro release) and the other flags of macro_flags.
    """
    identity, windows, assigned = news_inputs(prices["date"].max())
    verified = identity.loc[identity["status"] == "verified", ["ticker", "cik", "first_filing"]]
    filings = assigned.loc[assigned["form"] == "8-K", ["cik", "i"]].merge(verified, on="cik")
    events = news_release_calendar(START, str(prices["date"].max().date()))
    macro = macro_flags(place_events(events, windows), windows)
    return windows, filings, verified, macro


def decision_panel(prices: pd.DataFrame, windows: pd.DataFrame, filings: pd.DataFrame, verified: pd.DataFrame,
                   macro: pd.DataFrame) -> pd.DataFrame:
    """One row per stock and night: what is known at the close (16:00), and the return of the night.

    Args:
        prices: Daily price table of all assets (stocks are kept).
        windows: Sessions, output of decision_inputs.
        filings: 8-K filings by ticker and session, output of decision_inputs.
        verified: Verified issuers, output of decision_inputs.
        macro: Macro flags by session, output of decision_inputs.

    Returns:
        One row per stock and decision day: ticker, date, next_date, target (return of the coming night)
        and the FEATURES columns.
    """
    df = prices.loc[prices["asset_type"].eq("stock") & ~prices["ticker"].isin(foreign_stocks())
                    & prices["date"].ge(pd.Timestamp(START) - pd.Timedelta(days=60)),
                    ["ticker", "date", "r_night", "r_day", "volume", "dollar_volume", "illiquid",
                     "extreme_return", "spliced_history"]]
    # Data errors of Part I: history of another security, and returns above 50 % on the day of the decision
    df = df[~df["spliced_history"] & ~df["extreme_return"]]
    df = abnormal_volume(df).merge(windows[["date", "i"]], on="date")
    df["ticker"] = df["ticker"].astype(str)

    # The night: close of session i -> open of session i + 1 (next row of the same stock)
    nxt = df.groupby("ticker")[["i", "r_night", "illiquid", "date"]].shift(-1)
    df["target"], df["next_date"] = nxt["r_night"], nxt["date"]
    df = df[(nxt["i"] == df["i"] + 1) & nxt["illiquid"].eq(False) & df["next_date"].ge(START)].copy()

    # 8-K filed in sessions i-2 to i, i.e. before the close (a filing after 16:00 belongs to session i + 1)
    recent = pd.concat([filings.assign(i=filings["i"] + k) for k in range(3)])[["ticker", "i"]].drop_duplicates()
    df["news_recent"] = df.merge(recent.assign(hit=1), on=["ticker", "i"], how="left")["hit"].fillna(0).to_numpy()
    first = df["ticker"].map(verified.drop_duplicates("ticker").set_index("ticker")["first_filing"])
    df["covered"] = (df["date"] >= pd.to_datetime(first)).astype(int)
    df["quiet_spike"] = (df["spike"] & df["covered"].eq(1) & df["news_recent"].eq(0)).astype(int)

    # The coming night: its length and a scheduled macro release before or during the next session
    hours = (windows["market_open"] - windows["previous_close"]).dt.total_seconds() / 3600
    df["night_hours"] = df["i"].map(hours.shift(-1))
    df["macro"] = df["next_date"].map(macro.set_index("date")["macro"]).astype(float)

    df["spike"] = df["spike"].astype(int)
    df["log_abn_volume"] = np.log(df["abn_volume"])
    df["log_dollar_volume"] = np.log(df["dollar_volume"])
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES + ["target"])
    return df[["ticker", "date", "next_date", "target"] + FEATURES].reset_index(drop=True)


def walk_forward(panel: pd.DataFrame, first_test: int = 2006) -> tuple[np.ndarray, pd.DataFrame, pd.Series]:
    """Each year, train a logistic regression on all past years and score the nights of the year.

    Args:
        panel: Output of decision_panel.
        first_test: First test year.

    Returns:
        scores: predicted probability that the night return is positive, one per row of panel
            (NaN before first_test).
        coefs: one row per test year, one column per feature (standardised coefficients).
        auc: AUC of each test year.
    """
    year = panel["next_date"].dt.year
    X, y = panel[FEATURES].to_numpy(float), panel["target"].gt(0).to_numpy()
    scores, coefs, auc = np.full(len(panel), np.nan), {}, {}
    for test_year in range(first_test, year.max() + 1):
        train, test = (year < test_year).to_numpy(), (year == test_year).to_numpy()
        model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X[train], y[train])
        scores[test] = model.predict_proba(X[test])[:, 1]
        coefs[test_year] = model[-1].coef_[0]
        auc[test_year] = roc_auc_score(y[test], scores[test])
    return scores, pd.DataFrame(coefs, index=FEATURES).T, pd.Series(auc, name="AUC")


def add_clues(panel: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Add the new clues of VII.3b, all known at the close, and the night relative to the other stocks.

    Args:
        panel: Output of decision_panel.
        prices: Daily price table of all assets.

    Returns:
        panel with the CLUES columns and target_rel (night return minus the mean of all stocks that night).
        Infinite values are set to NaN.
    """
    df = prices.loc[prices["asset_type"].eq("stock") & prices["date"].ge("2001-06-01")
                    & ~prices["spliced_history"] & ~prices["extreme_return"],
                    ["ticker", "date", "r_night", "r_day", "close", "high_adj", "low_adj", "close_adj"]]
    df = df.assign(ticker=df["ticker"].astype(str)).sort_values(["ticker", "date"]).reset_index(drop=True)
    # Where the close sits in the range of the day: 0 = at the low, 1 = at the high
    df["clv"] = ((df["close_adj"] - df["low_adj"]) / (df["high_adj"] - df["low_adj"])).clip(0, 1).fillna(0.5)
    df["r_cc"] = (1 + df["r_night"]) * (1 + df["r_day"]) - 1
    df["log_cc"] = np.log1p(df["r_cc"])
    g = df.groupby("ticker")
    roll = lambda col, n: g[col].rolling(n, min_periods=n // 2)
    df["clv_l1"], df["clv_l2"], df["night_l1"] = g["clv"].shift(1), g["clv"].shift(2), g["r_night"].shift(1)
    df["clv_mean5"] = roll("clv", 5).mean().droplevel(0)
    for n in [5, 20, 60, 120, 250]:
        df[f"night_mean{n}"] = roll("r_night", n).mean().droplevel(0)  # memory of the nights
    df["day_mean20"] = roll("r_day", 20).mean().droplevel(0)
    df["vol20"] = roll("r_cc", 20).std().droplevel(0)
    df["ret5"] = roll("log_cc", 5).sum().droplevel(0)
    df["range_hl"] = np.log(df["high_adj"] / df["low_adj"])
    df["log_price"] = np.log(df["close"].astype(float))

    new = [c for c in CLUES if c in df and c not in FEATURES]
    panel = panel.merge(df[["ticker", "date"] + new], on=["ticker", "date"], how="left")
    panel["r_day_rel"] = panel["r_day"] - panel.groupby("date")["r_day"].transform("mean")
    panel["dow"] = panel["next_date"].dt.dayofweek
    panel["turn_month"] = (panel["next_date"].dt.month != panel["date"].dt.month).astype(int)
    # Target: did the stock do better than the mean stock that night?
    panel["target_rel"] = panel["target"] - panel.groupby("next_date")["target"].transform("mean")
    return panel.replace([np.inf, -np.inf], np.nan)


def boosted_witness(panel: pd.DataFrame, first_test: int = 2006,
                    n_train: int = 3_000_000) -> tuple[np.ndarray, pd.Series, HistGradientBoostingClassifier]:
    """Each year, train a gradient boosting on past nights and score the nights of the year.

    It predicts whether a stock beats the mean stock of the night. Nights where the price did not move are
    left out of training, and 3 M past stock-nights are drawn at random to keep it fast. Missing clues are allowed.

    Args:
        panel: Output of add_clues.
        first_test: First test year.
        n_train: Maximum number of past stock-nights drawn for training.

    Returns:
        scores: predicted probability of beating the mean stock, one per row of panel (NaN before first_test).
        auc: AUC of each test year (nights where the price moved).
        model: the model of the last test year.
    """
    year = panel["next_date"].dt.year.to_numpy()
    X, y = panel[CLUES].to_numpy(np.float32), panel["target_rel"].gt(0).to_numpy()
    moved = panel["target"].ne(0).to_numpy()
    rng = np.random.default_rng(0)
    scores, auc = np.full(len(panel), np.nan), {}
    for test_year in range(first_test, year.max() + 1):
        train = np.flatnonzero((year < test_year) & moved)
        train = np.sort(rng.choice(train, min(n_train, len(train)), replace=False))
        test = year == test_year
        model = HistGradientBoostingClassifier(**BOOST).fit(X[train], y[train])
        scores[test] = model.predict_proba(X[test])[:, 1]
        auc[test_year] = roc_auc_score(y[test & moved], scores[test & moved])
    return scores, pd.Series(auc, name="AUC"), model


def night_auc(panel: pd.DataFrame, scores: np.ndarray) -> pd.Series:
    """AUC among the stocks of each night (nights where the price moved): one value per night.

    Args:
        panel: Output of add_clues.
        scores: Output of boosted_witness.

    Returns:
        AUC of each night, indexed by next_date.
    """
    d = panel.assign(score=scores).dropna(subset=["score"])
    d = d[d["target"].ne(0)]
    d["y"] = d["target_rel"].gt(0)
    d["rank"] = d.groupby("next_date")["score"].rank()
    g = d.groupby("next_date").agg(n1=("y", "sum"), n=("y", "size"))
    g["rank_pos"] = d[d["y"]].groupby("next_date")["rank"].sum()
    g["n0"] = g["n"] - g["n1"]
    # Mann-Whitney formula of the AUC
    return (g["rank_pos"] - g["n1"] * (g["n1"] + 1) / 2) / (g["n1"] * g["n0"])


def clue_importance(model: HistGradientBoostingClassifier, panel: pd.DataFrame, year: int = 2020,
                    repeats: int = 3) -> pd.Series:
    """Drop in AUC when each clue is shuffled, for the model trained before `year` and tested on `year`.

    Args:
        model: Gradient boosting trained before `year`.
        panel: Output of add_clues.
        year: Test year.
        repeats: Number of shuffles of each clue.

    Returns:
        Mean drop in AUC, one value per clue (index CLUES).
    """
    test = panel[panel["next_date"].dt.year.eq(year) & panel["target"].ne(0)]
    shuffled = permutation_importance(model, test[CLUES].to_numpy(np.float32), test["target_rel"].gt(0),
                                      scoring="roc_auc", n_repeats=repeats, random_state=0)
    return pd.Series(shuffled.importances_mean, index=CLUES)


def picks(panel: pd.DataFrame, scores: np.ndarray) -> dict[str, pd.DataFrame]:
    """Stock-nights chosen by each strategy over the test years.

    Args:
        panel: Output of decision_panel or add_clues.
        scores: Model scores, one per row of panel (NaN outside the test years).

    Returns:
        Dictionary {strategy: rows of panel it holds, with a score column}.
    """
    test = panel.assign(score=scores).dropna(subset=["score"])
    rank = test.groupby("next_date")[["score", "log_dollar_volume"]].rank(pct=True)
    quiet, large = test["quiet_spike"].eq(1), rank["log_dollar_volume"] > 0.8
    liquid = test[large]
    return {
        "All stocks": test,
        "Quiet spikes": test[quiet],
        "Quiet spikes, most traded fifth": test[quiet & large],
        "Model, top 10 %": test[rank["score"] > 0.9],
        "Model, top 10 % of the most traded fifth": liquid[liquid.groupby("next_date")["score"].rank(pct=True) > 0.9],
    }


def strategy_books(panel: pd.DataFrame, scores: np.ndarray) -> dict[str, pd.Series]:
    """Night return of each strategy, equal-weighted (NaN = no stock held that night).

    Args:
        panel: Output of decision_panel or add_clues.
        scores: Model scores, one per row of panel.

    Returns:
        Dictionary {strategy: mean night return of its stocks, indexed by next_date}.
    """
    chosen = picks(panel, scores)
    nights = chosen["All stocks"]["next_date"].drop_duplicates().sort_values()
    return {name: d.groupby("next_date")["target"].mean().reindex(nights) for name, d in chosen.items()}


def picked_stocks(panel: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    """Size of the stocks chosen by each strategy: small stocks cost more to trade.

    Args:
        panel: Output of decision_panel or add_clues.
        scores: Model scores, one per row of panel.

    Returns:
        One row per strategy: median number of stocks per night and median dollar volume ($M).
    """
    return pd.DataFrame({name: {
        "stocks per night": d.groupby("next_date").size().median(),
        "median dollar volume ($M)": np.exp(d["log_dollar_volume"].median()) / 1e6,
    } for name, d in picks(panel, scores).items()}).T.round(1)


def night_and_day_after(panel: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    """Mean return of the stocks of each strategy during the night, and during the next session (bp).

    Args:
        panel: Output of decision_panel or add_clues.
        scores: Model scores, one per row of panel.

    Returns:
        One row per strategy: mean night return and mean return of the next session (bp).
    """
    after = panel[["ticker", "date", "r_day"]].rename(columns={"date": "next_date", "r_day": "day_after"})
    rows = {}
    for name, d in picks(panel, scores).items():
        d = d.merge(after, on=["ticker", "next_date"], how="left")
        by_night = d.groupby("next_date")[["target", "day_after"]].mean()
        rows[name] = {"night (bp)": 1e4 * by_night["target"].mean(),
                      "next session (bp)": 1e4 * by_night["day_after"].mean()}
    return pd.DataFrame(rows).T.astype(float).round(1)


def strategy_table(books: dict[str, pd.Series], costs_bp: tuple[int, ...] = COSTS_BP) -> pd.DataFrame:
    """Mean night return, break-even cost (95 % CI) and value of $1 after costs, for each strategy.

    Args:
        books: Output of strategy_books (or net_books).
        costs_bp: Costs per round trip (bp).

    Returns:
        One row per strategy: share of nights held (%), mean night (bp), break-even cost (bp) with its
        95 % CI (low, high), and the value of $1 after each cost.
    """
    rows = {}
    for name, r in books.items():
        logs = np.log1p(r.dropna().to_numpy(float))
        draws = 1e4 * (1 - np.exp(-block_means(logs)))
        rows[name] = {
            "nights held (%)": 100 * r.notna().mean(),
            "mean night (bp)": 1e4 * r.mean(),
            "break-even (bp)": 1e4 * (1 - np.exp(-logs.mean())),
            "low": np.percentile(draws, 2.5),
            "high": np.percentile(draws, 97.5),
            **{f"$1 at {c} bp": np.exp((logs + np.log1p(-c / 1e4)).sum()) for c in costs_bp},
        }
    return pd.DataFrame(rows).T.round(2)
