import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.analysis.macro import macro_flags, place_events
from src.analysis.news_study import news_inputs
from src.analysis.verdict import COSTS_BP, block_means
from src.data.macro import news_release_calendar
from src.data.sample import foreign_stocks
from src.features.volume import abnormal_volume

START = "2003-01-01"  # 8-K filing times are known from 2003
FEATURES = ["r_night", "r_day", "log_abn_volume", "spike", "covered", "news_recent", "quiet_spike",
            "night_hours", "macro", "log_dollar_volume"]


def decision_inputs(prices):
    """Sessions, 8-K sessions by ticker and macro flags, from the files of Part IV."""
    identity, windows, assigned = news_inputs(prices["date"].max())
    verified = identity.loc[identity["status"] == "verified", ["ticker", "cik", "first_filing"]]
    filings = assigned.loc[assigned["form"] == "8-K", ["cik", "i"]].merge(verified, on="cik")
    events = news_release_calendar(START, str(prices["date"].max().date()))
    macro = macro_flags(place_events(events, windows), windows)
    return windows, filings, verified, macro


def decision_panel(prices, windows, filings, verified, macro):
    """One row per stock and night: what is known at the close (16:00), and the return of the night."""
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


def walk_forward(panel, first_test=2006):
    """Each year, train a logistic regression on all past years and score the nights of the year."""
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


def picks(panel, scores):
    """Stock-nights chosen by each strategy over the test years."""
    test = panel.assign(score=scores).dropna(subset=["score"])
    rank = test.groupby("next_date")[["score", "log_dollar_volume"]].rank(pct=True)
    quiet = test["quiet_spike"].eq(1)
    return {
        "All stocks": test,
        "Quiet spikes": test[quiet],
        "Quiet spikes, most traded fifth": test[quiet & (rank["log_dollar_volume"] > 0.8)],
        "Model, top 10 %": test[rank["score"] > 0.9],
    }


def strategy_books(panel, scores):
    """Night return of each strategy, equal-weighted (NaN = no stock held that night)."""
    chosen = picks(panel, scores)
    nights = chosen["All stocks"]["next_date"].drop_duplicates().sort_values()
    return {name: d.groupby("next_date")["target"].mean().reindex(nights) for name, d in chosen.items()}


def picked_stocks(panel, scores):
    """Size of the stocks chosen by each strategy: small stocks cost more to trade."""
    return pd.DataFrame({name: {
        "stocks per night": d.groupby("next_date").size().median(),
        "median dollar volume ($M)": np.exp(d["log_dollar_volume"].median()) / 1e6,
    } for name, d in picks(panel, scores).items()}).T.round(1)


def strategy_table(books, costs_bp=COSTS_BP):
    """Mean night return, break-even cost (95 % CI) and value of $1 after costs, for each strategy."""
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
