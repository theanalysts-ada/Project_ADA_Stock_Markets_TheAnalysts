"""Export the Part VII results used by the data story website (docs/), with the same steps as the notebook.

Writes:
- docs/assets/data/verdict/verdict.json: the data of the verdict charts and of the witness game;
- docs/_data/verdict.json: the numbers quoted in the text;
- the two files of the price tag chapter (scripts/export_costs_story.py).

Usage, from the repository root (about 20 minutes):
    python -m scripts.export_verdict_story docs
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from scripts.export_costs_story import costs_studies, write_costs_story
from src.analysis.crime import make_books, study_portfolios
from src.analysis.trial import lineup, suspect_nights
from src.analysis.verdict import VERDICT_BOOKS, block_means, break_even_costs, gap_before_after
from src.analysis.witness import (CLUES, add_clues, boosted_witness, decision_inputs, decision_panel,
                                  night_and_day_after, night_auc, strategy_books, strategy_table, walk_forward)
from src.config import STUDY_START_YEAR
from src.data.load import load_prices
from src.data.metadata import load_metadata, tag_special_etfs
from src.data.quality import flag_suspicious
from src.data.sample import study_sample
from src.features.calendar import study_night_calendar
from src.features.returns import add_dollar_volume, add_price_night, add_returns

# Site labels
BOOKS = {"SPY": "SPY", "Stocks, dollar-volume": "Stocks, weighted by traded value",
         "ETFs, dollar-volume": "ETFs, weighted by traded value", "Stocks, equal-weighted": "Stocks, equal-weighted"}
CLUE_NAMES = {
    "clv": "Where it closed in the day's range", "r_day": "Return of the day", "r_night": "Last night",
    "night_l1": "The night before", "night_mean5": "Mean night, last week", "night_mean20": "Mean night, last month",
    "night_mean60": "Mean night, last 3 months", "night_mean120": "Mean night, last 6 months",
    "night_mean250": "Mean night, last year", "range_hl": "High–low range of the day",
    "log_dollar_volume": "Dollars traded", "log_abn_volume": "Abnormal volume", "vol20": "Volatility, last month",
    "r_day_rel": "Day compared with other stocks", "ret5": "Return of the last week", "day_mean20": "Mean day, last month",
    "log_price": "Price", "clv_mean5": "Closing position, last week", "clv_l1": "Closing position, day before",
}
TOP_LARGE = "Model, top 10 % of the most traded fifth"


def r(x, digits=1):
    return round(float(x), digits)


def wealth(book):
    """What the cost slider needs: value of $1 overnight without costs, number of nights, buy-and-hold."""
    logs = np.log1p(book.dropna().astype(float).to_numpy())
    return {"night": r(np.exp(logs.sum()), 4), "nights": len(logs)}


def game_pairs(panel, scores, names, n=40, seed=0):
    """Random pairs of large stocks on random nights: one beat the mean stock that night, the other did not."""
    d = panel.assign(score=scores).dropna(subset=["score"])
    d = d[d["target"].ne(0) & (d.groupby("next_date")["log_dollar_volume"].rank(ascending=False) <= 100)]
    rng = np.random.default_rng(seed)
    pairs = []
    for night in rng.choice(d["next_date"].unique(), n, replace=False):
        tonight = d[d["next_date"] == night]
        up, down = tonight[tonight["target_rel"] > 0], tonight[tonight["target_rel"] < 0]
        if up.empty or down.empty:
            continue
        pair = [up.sample(1, random_state=int(rng.integers(1_000_000_000))).iloc[0], down.sample(1, random_state=int(rng.integers(1_000_000_000))).iloc[0]]
        rng.shuffle(pair)
        pairs.append({
            "date": pair[0]["date"].strftime("%Y-%m-%d"),
            "stocks": [{
                "ticker": s["ticker"], "name": names.get(s["ticker"], s["ticker"]),
                "close": r(100 * s["clv"], 0), "day": r(100 * s["r_day"], 2),
                "nights": r(1e4 * s["night_mean20"], 1), "night": r(100 * s["target"], 2),
                "score": r(s["score"], 4),
            } for s in pair],
        })
    return pairs


def main(docs: Path) -> None:
    prices = flag_suspicious(add_dollar_volume(add_price_night(add_returns(load_prices()))))
    meta = tag_special_etfs(load_metadata())
    study = study_sample(prices, meta)
    books = make_books(study, study_portfolios(study))
    calendar = study_night_calendar(prices, start_year=STUDY_START_YEAR)
    names = meta.set_index("ticker")["security_name"].str.split(" Common| - |,").str[0].str.strip().to_dict()

    # VII.1 The line-up
    suspects = lineup(suspect_nights(study, calendar))

    # VII.2 Before and after 2009
    stopped = gap_before_after({name: books[name] for name in BOOKS})

    # VII.3a Trading every night
    every_night = break_even_costs({name: books[name] for name in VERDICT_BOOKS})

    # VII.3b The two witnesses
    panel = decision_panel(prices, *decision_inputs(prices))
    _, _, auc_logit = walk_forward(panel)
    panel = add_clues(panel, prices)
    scores, auc_boost, model = boosted_witness(panel)
    nights = night_auc(panel, scores)
    low, high = np.percentile(block_means(nights.to_numpy()), [2.5, 97.5])
    test = panel[panel["next_date"].dt.year.eq(2020) & panel["target"].ne(0)]
    shuffled = permutation_importance(model, test[CLUES].to_numpy(np.float32), test["target_rel"].gt(0),
                                      scoring="roc_auc", n_repeats=3, random_state=0)
    importance = pd.Series(shuffled.importances_mean, index=CLUES).sort_values(ascending=False).head(8)

    # VII.3c Choosing the nights
    books_3c = strategy_books(panel, scores)
    table = strategy_table(books_3c)
    after = night_and_day_after(panel, scores)
    top = books_3c[TOP_LARGE]
    periods = strategy_table({f"{a}–{b}": top.loc[str(a):str(b)] for a, b in [(2006, 2010), (2011, 2015), (2016, 2020)]},
                             costs_bp=())

    # VII.3d The price tag (chapter of the costs)
    gross, net, spreads = costs_studies(prices, panel, scores)
    write_costs_story(gross, net, spreads, docs)

    charts = {
        "lineup": [{"suspect": name, "nights": r(row["share of the nights (%)"]),
                    "night_return": r(row["share of the night return (%)"]), "gap": r(row["share of the gap (%)"]),
                    "earned": r(row["gap (% a year)"], 2), "low": r(row["low"], 2), "high": r(row["high"], 2),
                    "ratio": r(row["gap / nights"], 2)}
                   for name, row in suspects.drop("All stock-nights").iterrows()],
        "stopped": [{"book": label, "before": r(stopped.loc[name, "before"]), "after": r(stopped.loc[name, "after"]),
                     "change": r(stopped.loc[name, "change"]), "low": r(stopped.loc[name, "change low"]),
                     "high": r(stopped.loc[name, "change high"])} for name, label in BOOKS.items()],
        "wealth": {
            "SPY": {**wealth(books["SPY"]["r_night"]), "buy_hold": r(every_night.loc["SPY", "$1 buy-and-hold"], 2)},
            "Stocks": {**wealth(books["Stocks, equal-weighted"]["r_night"]),
                       "buy_hold": r(every_night.loc["Stocks, equal-weighted", "$1 buy-and-hold"], 2)},
            "Witness": wealth(top),
        },
        "auc": {"years": [int(y) for y in auc_boost.index], "logit": [r(a, 3) for a in auc_logit],
                "boost": [r(a, 3) for a in auc_boost]},
        "importance": [{"clue": CLUE_NAMES.get(c, c), "drop": r(v, 4)} for c, v in importance.items()],
        "night_after": [{"strategy": label, "night": r(after.loc[name, "night (bp)"]),
                         "after": r(after.loc[name, "next session (bp)"])}
                        for name, label in [("All stocks", "Every stock"), ("Model, top 10 %", "Witness's top 10 %"),
                                            (TOP_LARGE, "Witness's top 10 %, large stocks")]],
        "periods": [{"period": p, "be": r(row["break-even (bp)"]), "low": r(row["low"]), "high": r(row["high"])}
                    for p, row in periods.iterrows()],
        "pairs": game_pairs(panel, scores, names),
    }
    numbers = {
        "crowd_nights": f"{suspects.loc['Crowd', 'share of the nights (%)']:.0f}",
        "crowd_gap": f"{suspects.loc['Crowd', 'share of the gap (%)']:.0f}",
        "crowd_ratio": f"{suspects.loc['Crowd', 'gap / nights']:.0f}",
        "quiet_nights": f"{suspects.loc['Crowd, no 8-K', 'share of the nights (%)']:.0f}",
        "quiet_gap": f"{suspects.loc['Crowd, no 8-K', 'share of the gap (%)']:.0f}",
        "news_nights": f"{suspects.loc['News', 'share of the nights (%)']:.0f}",
        "news_gap": f"{suspects.loc['News', 'share of the gap (%)']:.0f}",
        "risk_nights": f"{suspects.loc['Risk', 'share of the nights (%)']:.0f}",
        "risk_night_return": f"{suspects.loc['Risk', 'share of the night return (%)']:.0f}",
        "risk_gap": f"{suspects.loc['Risk', 'share of the gap (%)']:.0f}",
        "none_nights": f"{suspects.loc['No suspect', 'share of the nights (%)']:.0f}",
        "none_gap": f"{suspects.loc['No suspect', 'share of the gap (%)']:.0f}",
        "spy_before": f"{stopped.loc['SPY', 'before']:.1f}", "spy_after": f"{stopped.loc['SPY', 'after']:.1f}",
        "ew_before": f"{stopped.loc['Stocks, equal-weighted', 'before']:.1f}",
        "ew_after": f"{stopped.loc['Stocks, equal-weighted', 'after']:.1f}",
        "spy_be": f"{every_night.loc['SPY', 'to $1 (bp)']:.1f}",
        "spy_be_low": f"{every_night.loc['SPY', 'to $1 low']:.1f}",
        "spy_be_high": f"{every_night.loc['SPY', 'to $1 high']:.1f}",
        "auc_logit": f"{auc_logit.mean():.3f}", "auc_boost": f"{auc_boost.mean():.3f}",
        "auc_night": f"{nights.mean():.3f}", "auc_low": f"{low:.3f}", "auc_high": f"{high:.3f}",
        "auc_right": f"{100 * nights.mean():.1f}", "nights_above": f"{100 * (nights > 0.5).mean():.0f}",
        "n_nights": f"{len(nights):,}", "n_rows": f"{len(panel) / 1e6:.1f}",
        "large_night": f"{table.loc[TOP_LARGE, 'mean night (bp)']:.1f}",
        "large_be": f"{table.loc[TOP_LARGE, 'break-even (bp)']:.1f}",
        "large_low": f"{table.loc[TOP_LARGE, 'low']:.1f}", "large_high": f"{table.loc[TOP_LARGE, 'high']:.1f}",
        "large_after": f"{after.loc[TOP_LARGE, 'next session (bp)']:.1f}",
        "all_be": f"{table.loc['All stocks', 'break-even (bp)']:.1f}",
    }
    for path, payload in {docs / "assets/data/verdict/verdict.json": charts, docs / "_data/verdict.json": numbers}.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
        print(path, f"{path.stat().st_size / 1024:.0f} kB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("docs", type=Path)
    main(parser.parse_args().docs)
