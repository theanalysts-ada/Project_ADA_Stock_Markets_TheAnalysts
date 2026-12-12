"""All the models tried for the witness of Part VII (VII.3b), with the same walk-forward as the notebook.

Run `python -m scripts.witness_search` (about 3 hours). The table is printed and saved in data/witness_search.csv.
The notebook keeps model J (boosted_witness).
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.analysis.witness import (CLUES, FEATURES, add_clues, decision_inputs, decision_panel, night_auc,
                                  strategy_books, strategy_table)
from src.data.load import load_prices
from src.data.quality import flag_suspicious
from src.features.returns import add_dollar_volume, add_price_night, add_returns

D_CLUES = [c for c in CLUES if c not in ["clv_l1", "clv_l2", "clv_mean5", "night_l1", "night_mean5",
                                          "night_mean120", "night_mean250"]]  # model D: no recent history
CLOSE = ["r_day", "r_day_rel", "clv", "ret5", "range_hl", "day_mean20"]  # what the last prices of the day say
FLAGS = ["spike", "covered", "news_recent", "quiet_spike", "night_hours", "macro", "dow", "turn_month"]
RANKED = [c + "_rank" for c in CLUES if c not in FLAGS] + FLAGS


def logit():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=300))


def boosting(trees=300):
    return HistGradientBoostingClassifier(max_iter=trees, learning_rate=0.05, max_leaf_nodes=63,
                                          min_samples_leaf=2000, l2_regularization=1.0, random_state=0)


def walk(panel, features, target, model, rows=None, n_train=3_000_000):
    """Each year from 2006, train on past nights where the price moved (n_train drawn) and score the year."""
    rows = np.ones(len(panel), bool) if rows is None else rows
    year = panel["next_date"].dt.year.to_numpy()
    X, y = panel[features].to_numpy(np.float32), panel[target].gt(0).to_numpy()
    moved = panel["target"].ne(0).to_numpy()
    rng = np.random.default_rng(0)
    scores = np.full(len(panel), np.nan)
    for test_year in range(2006, year.max() + 1):
        train = np.flatnonzero(rows & moved & (year < test_year))
        train = np.sort(rng.choice(train, min(n_train, len(train)), replace=False))
        test = rows & (year == test_year)
        scores[test] = model().fit(X[train], y[train]).predict_proba(X[test])[:, 1]
    return scores


def summary(panel, scores, target):
    """AUC, years above 0.5, mean AUC per night and break-even cost of the top 10 % of the most traded fifth."""
    ok = ~np.isnan(scores) & panel["target"].ne(0).to_numpy()
    y, year = panel[target].gt(0).to_numpy(), panel["next_date"].dt.year.to_numpy()
    by_year = pd.Series({yr: roc_auc_score(y[ok & (year == yr)], scores[ok & (year == yr)]) for yr in range(2006, 2021)})
    table = strategy_table(strategy_books(panel, scores), costs_bp=())
    top = table.loc["Model, top 10 % of the most traded fifth"]
    return {"AUC": roc_auc_score(y[ok], scores[ok]), "years > 0.5": int((by_year > 0.5).sum()),
            "AUC per night": night_auc(panel, scores).mean(),
            "break-even, top of most traded (bp)": top["break-even (bp)"], "low": top["low"], "high": top["high"]}


prices = flag_suspicious(add_dollar_volume(add_price_night(add_returns(load_prices()))))
panel = add_clues(decision_panel(prices, *decision_inputs(prices)), prices)
del prices
panel[CLUES + ["target_rel"]] = panel[CLUES + ["target_rel"]].astype("float32")  # half the memory
# Each clue as its rank among the stocks of the night (0 to 1)
ranks = panel.groupby("date")[[c for c in CLUES if c not in FLAGS]].rank(pct=True).add_suffix("_rank")
panel = pd.concat([panel, ranks.astype("float32")], axis=1)
liquid = (panel.groupby("next_date")["log_dollar_volume"].rank(pct=True) > 0.8).to_numpy()

MODELS = {
    "A. Logistic, old clues, night > 0": (FEATURES, "target", logit, {}),
    "B. Logistic, old clues, beats the mean stock": (FEATURES, "target_rel", logit, {}),
    "C. Logistic, + new clues": (D_CLUES, "target_rel", logit, {}),
    "D. Gradient boosting, + new clues": (D_CLUES, "target_rel", boosting, {}),
    "D'. D trained on the most traded fifth only": (D_CLUES, "target_rel", boosting, {"rows": liquid}),
    "J. D + recent history (kept)": (CLUES, "target_rel", boosting, {}),
    "K. J with clues as ranks": (RANKED, "target_rel", boosting, {}),
    "L. J with clues and ranks": (RANKED + [c for c in CLUES if c not in FLAGS], "target_rel", boosting, {}),
    "M. J with 6 M rows and 600 trees": (CLUES, "target_rel", lambda: boosting(600), {"n_train": 6_000_000}),
    "Control: memory of the nights only": (["night_mean20", "night_mean60"], "target_rel", logit, {}),
    "Control: the close of the day only": (CLOSE, "target_rel", logit, {}),
    "Control: everything but the close": ([c for c in D_CLUES if c not in CLOSE], "target_rel", logit, {}),
}
results, scores = {}, {}
for name, (features, target, model, options) in MODELS.items():
    scores[name] = walk(panel, features, target, model, **options)
    results[name] = summary(panel, scores[name], target)
    print(name, results[name], flush=True)

# Mean of the logistic regression C and the boosting J (as ranks within each night)
night_rank = lambda s: pd.Series(s).groupby(panel["date"]).rank(pct=True).to_numpy()
mix = (night_rank(scores["C. Logistic, + new clues"]) + night_rank(scores["J. D + recent history (kept)"])) / 2
results["Mean of C and J"] = summary(panel, mix, "target_rel")

table = pd.DataFrame(results).T.round(3)
print(table.to_string())
table.to_csv("data/witness_search.csv")
