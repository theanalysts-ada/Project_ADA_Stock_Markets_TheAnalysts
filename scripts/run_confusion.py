"""Compute the results of Part VI and save them in external/confusion/ (about 2 minutes per pair).

Usage, one pair per process to keep the memory low:
    python -m scripts.run_confusion pair 0      # pair number 0 of PAIRS (0 to 5), saved in external/confusion/pairs/
    python -m scripts.run_confusion combine     # scores.csv, pair_table.csv and events.csv, read by the notebook
"""

import pickle
import shutil
import sys

import pandas as pd

from src.analysis.confusion_pooled import PAIRS, pair_test, results_to_table, stock_sizes
from src.analysis.news_study import news_inputs
from src.config import ROOT_DIR

OUT_DIR = ROOT_DIR / "external" / "confusion"
PAIR_DIR = OUT_DIR / "pairs"


def run_pair(index):
    """Run the test of one pair (0 to 5) and save the result in PAIR_DIR."""
    buzz, receiver = PAIRS[index]
    result = pair_test(buzz, receiver, stock_sizes(), news_inputs(pd.Timestamp("2020-04-01")))
    PAIR_DIR.mkdir(parents=True, exist_ok=True)
    with open(PAIR_DIR / f"{buzz}_{receiver}.pkl", "wb") as handle:
        pickle.dump(result, handle)
    print("done", buzz, receiver, flush=True)


def pair_row(r):
    """One row of the pair table: sizes (millions of dollars a day), events, and 8-K data of B (%)."""
    return {
        "A": r["buzz"], "B": r["receiver"],
        "A $/day (M)": round(r["dollar_buzz"] / 1e6, 2), "B $/day (M)": round(r["dollar_receiver"] / 1e6, 3),
        "events": r["real"]["n_events"], "events day+1": r["real"]["n_night"],
        "B 8-K nearby (%)": round(100 * r["own_news_share"], 1), "8-K coverage (%)": round(100 * r["news_coverage"], 1),
    }


def combine():
    """Gather the six pair results into scores.csv, pair_table.csv and events.csv."""
    results = []
    for buzz, receiver in PAIRS:
        with open(PAIR_DIR / f"{buzz}_{receiver}.pkl", "rb") as handle:
            results.append(pickle.load(handle))
    results_to_table(results).to_csv(OUT_DIR / "scores.csv", index=False)
    pd.DataFrame([pair_row(r) for r in results]).to_csv(OUT_DIR / "pair_table.csv", index=False)
    events = [r["events"].assign(A=r["buzz"], B=r["receiver"]) for r in results]
    pd.concat(events, ignore_index=True).to_csv(OUT_DIR / "events.csv", index=False)
    shutil.rmtree(PAIR_DIR)


if __name__ == "__main__":
    if sys.argv[1] == "pair":
        run_pair(int(sys.argv[2]))
    else:
        combine()
