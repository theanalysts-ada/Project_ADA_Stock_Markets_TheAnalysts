"""Rebuild the Experiment chapter JSON from the saved results of Part VI (external/confusion/).

Run `python -m scripts.export_experiment_story docs`. No price data is needed: the heavy part was
done by scripts/run_confusion.py.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.confusion_pooled import empirical_p, load_results, pooled_test
from src.config import ROOT_DIR

RESULT_DIR = ROOT_DIR / "external" / "confusion"
BINS = 50  # bins of the histogram of the pooled placebo scores


def minus(value, digits=2):
    """Format a number for the text, with a real minus sign."""
    return f"{value:.{digits}f}".replace("-", "−")


def chart_row(label, score, null, p, events):
    """One line of the pair chart: observed score, spread of the placebo scores and p-value (points)."""
    p5, p25, p75, p95 = np.percentile(100 * np.asarray(null), [5, 25, 75, 95])
    return {"label": label, "score": round(100 * score, 3), "p5": round(float(p5), 3), "p25": round(float(p25), 3),
            "p75": round(float(p75), 3), "p95": round(float(p95), 3), "p": round(p, 3), "events": int(events)}


def histogram(test):
    """Histogram of the pooled placebo scores, with the lines drawn on it."""
    draws = 100 * test["draws"]
    counts, edges = np.histogram(draws, bins=BINS)
    return {
        "left": [round(float(x), 4) for x in edges[:-1]], "width": round(float(edges[1] - edges[0]), 4),
        "count": [int(c) for c in counts],
        "threshold": round(float(np.percentile(draws, 95)), 3),  # a pooled score above it is significant at 5 %
        "observed": round(100 * test["score"], 3), "detect": round(100 * test["min_detectable"], 3),
    }


def write_experiment_story(docs):
    """Write the chart data (assets/data/experiment/exhibits.json) and the numbers of the text
    (_data/experiment.json)."""
    primary = load_results(pd.read_csv(RESULT_DIR / "scores.csv"))
    night = pooled_test(primary, "score", keep_draws=True)
    volume = pooled_test(primary, "volume_score")
    without_ford = pooled_test(primary[1:], "score")
    ford = primary[0]["real"]

    pairs = [chart_row(f"{r['buzz']} / {r['receiver']}", r["real"]["score"], r["placebos"]["score"].dropna(),
                       empirical_p(r["real"]["score"], r["placebos"]["score"]), r["real"]["n_night"]) for r in primary]
    pooled = chart_row("All six pooled", night["score"], night["draws"], night["p"], night["n_events"])
    content = {"pairs": pairs + [pooled], "hist": histogram(night)}
    headline = {
        "events": int(night["n_events"]),
        "pooled_score": minus(100 * night["score"]),
        "pooled_p": f"{night['p']:.2f}",
        "without_ford": minus(100 * without_ford["score"]),
        "ford_score": minus(100 * ford["score"]),
        "volume_pct": f"{100 * (np.exp(volume['score']) - 1):.0f}",
        "volume_placebo_pct": f"{100 * (np.exp(volume['placebo_mean']) - 1):.0f}",
        "volume_p": f"{volume['p']:.2f}",
        "min_detectable": f"{100 * night['min_detectable']:.2f}",
    }

    for path, payload in {
        docs / "assets/data/experiment/exhibits.json": content, docs / "_data/experiment.json": headline,
    }.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("docs", type=Path)
    args = parser.parse_args()
    write_experiment_story(args.docs)
