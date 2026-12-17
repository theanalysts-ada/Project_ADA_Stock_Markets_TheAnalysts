"""Rebuild the Crowd chapter JSON from the project price cache.

Run `python -m scripts.export_crowd_story docs` from the root of the repository.
"""

import argparse
import json
from pathlib import Path

from src.analysis.crowd import add_news_flags, event_study, hangover_table, market_adjust
from src.config import STUDY_START_YEAR
from src.data.load import build_prices, download_data, load_prices
from src.data.metadata import load_metadata
from src.data.quality import flag_suspicious
from src.data.sample import sample_steps
from src.features.returns import add_dollar_volume, add_price_night, add_returns
from src.features.volume import abnormal_volume

FLAGS = ["out_of_sample", "open_equals_prev_close", "open_equals_close"]

def crowd_studies(prices, meta):
    """The event studies of Part V, with the same steps as the notebook.

    Args:
        prices: Flagged prices (add_returns, add_price_night, add_dollar_volume, flag_suspicious).
        meta: Metadata from load_metadata.

    Returns:
        Dictionary {name: output of event_study}.
    """
    prices["out_of_sample"] = ~list(sample_steps(prices, meta).values())[-1]
    prices = abnormal_volume(prices, threshold=3)
    prices = market_adjust(prices)
    prices = add_news_flags(prices)

    studies = {
        "all spikes": event_study(prices, drop_flags=FLAGS),
        "market-adjusted": event_study(prices, drop_flags=FLAGS, night_col="r_night_mkt", day_col="r_day_mkt"),
        "with an 8-K": event_study(prices, drop_flags=FLAGS, event_col="spike_news"),
        "quiet (no 8-K)": event_study(prices, drop_flags=FLAGS, event_col="spike_quiet"),
        "without dividends": event_study(prices, drop_flags=FLAGS, night_col="r_night_price"),
    }
    for t in [2, 5]:
        studies[f"threshold {t}"] = event_study(abnormal_volume(prices, threshold=t), drop_flags=FLAGS)
    return studies

def curve(res):
    """Mean night and day returns (%) and their 95 % CI, from day -5 to day +5.

    Args:
        res: Output of event_study.

    Returns:
        A dictionary with the days, the means and CIs of the night and the day, and the number of events.
    """
    night = res[res["return"] == "r_night"].sort_values("day")
    day = res[res["return"] == "r_day"].sort_values("day")
    return {
        "day": night["day"].tolist(),
        "night": (100 * night["mean"]).round(3).tolist(),
        "night_ci": (100 * night["ci95"]).round(3).tolist(),
        "day_mean": (100 * day["mean"]).round(3).tolist(),
        "day_ci": (100 * day["ci95"]).round(3).tolist(),
        "events": int(night.loc[night["day"] == 1, "n"].iloc[0]),
    }


def write_crowd_story(studies, end, docs):
    """Write the chart data (assets/data/crowd/exhibits.json) and the numbers of the text (_data/crowd.json).

    Args:
        studies: Output of crowd_studies.
        end: Last date of the data.
        docs: The docs/ folder of the site.
    """
    table = hangover_table(studies)

    # 1. Chart of the event study: one curve per group of spikes (for the menu)
    curves = {}
    for name in ["all spikes", "market-adjusted", "with an 8-K", "quiet (no 8-K)"]:
        curves[name] = curve(studies[name])

    # 2. Chart of day +1: extra return compared with the usual level, for each group
    excess = []
    for name in ["threshold 2", "all spikes", "threshold 5", "with an 8-K", "quiet (no 8-K)"]:
        row = table.loc[name]
        excess.append({
            "group": name,
            "night": round(float(row["night +1 excess"]), 3),
            "night_ci": round(float(row["night +1 CI ±"]), 3),
            "day": round(float(row["day +1 excess"]), 3),
            "day_ci": round(float(row["day +1 CI ±"]), 3),
            "events": int(row["events"]),
        })

    content = {"curves": curves, "excess": excess}

    # 3. Numbers quoted in the text, rounded to 2 decimals
    def two(x):
        return f"{float(x):.2f}"

    headline = {
        "start": STUDY_START_YEAR,
        "end": int(end.year),
        "events": f"{int(table.loc['all spikes', 'events']):,}",
        "night_before": two(table.loc["all spikes", "night before"]),
        "night_plus1": two(table.loc["all spikes", "night +1"]),
        "night_excess": two(table.loc["all spikes", "night +1 excess"]),
        "market_excess": two(table.loc["market-adjusted", "night +1 excess"]),
        "news_excess": two(table.loc["with an 8-K", "night +1 excess"]),
        "quiet_excess": two(table.loc["quiet (no 8-K)", "night +1 excess"]),
        "quiet_day_loss": two(-table.loc["quiet (no 8-K)", "day +1 excess"]),
        "t2_excess": two(table.loc["threshold 2", "night +1 excess"]),
        "t5_excess": two(table.loc["threshold 5", "night +1 excess"]),
        "nodiv_excess": two(table.loc["without dividends", "night +1 excess"]),
    }

    # 4. Write the two files (same as export_news_story.py)
    for path, payload in {
        docs / "assets/data/crowd/exhibits.json": content,
        docs / "_data/crowd.json": headline,
    }.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("docs", type=Path)
    args = parser.parse_args()
    download_data()
    build_prices()
    prices = flag_suspicious(add_dollar_volume(add_price_night(add_returns(load_prices()))))
    studies = crowd_studies(prices, load_metadata())
    write_crowd_story(studies, prices["date"].max(), args.docs)