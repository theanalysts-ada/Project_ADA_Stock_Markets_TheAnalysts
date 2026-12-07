"""Rebuild the Crowd chapter JSON from the project price cache.

Run `python -m scripts.export_crowd_story /path/to/site-checkout/docs`.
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

# Same screens as Part V: the shared sample of Part I (as a flag), and no stale opens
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
        "All spikes": event_study(prices, drop_flags=FLAGS),
        "Market-adjusted": event_study(prices, drop_flags=FLAGS, night_col="r_night_mkt", day_col="r_day_mkt"),
        "With an 8-K": event_study(prices, drop_flags=FLAGS, event_col="spike_news"),
        "Quiet (no 8-K)": event_study(prices, drop_flags=FLAGS, event_col="spike_quiet"),
        "Without dividends": event_study(prices, drop_flags=FLAGS, night_col="r_night_price"),
    }
    for t in [2, 5]:
        studies[f"Threshold {t}"] = event_study(abnormal_volume(prices, threshold=t), drop_flags=FLAGS)
    return studies


def curve(res):
    """Mean night and day returns (%) and their clustered 95 % CI, from day -5 to day +5."""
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
    """Write the chart data (assets/data/crowd/exhibits.json) and the numbers of the text (_data/crowd.json)."""
    table = hangover_table(studies)

    # Exhibit J: day +1 compared with the usual level, for each kind of spike
    groups = ["Threshold 2", "All spikes", "Threshold 5", "With an 8-K", "Quiet (no 8-K)"]
    excess = []
    for name in groups:
        row = table.loc[name]
        excess.append({
            "group": name,
            "night": round(float(row["night +1 excess"]), 3),
            "night_ci": round(float(row["night +1 CI ±"]), 3),
            "day": round(float(row["day +1 excess"]), 3),
            "day_ci": round(float(row["day +1 CI ±"]), 3),
            "events": int(row["events"]),
        })

    content = {
        "curves": {name: curve(studies[name]) for name in ["All spikes", "Market-adjusted", "With an 8-K", "Quiet (no 8-K)"]},
        "excess": excess,
    }

    def two(x):
        return round(float(x), 2)

    headline = {
        "start": STUDY_START_YEAR,
        "end": int(end.year),
        "events": f"{int(table.loc['All spikes', 'events']):,}",
        "night_before": two(table.loc["All spikes", "night before"]),
        "night_plus1": two(table.loc["All spikes", "night +1"]),
        "night_excess": two(table.loc["All spikes", "night +1 excess"]),
        "market_excess": two(table.loc["Market-adjusted", "night +1 excess"]),
        "news_excess": two(table.loc["With an 8-K", "night +1 excess"]),
        "quiet_excess": two(table.loc["Quiet (no 8-K)", "night +1 excess"]),
        "quiet_day_loss": two(-table.loc["Quiet (no 8-K)", "day +1 excess"]),
        "t2_excess": two(table.loc["Threshold 2", "night +1 excess"]),
        "t5_excess": two(table.loc["Threshold 5", "night +1 excess"]),
        "nodiv_excess": two(table.loc["Without dividends", "night +1 excess"]),
    }

    for path, payload in {
        docs / "assets/data/crowd/exhibits.json": content, docs / "_data/crowd.json": headline,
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
