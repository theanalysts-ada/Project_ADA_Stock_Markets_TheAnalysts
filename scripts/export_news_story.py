"""Rebuild the News chapter JSON from the project price and release caches.

Run `python -m scripts.export_news_story docs` from the root of the repository.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.analysis.news_study import run_news_study
from src.data.load import build_prices, download_data, load_prices
from src.data.metadata import load_metadata
from src.data.quality import flag_suspicious
from src.data.sample import study_sample
from src.features.returns import add_dollar_volume, add_price_night, add_returns


def news_type_rows(news_types: dict) -> pd.DataFrame:
    """One row per news type: size, night share, absolute reactions (bp) and overnight weight."""
    absolute = news_types["reactions"].xs("absolute", level="outcome")
    rows = news_types["profile"][["filings", "filed at night (%)"]]
    rows = rows.rename(columns={"filed at night (%)": "night_share"})
    for half in ["night", "day"]:
        reaction = absolute.xs(half, level="half")
        rows[f"abs_{half}"] = reaction["coef (bp)"]
        rows[f"abs_{half}_low"] = reaction["CI low"]
        rows[f"abs_{half}_high"] = reaction["CI high"]
    rows["overnight_ratio"] = news_types["premium"]["overnight ratio"]
    return rows.round(2).rename_axis("type").reset_index()


def write_news_story(result: dict, docs: Path) -> None:
    timing = result["timing"].rename_axis("group").reset_index().to_dict("records")
    gap_cols = [
        "gap (%)", "CI low", "CI high", "stock-days", "dates", "change (pp)",
        "coverage (%)", "change CI low", "change CI high",
    ]
    gaps = result["gaps"].loc[:, gap_cols].copy()
    float_cols = [col for col in gap_cols if col not in {"stock-days", "dates"}]
    gaps[float_cols] = gaps[float_cols].astype("float64").round(2)
    gaps = gaps.reset_index()
    gaps = gaps.groupby("overnight return", sort=False)
    corporate = result["gaps"].loc["With dividends"]
    regression = result["regressions"].loc["With dividends"]
    spy = result["spy_gaps"].loc["With dividends"]
    types = news_type_rows(result["news_types"])
    content = {
        "timing": timing,
        "gaps": {name: group.drop(columns="overnight return").to_dict("records") for name, group in gaps},
        "types": types.to_dict("records"),
        "clock": (result["timing_profile"].rename(columns={"other 8-K": "other"}).round(2)
                  .reset_index().to_dict("records")),
    }
    headline = {
        "n_8k": f"{int(result['timing'].loc['all 8-Ks', 'n']):,}",
        "covered_tickers": f"{int(result['coverage'].loc['tickers', 'covered stocks']):,}",
        "shared_tickers": f"{int(result['coverage'].loc['tickers', 'shared stocks']):,}",
        "macro_releases": f"{int(result['macro_counts'].to_numpy().sum()):,}",
        "start": result["period"][0],
        "end": result["period"][1],
        "all_outside": round(float(result["timing"].loc["all 8-Ks", "night"]), 1),
        "earnings_outside": round(float(result["timing"].loc["earnings (item 2.02)", "night"]), 1),
        "earnings_absolute": round(float(regression.loc[("|r_night|", "earnings 8-K"), "coef (bp)"]), 1),
        "earnings_signed": round(float(regression.loc[("r_night", "earnings 8-K"), "coef (bp)"]), 1),
        "all_gap": round(float(corporate.loc["All covered", "gap (%)"]), 2),
        "quiet_gap": round(float(corporate.loc["Quiet ±2", "gap (%)"]), 2),
        "combined_gap": round(float(corporate.loc["Exclude both", "gap (%)"]), 2),
        "spy_gap": round(float(spy.loc["All SPY", "gap (%)"]), 2),
        "spy_no_macro": round(float(spy.loc["Exclude macro", "gap (%)"]), 2),
        "n_types": len(types),
        "types_filings": f"{int(types['filings'].sum()):,}",
        "top_type": types.loc[types["abs_night"].idxmax(), "type"],
        "top_abs_night": round(float(types["abs_night"].max()), 1),
        "ratio_type": types.loc[types["overnight_ratio"].idxmax(), "type"],
        "ratio": round(float(types["overnight_ratio"].max()), 2),
    }
    for path, payload in {
        docs / "assets/data/news/exhibits.json": content, docs / "_data/news.json": headline,
    }.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def study_prices() -> tuple:
    """Load flagged prices with the shared notebook transformations."""
    download_data()
    build_prices()
    prices = flag_suspicious(add_dollar_volume(add_price_night(add_returns(load_prices()))))
    study = study_sample(prices, load_metadata())
    return prices, study


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("docs", type=Path)
    args = parser.parse_args()
    prices, study = study_prices()
    write_news_story(run_news_study(study, prices), args.docs)
