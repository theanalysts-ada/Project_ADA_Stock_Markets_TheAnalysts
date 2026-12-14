"""Export the Part III exhibits with python -m scripts.export_risk_story."""
from scripts.export_story_data import write_json
from src.analysis.risk import risk_profiles, risk_samples, risk_type_analysis
from src.config import ROOT_DIR, STUDY_START_YEAR
from src.data.load import load_prices
from src.data.metadata import load_metadata, tag_special_etfs
from src.data.quality import flag_suspicious
from src.data.sample import study_sample
from src.features.calendar import study_night_calendar
from src.features.returns import add_dollar_volume, add_price_night, add_returns


def _closure_exhibit(summaries, contrasts):
    """Combine closure means with the paired weekend gap for each portfolio."""
    weekends = contrasts.loc[contrasts["contrast"] == "Weekend - Weekday"].set_index("portfolio")
    portfolios = {}
    for name, rows in summaries.groupby("portfolio", sort=False):
        gap = weekends.loc[name]
        closures = rows.sort_values("mean hours").rename(columns={
            "night_type": "label", "mean hours": "hours", "n nights": "count",
            "mean (bp)": "mean", "CI 95% low": "low", "CI 95% high": "high",
        })
        # Scale the observed weeknight mean by elapsed hours before rounding.
        by_type = closures.set_index("label")
        weekday = by_type.loc["Weekday"]
        hourly_rate = weekday["mean"] / weekday["hours"]
        portfolios[name] = {
            "weekend_if_hourly": round(hourly_rate * by_type.at["Weekend", "hours"], 2),
            "closures": closures.drop(columns="portfolio").round(2).to_dict("records"),
            "gap": round(gap["gap (bp)"], 2),
            "low": round(gap["CI 95% low"], 2),
            "high": round(gap["CI 95% high"], 2),
        }
    return portfolios


def _risk_exhibit(stocks):
    """Keep the chart order and units used in the equal-weighted stock comparison."""
    periods = stocks.loc[["Intraday", "Overnight", "Weekday", "Weekend"]]
    returns = periods[["mean (bp)", "worst 5% mean (bp)"]].rename(
        columns={"mean (bp)": "mean", "worst 5% mean (bp)": "worst"}
    )
    return returns.round(2).to_dict("index")


def main():
    """Build the two exhibits and the figures quoted in the Risk chapter."""
    prices = add_returns(load_prices())
    prices = add_dollar_volume(add_price_night(prices))
    prices = flag_suspicious(prices)
    study = study_sample(prices, tag_special_etfs(load_metadata()))
    calendar = study_night_calendar(prices, start_year=STUDY_START_YEAR)
    samples = risk_samples(study, calendar)

    summaries, contrasts = risk_type_analysis(samples)
    portfolios = _closure_exhibit(summaries, contrasts)
    profiles = risk_profiles(samples)
    stocks = profiles.loc[profiles["portfolio"] == "Stocks, equal-weighted"].set_index("period")

    docs = ROOT_DIR / "docs"
    write_json(docs / "assets/data/risk/exhibits.json", {
        "portfolios": portfolios,
        "returns": _risk_exhibit(stocks),
    })
    write_json(docs / "_data/risk.json", {
        "portfolios": list(portfolios),
        "weekday": round(stocks.at["Weekday", "mean (bp)"], 1),
        "weekend": round(stocks.at["Weekend", "mean (bp)"], 1),
        "loss": (-stocks["worst 5% mean (bp)"]).round().astype(int).to_dict(),
    })


if __name__ == "__main__":
    main()
