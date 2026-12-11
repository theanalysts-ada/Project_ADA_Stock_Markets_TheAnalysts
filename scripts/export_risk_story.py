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


def main():
    prices = flag_suspicious(add_dollar_volume(add_price_night(add_returns(load_prices()))))
    study = study_sample(prices, tag_special_etfs(load_metadata()))
    calendar = study_night_calendar(prices, start_year=STUDY_START_YEAR)
    samples = risk_samples(study, calendar)
    summaries, contrasts = risk_type_analysis(samples)
    profiles = risk_profiles(samples)

    # Keep the interval for the paired difference separate from the two mean intervals.
    weekends = contrasts.loc[contrasts["contrast"] == "Weekend - Weekday"].set_index("portfolio")
    portfolios = {}
    for name, rows in summaries.groupby("portfolio", sort=False):
        gap = weekends.loc[name]
        closures = rows.sort_values("mean hours").rename(columns={
            "night_type": "label", "mean hours": "hours", "n nights": "count",
            "mean (bp)": "mean", "CI 95% low": "low", "CI 95% high": "high",
        })
        portfolios[name] = {
            "closures": closures.drop(columns="portfolio").round(2).to_dict("records"),
            "gap": round(gap["gap (bp)"], 2),
            "low": round(gap["CI 95% low"], 2),
            "high": round(gap["CI 95% high"], 2),
        }

    stocks = profiles.loc[profiles["portfolio"] == "Stocks, equal-weighted"].set_index("period")
    periods = stocks.loc[["Intraday", "Overnight", "Weekday", "Weekend"]]
    returns = periods[["mean (bp)", "worst 5% mean (bp)"]].rename(
        columns={"mean (bp)": "mean", "worst 5% mean (bp)": "worst"}
    ).round(2)
    docs = ROOT_DIR / "docs"
    write_json(docs / "assets/data/risk/exhibits.json", {
        "portfolios": portfolios, "returns": returns.to_dict("index"),
    })
    write_json(docs / "_data/risk.json", {
        "portfolios": list(portfolios),
        "weekday": round(stocks.at["Weekday", "mean (bp)"], 1),
        "weekend": round(stocks.at["Weekend", "mean (bp)"], 1),
        "loss": (-stocks["worst 5% mean (bp)"]).round().astype(int).to_dict(),
    })


if __name__ == "__main__":
    main()
