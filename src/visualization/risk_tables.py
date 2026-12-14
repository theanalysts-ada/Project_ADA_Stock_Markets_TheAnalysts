import pandas as pd

from src.analysis.risk import MAIN_SPEC
from src.features.calendar import night_calendar_summary


# Figure sizes, fonts, offsets and rounding below are display choices only.
def calendar_table(calendar: pd.DataFrame) -> pd.DataFrame:
    """Show counts and mean elapsed hours by closure type."""
    table = night_calendar_summary(calendar)[["nights", "mean_hours"]]
    return table.sort_values("mean_hours").rename(columns={"mean_hours": "mean hours"})


def _interval_text(low: pd.Series, high: pd.Series, digits: int = 2) -> pd.Series:
    """Format interval bounds for display."""
    return "[" + low.round(digits).astype(str) + ", " + high.round(digits).astype(str) + "]"


def closure_table(summaries: pd.DataFrame, contrasts: pd.DataFrame) -> pd.DataFrame:
    """Show closure means and paired bootstrap differences from weekday nights."""
    table = summaries[["portfolio", "night_type", "n nights", "mean (bp)"]].copy()
    table["contrast"] = table["night_type"].astype(str) + " - Weekday"
    table = table.merge(contrasts, on=["portfolio", "contrast"], how="left", validate="one_to_one")
    table["95% CI for gap"] = _interval_text(table["CI 95% low"], table["CI 95% high"])
    weekday = table["night_type"].eq("Weekday")
    table.loc[weekday, "95% CI for gap"] = "Reference"
    table.loc[weekday, "gap (bp)"] = 0.0
    columns = ["n nights", "mean (bp)", "gap (bp)", "95% CI for gap"]
    return table.set_index(["portfolio", "night_type"])[columns].round(2)


def robustness_table(results: pd.DataFrame, filters: pd.DataFrame) -> pd.DataFrame:
    """Display full-period slopes and 95% intervals, one column per portfolio."""
    alternatives = filters.copy()
    alternatives["specification"] = alternatives["filter"].replace({
        "stale": "Stale-open filter", "light": "Light filter",
    })
    shown = pd.concat([results, alternatives], ignore_index=True)
    shown["slope [95% CI]"] = (
        shown["beta (bp/hour)"].round(3).astype(str) + " "
        + _interval_text(shown["CI 95% low"], shown["CI 95% high"], digits=3)
    )
    order = [MAIN_SPEC, "5-session blocks", "63-session blocks", "Include exceptional full-day closures",
             "Stale-open filter", "Light filter"]
    table = shown.pivot(index="specification", columns="portfolio", values="slope [95% CI]")
    return table.reindex(index=order, columns=results["portfolio"].unique())


def stock_portfolios(table: pd.DataFrame) -> pd.DataFrame:
    """Select the two stock portfolios for the risk section's tables and figure."""
    return table.loc[table["portfolio"].str.startswith("Stocks")]


def risk_profile_table(profiles: pd.DataFrame, comparison: str) -> pd.DataFrame:
    """Show risk and return per observed holding period."""
    table = profiles.loc[profiles["comparison"] == comparison].drop(columns="comparison")
    return table.set_index(["portfolio", "period"]).round(3)


def holiday_table(holidays: pd.DataFrame) -> pd.DataFrame:
    """Show equal-duration holiday contrasts, retaining counts for both groups."""
    table = holidays.copy()
    table["95% CI for gap"] = _interval_text(table["CI 95% low"], table["CI 95% high"])
    table.loc[table["group"] == "Other regular nights", "95% CI for gap"] = "Reference"
    columns = ["portfolio", "group", "n nights", "mean (bp)", "gap (bp)", "95% CI for gap"]
    return table[columns].set_index(["portfolio", "group"]).round(2)
