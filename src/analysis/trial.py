import numpy as np
import pandas as pd

from src.analysis.macro import macro_flags, place_events
from src.analysis.news import corporate_news_flags
from src.analysis.news_study import news_inputs
from src.analysis.verdict import block_means
from src.data.macro import news_release_calendar
from src.features.volume import abnormal_volume

START = "2003-01-01"  # 8-K filing times are known from 2003
SUSPECTS = ["Risk", "News", "Macro", "Crowd", "Crowd, no 8-K"]


def suspect_nights(study, calendar):
    """Stocks of the study sample with 8-K data, from 2003, and a flag for the nights of each suspect."""
    df = study.loc[study["asset_type"].eq("stock"), ["ticker", "date", "r_night", "r_day", "volume"]]
    df = abnormal_volume(df.assign(ticker=df["ticker"].astype(str)))
    # Crowd (Part V): the night right after an attention spike
    df["Crowd"] = df.groupby("ticker")["spike"].shift(1, fill_value=False)
    df = df[df["date"].ge(START)]

    # News (Part IV): an 8-K within two sessions. Stocks without 8-K data are dropped
    identity, windows, assigned = news_inputs(df["date"].max())
    flags = corporate_news_flags(df, identity, assigned, windows)
    df = df.merge(flags[["ticker", "date", "quiet_2"]], on=["ticker", "date"], how="left")
    df = df[df["quiet_2"].notna()]
    df["News"] = ~df["quiet_2"].astype(bool)
    df["Crowd, no 8-K"] = df["Crowd"] & ~df["News"]

    # Macro (Part IV): a jobs or CPI release before the open, or an FOMC decision during the session
    events = news_release_calendar(START, str(df["date"].max().date()))
    macro = macro_flags(place_events(events, windows), windows).set_index("date")["macro"]
    df["Macro"] = df["date"].map(macro).eq(True)
    # Risk (Part III): a closure longer than a weekday night (weekends and holidays)
    df["Risk"] = df["date"].map(calendar.set_index("date")["night_type"]).ne("Weekday")
    return df[["ticker", "date", "r_night", "r_day"] + SUSPECTS].dropna(subset=["r_night", "r_day"])


def lineup(df, block=21, n=1000, seed=0):
    """Part of the night return, the day return and the night - day gap of equal-weighted stocks earned by each suspect.

    Each day, the return of the portfolio is the mean return of its stocks, so it splits exactly into
    the part earned by the stocks of a suspect and the rest. A suspect is guilty if its nights earn
    a much larger share of the gap than their share of the nights. Suspects can overlap.
    """
    df = df.assign(gap=df["r_night"] - df["r_day"], weight=1 / df.groupby("date")["date"].transform("size"))
    df["No suspect"] = ~df[["Risk", "News", "Macro", "Crowd"]].any(axis=1)
    total = df.groupby("date")[["r_night", "gap"]].mean().mean() * 252 * 100
    rows = {}
    for s in ["All stock-nights"] + SUSPECTS + ["No suspect"]:
        w = df["weight"] * (df[s] if s in df else 1)
        # Return earned by the stocks of the suspect each day, in % a year
        part = 252 * 100 * (df[["r_night", "r_day", "gap"]].mul(w, axis=0)).groupby(df["date"]).sum()
        draws = block_means(part["gap"].to_numpy(), block, n, seed)
        rows[s] = {"share of the nights (%)": 100 * w.groupby(df["date"]).sum().mean(),
                   "night (% a year)": part["r_night"].mean(), "day (% a year)": part["r_day"].mean(),
                   "gap (% a year)": part["gap"].mean(),
                   "low": np.percentile(draws, 2.5), "high": np.percentile(draws, 97.5),
                   "share of the night return (%)": 100 * part["r_night"].mean() / total["r_night"],
                   "share of the gap (%)": 100 * part["gap"].mean() / total["gap"]}
    table = pd.DataFrame(rows).T
    table["gap / nights"] = table["share of the gap (%)"] / table["share of the nights (%)"]
    return table.round(2)
