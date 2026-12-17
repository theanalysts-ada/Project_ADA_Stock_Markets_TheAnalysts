import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

from src.config import ROOT_DIR

MACRO_DIR = ROOT_DIR / "external" / "macro"
FRED_URL = "https://api.stlouisfed.org/fred/"
# CPI release dates on FRED include seasonal revisions, so we use the unadjusted series.
# FRED identifiers for employment release dates and CPI vintage dates.
FRED_QUERIES = {"jobs report": "release/dates?release_id=50", "CPI": "series/vintagedates?series_id=CPIAUCNS"}


def download_text(url: str) -> str:
    """Download a web page as text.

    Args:
        url: Address of the page.

    Returns:
        The page content, decoded as UTF-8.
    """
    request = Request(url, headers={"User-Agent": "EPFL ADA student project"})
    # 60 seconds bounds the wait for each remote page or API response.
    with urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8", errors="ignore")


def bls_release_dates(start: str, end: str, out_dir: Path = MACRO_DIR) -> pd.DataFrame:
    """Jobs report and CPI release dates from the FRED API, released at 8:30 New York time.

    We keep the first date of each month, as FRED also lists later corrections.
    The dates are saved in the repository; a FRED_API_KEY is only needed to download them again.

    Args:
        start: First date, "YYYY-MM-DD".
        end: Last date, "YYYY-MM-DD".
        out_dir: Folder of the saved bls_releases.csv.

    Returns:
        One row per event and month: event, date and release (New York time).
    """
    path = out_dir / "bls_releases.csv"
    if not path.exists():
        key = os.environ["FRED_API_KEY"]
        out_dir.mkdir(parents=True, exist_ok=True)
        frames = []
        for event, query in FRED_QUERIES.items():
            url = f"{FRED_URL}{query}&api_key={key}&file_type=json&realtime_start={start}&realtime_end={end}"
            answer = json.loads(download_text(url))
            if "release_dates" in answer:
                dates = [d["date"] for d in answer["release_dates"]]
            else:
                dates = answer["vintage_dates"]
            frames.append(pd.DataFrame({"event": event, "date": dates}))
        pd.concat(frames).to_csv(path, index=False)

    table = pd.read_csv(path, parse_dates=["date"]).sort_values("date")
    table["month"] = table["date"].dt.to_period("M")
    table = table.drop_duplicates(["event", "month"]).drop(columns="month").reset_index(drop=True)
    # 08:30 New York time places these jobs/CPI releases before the market open.
    release = table["date"].dt.strftime("%Y-%m-%d") + " 08:30"
    table["release"] = pd.to_datetime(release).dt.tz_localize("America/New_York")
    return table


def news_release_calendar(start: str, end: str, out_dir: Path = MACRO_DIR) -> pd.DataFrame:
    """Part IV publication calendar. Eastern agency times are converted by the NYSE mapper.

    Args:
        start: First date, "YYYY-MM-DD".
        end: Last date, "YYYY-MM-DD".
        out_dir: Folder with bls_releases.csv and p3_releases.csv.

    Returns:
        One row per release between start and end: event, date, release (New York time) and scheduled.
    """
    cached = pd.read_csv(out_dir / "p3_releases.csv", parse_dates=["released_et"])
    cached["date"] = cached["released_et"].dt.normalize()
    cached["release"] = cached["released_et"].dt.tz_localize("America/New_York")
    events = pd.concat([
        bls_release_dates(start, end, out_dir).assign(scheduled=True),
        cached[["event", "date", "release", "scheduled"]],
    ], ignore_index=True)
    return events.loc[events["date"].between(start, end)].drop_duplicates(["event", "release"])
