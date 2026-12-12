"""Rebuild the Part IV release cache from official workbooks and the BLS date table.

Run from the repository root with `python -m scripts.collect_news_macro`.
Workbook ingestion requires openpyxl. Pass --source-dir for a local copy.
"""

import argparse
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import pandas as pd

from src.data.macro import MACRO_DIR

SOURCES = {
    "retail.xlsx": "https://www.census.gov/retail/marts/www/MARTSreleasedates.xlsx",
    "gdp.xlsx": "https://apps.bea.gov/national/xls/gdp-gdi-vintage-history.xlsx",
    "fomc.xlsx": "https://www.frbsf.org/wp-content/uploads/USMPD.xlsx",
}
START = "2003-01-01"
END = "2020-04-01"


def ppi_dates() -> list:
    dates = []
    for line in (MACRO_DIR / "ppi_reference_dates.txt").read_text().splitlines():
        if line.startswith("#"):
            continue
        year, *days = line.split()
        if len(days) != 12:
            raise ValueError(f"Expected 12 reference months for {year}")
        for i, month_day in enumerate(days):
            dates.append(pd.Timestamp(f"{int(year) + (i == 11)}-{month_day[:2]}-{month_day[2:]}"))
    return dates


def retail_dates(path: Path) -> list:
    raw = pd.read_excel(path, header=None)
    dates = []
    for year, *months in raw.iloc[:, :13].itertuples(index=False, name=None):
        if not isinstance(year, int) or not 2003 <= year <= 2020:
            continue
        for month, value in enumerate(months, 1):
            if year == 2019 and month <= 4:
                continue
            dates.append(pd.Timestamp(year, month, int(value)))
    # Census's revised indicator calendar and archived March 2019 report.
    dates.extend(pd.to_datetime(["2019-02-14", "2019-03-11", "2019-04-01", "2019-04-18"]))
    return dates


def gdp_dates(path: Path) -> list:
    raw = pd.read_excel(path, sheet_name="Vintage History", header=None)
    regular = {"Advance", "Initial", "Preliminary", "Second", "Final", "Third"}
    dates = []
    for kind, label in raw.loc[raw[1].isin(regular), [1, 6]].itertuples(index=False, name=None):
        match = re.match(r"([A-Z][a-z]{2} \d{1,2}, \d{4})", str(label))
        if not match:
            raise ValueError(f"Missing release date for GDP {kind}: {label}")
        dates.append(pd.to_datetime(match[1], format="%b %d, %Y"))
    return dates


def build_cache(source_dir: Path) -> pd.DataFrame:
    frames = []
    for event, dates in {
        "PPI": ppi_dates(),
        "Retail Sales": retail_dates(source_dir / "retail.xlsx"),
        "GDP": gdp_dates(source_dir / "gdp.xlsx"),
    }.items():
        # The agencies schedule these releases for 8:30 a.m. Eastern.
        release_time = pd.DatetimeIndex(dates).as_unit("ns") + pd.Timedelta(hours=8, minutes=30)
        frames.append(pd.DataFrame({
            "event": event, "released_et": release_time,
            "scheduled": True,
        }))
    fomc = pd.read_excel(source_dir / "fomc.xlsx", sheet_name="Statements")
    frames.append(pd.DataFrame({
        "event": "FOMC", "released_et": fomc["date_time"], "scheduled": fomc["Unscheduled"].eq(0),
    }))
    table = pd.concat(frames, ignore_index=True)
    dates = table["released_et"].dt.normalize()
    # The pre-FOMC comparison goes back to 1998.
    fomc_history = table["event"].eq("FOMC") & dates.between("1998-01-01", END)
    keep = dates.between(START, END) | fomc_history
    return table[keep].drop_duplicates().sort_values(["released_et", "event"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as temporary:
        source = args.source_dir or Path(temporary)
        if args.source_dir is None:
            for filename, url in SOURCES.items():
                urlretrieve(url, source / filename)
        build_cache(source).to_csv(MACRO_DIR / "p3_releases.csv", index=False)
