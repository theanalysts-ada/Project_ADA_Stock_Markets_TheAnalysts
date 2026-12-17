import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

from src.config import ROOT_DIR

EDGAR_DIR = ROOT_DIR / "external" / "edgar"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
NAMES_URL = "https://www.sec.gov/Archives/edgar/cik-lookup-data.txt"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/"

# SEC limit: 10 requests per second.
# 0.12 seconds leaves a margin below the stated 10-requests/second limit.
MIN_INTERVAL = 0.12
# Foreign-issuer reports identify firms outside the domestic 8-K comparison.
FOREIGN_FORMS = ["6-K", "20-F", "40-F"]
# Remove legal/security terms so name comparisons focus on company identity.
NAME_STOPWORDS = [
    "inc", "corp", "corporation", "co", "company", "ltd", "limited", "plc", "lp", "llc", "sa", "nv", "ag",
    "holdings", "holding", "group", "the", "class", "common", "stock", "shares", "ordinary", "of", "and",
    "com",
]

_lock = threading.Lock()
_last_request = 0.0


def sec_headers() -> dict[str, str]:
    """The SEC asks for a name and an email in the User-Agent (SEC_USER_AGENT variable).

    Returns:
        The request headers, with the User-Agent.
    """
    return {"User-Agent": os.environ["SEC_USER_AGENT"]}


# At most five attempts tolerate temporary failures without retrying forever.
def get_json(url: str, retries: int = 5) -> dict:
    """Download a JSON file from the SEC, at most 10 requests per second, with retries.

    Args:
        url: Address of the JSON file.
        retries: Number of attempts before the error is raised.

    Returns:
        The parsed JSON.
    """
    global _last_request
    for attempt in range(retries):
        with _lock:
            wait = MIN_INTERVAL - (time.monotonic() - _last_request)
            if wait > 0:
                time.sleep(wait)
            _last_request = time.monotonic()
        try:
            # 60-second timeout prevents a stalled request from blocking collection indefinitely.
            with urlopen(Request(url, headers=sec_headers()), timeout=60) as response:
                return json.loads(response.read())
        except Exception:
            if attempt == retries - 1:
                raise
            # Exponential backoff: wait 1, 2, 4... seconds between failed attempts.
            time.sleep(2 ** attempt)


def normalise_name(name: str) -> str:
    """Company name in lower case, without punctuation or legal suffix ("Apple Inc." -> "apple").

    Args:
        name: Company name.

    Returns:
        The cleaned name (words from NAME_STOPWORDS removed).
    """
    name = str(name).lower().split(" - ")[0]
    name = name.replace("&", " and ")
    name = re.sub(r"['’.]", "", name)
    name = re.sub(r"[^a-z0-9 ]", " ", name)
    return " ".join(word for word in name.split() if word not in NAME_STOPWORDS)


def name_similarity(a: str, b: str) -> float:
    """Similarity of two company names, from 0 to 1.

    Maximum of the difflib ratio and of the share of the words of the shorter name found in the longer one.

    Args:
        a: First company name.
        b: Second company name.

    Returns:
        The similarity score (0 when a cleaned name is empty).
    """
    a, b = normalise_name(a), normalise_name(b)
    if a == "" or b == "":
        return 0.0
    words_a, words_b = set(a.split()), set(b.split())
    common_words = len(words_a & words_b) / min(len(words_a), len(words_b))
    return max(SequenceMatcher(None, a, b).ratio(), common_words)


def sec_ticker_table() -> pd.DataFrame:
    """Today's SEC tickers, with cik and sec_name.

    Returns:
        One row per ticker: ticker, cik and sec_name.
    """
    raw = get_json(TICKERS_URL)
    sec = pd.DataFrame(list(raw.values()))
    sec = sec.rename(columns={"cik_str": "cik", "title": "sec_name"})
    sec["ticker"] = sec["ticker"].str.upper()
    return sec.drop_duplicates("ticker")[["ticker", "cik", "sec_name"]]


def map_tickers(meta: pd.DataFrame, sec: pd.DataFrame) -> pd.DataFrame:
    """Match each stock to a CIK through its ticker (match = "ticker").

    The dataset writes "LGF.B" and "CARR#" where the SEC writes "LGF-B" and "CARR".

    Args:
        meta: Dataset metadata with ticker, security_name and is_etf.
        sec: SEC ticker table from sec_ticker_table.

    Returns:
        One row per stock: ticker, security_name, cik, sec_name and match (missing when not found).
    """
    stocks = meta.loc[~meta["is_etf"], ["ticker", "security_name"]].copy()
    stocks["sec_ticker"] = stocks["ticker"].str.upper().str.replace(".", "-").str.rstrip("#")
    sec = sec.rename(columns={"ticker": "sec_ticker"})
    out = stocks.merge(sec, on="sec_ticker", how="left").drop(columns="sec_ticker")
    out["cik"] = out["cik"].astype("Int64")
    out["match"] = None
    out.loc[out["cik"].notna(), "match"] = "ticker"
    return out


def sec_name_table(path: Path = EDGAR_DIR / "cik-lookup-data.txt") -> pd.DataFrame:
    """All company names registered on EDGAR, with their CIK (downloaded once).

    Args:
        path: Local copy of the EDGAR name list.

    Returns:
        One row per normalised name and CIK: sec_name, cik and key (name from normalise_name).
    """
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # Allow five minutes for the larger company-name archive.
        with urlopen(Request(NAMES_URL, headers=sec_headers()), timeout=300) as response:
            path.write_bytes(response.read())
    lines = pd.Series(path.read_text(encoding="latin-1").splitlines())
    names = lines.str.extract(r"^(?P<sec_name>.+):(?P<cik>\d+):$").dropna()
    names["cik"] = names["cik"].astype(int)
    names["key"] = names["sec_name"].map(normalise_name)
    names = names[names["key"] != ""]
    return names.drop_duplicates(["key", "cik"])


# Keep at most three identities per name to limit ambiguous matches.
def map_names(mapping: pd.DataFrame, names: pd.DataFrame, max_candidates: int = 3) -> pd.DataFrame:
    """Match the stocks without a CIK through their company name (match = "name").

    These are mostly firms delisted or renamed since 2020. A name can give up to max_candidates CIKs;
    verify_identity keeps one.

    Args:
        mapping: Ticker matches from map_tickers.
        names: EDGAR names from sec_name_table.
        max_candidates: Largest number of CIKs kept for one ticker.

    Returns:
        The mapping with the name matches added (one row per candidate CIK), sorted by ticker.
    """
    missing = mapping[mapping["cik"].isna()].drop(columns=["cik", "sec_name", "match"])
    missing["key"] = missing["security_name"].map(normalise_name)
    found = missing.merge(names, on="key").drop(columns="key")
    n_candidates = found.groupby("ticker")["cik"].transform("nunique")
    found = found[n_candidates <= max_candidates]
    found["cik"] = found["cik"].astype("Int64")
    found["match"] = "name"
    rest = mapping[~mapping["ticker"].isin(found["ticker"])]
    return pd.concat([rest, found], ignore_index=True).sort_values("ticker").reset_index(drop=True)


def read_filings(block: dict) -> pd.DataFrame:
    """Table of filings from one block of the SEC submissions JSON.

    Args:
        block: The "recent" part or one extra page of the submissions JSON.

    Returns:
        One row per filing: accessionNumber, filingDate, acceptanceDateTime, form and items.
    """
    columns = ["accessionNumber", "filingDate", "acceptanceDateTime", "form", "items"]
    return pd.DataFrame({col: pd.Series(block.get(col, []), dtype="object") for col in columns})


def fetch_issuer(cik: int, start: str, end: str) -> tuple[dict, pd.DataFrame]:
    """Facts about one company and its 8-Ks between start and end (older filings are in extra pages).

    Args:
        cik: SEC company identifier.
        start: First filing date, "YYYY-MM-DD".
        end: Last filing date, "YYYY-MM-DD".

    Returns:
        The company facts (cik, sec_name, former_names, first_filing, n_8k_period, foreign_filer),
        and its 8-K and 8-K/A filings in the period, with a cik column.
    """
    # SEC submission filenames use ten-digit, zero-padded CIK identifiers.
    root = get_json(f"{SUBMISSIONS_URL}CIK{int(cik):010d}.json")
    frames = [read_filings(root["filings"]["recent"])]
    for page in root["filings"].get("files", []):
        if page["filingFrom"] <= end and page["filingTo"] >= start:
            frames.append(read_filings(get_json(SUBMISSIONS_URL + page["name"])))
    filings = pd.concat(frames, ignore_index=True).drop_duplicates("accessionNumber")
    in_period = filings[filings["filingDate"].between(start, end)]

    issuer = {
        "cik": int(cik),
        "sec_name": root.get("name"),
        "former_names": "|".join(f["name"] for f in root.get("formerNames", [])),
        "first_filing": filings["filingDate"].min(),
        "n_8k_period": int((in_period["form"] == "8-K").sum()),
        "foreign_filer": bool(in_period["form"].isin(FOREIGN_FORMS).any()),
    }
    news = in_period[in_period["form"].isin(["8-K", "8-K/A"])].copy()
    news.insert(0, "cik", int(cik))
    return issuer, news.reset_index(drop=True)


def download_issuer(cik: int, start: str, end: str, cache: Path) -> dict:
    """Download one company into the cache, unless it is already there.

    Args:
        cik: SEC company identifier.
        start: First filing date, "YYYY-MM-DD".
        end: Last filing date, "YYYY-MM-DD".
        cache: Folder with one JSON and one parquet file per company.

    Returns:
        The company facts with status "ok", or only cik and a "failed: ..." status.
    """
    issuer_path = cache / f"{cik}.json"
    if not issuer_path.exists():
        try:
            issuer, filings = fetch_issuer(cik, start, end)
        except Exception as error:
            return {"cik": cik, "status": f"failed: {type(error).__name__}"}
        filings.to_parquet(cache / f"{cik}.parquet", index=False)
        issuer_path.write_text(json.dumps(issuer))
    issuer = json.loads(issuer_path.read_text())
    issuer["status"] = "ok"
    return issuer


# Four workers overlap downloads; the shared request limiter still applies.
def collect_filings(ciks: list[int], start: str, end: str, out_dir: Path = EDGAR_DIR, workers: int = 4) -> None:
    """Download the 8-Ks of all companies into issuers.parquet and filings_8k.parquet.

    Each company is cached as soon as it is downloaded, so a stopped run can be restarted.

    Args:
        ciks: SEC company identifiers.
        start: First filing date, "YYYY-MM-DD".
        end: Last filing date, "YYYY-MM-DD".
        out_dir: Folder for the cache and the two parquet files.
        workers: Number of parallel downloads.

    Returns:
        None. The two tables are written to out_dir.
    """
    cache = out_dir / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    ciks = sorted(set(int(c) for c in ciks))
    with ThreadPoolExecutor(workers) as pool:
        issuers = list(pool.map(lambda cik: download_issuer(cik, start, end, cache), ciks))
    issuers = pd.DataFrame(issuers)
    issuers.to_parquet(out_dir / "issuers.parquet", index=False)
    ok = issuers.loc[issuers["status"] == "ok", "cik"]
    filings = pd.concat([pd.read_parquet(cache / f"{cik}.parquet") for cik in ok], ignore_index=True)
    filings.to_parquet(out_dir / "filings_8k.parquet", index=False)


# 0.6 is a heuristic name-similarity cutoff, not a calibrated probability.
def verify_identity(mapping: pd.DataFrame, issuers: pd.DataFrame, threshold: float = 0.6) -> pd.DataFrame:
    """Give each ticker one CIK and a status.

    The name of the dataset is compared with the current and former SEC names (a ticker can be reused).
    Status, by priority: unmatched, download_failed, name_mismatch, foreign_filer, no_8k, verified.
    Among several CIKs we keep a verified one with the most 8-Ks.

    Args:
        mapping: Ticker-to-CIK candidates from map_names.
        issuers: Company facts from collect_filings (issuers.parquet).
        threshold: Smallest name similarity accepted.

    Returns:
        One row per ticker: the mapping and issuer columns, name_score and status.
    """
    out = mapping.merge(issuers.drop(columns="sec_name"), on="cik", how="left")
    scores = []
    for row in out.itertuples():
        if not isinstance(row.sec_name, str):
            scores.append(0.0)
            continue
        candidates = [row.sec_name] + [name for name in row.former_names.split("|") if name]
        scores.append(max(name_similarity(row.security_name, name) for name in candidates))
    out["name_score"] = scores

    status = pd.Series("verified", index=out.index)
    status[out["n_8k_period"].fillna(0) == 0] = "no_8k"
    status[out["foreign_filer"].eq(True)] = "foreign_filer"
    status[out["name_score"] < threshold] = "name_mismatch"
    status[out["cik"].notna() & (out["status"] != "ok")] = "download_failed"
    status[out["cik"].isna()] = "unmatched"
    out["status"] = status

    out["is_verified"] = out["status"] == "verified"
    order = ["ticker", "is_verified", "n_8k_period", "cik"]
    out = out.sort_values(order, ascending=[True, False, False, True])
    return out.drop_duplicates("ticker").drop(columns="is_verified").reset_index(drop=True)


def load_filings(out_dir: Path = EDGAR_DIR) -> pd.DataFrame:
    """8-K filings with their acceptance time in UTC and in New York.

    Before 2002 EDGAR only kept the date and the time reads midnight in New York: time_known = False.
    Earnings are item 2.02 (item 12 in 2003-2004).

    Args:
        out_dir: Folder with filings_8k.parquet.

    Returns:
        One row per filing: cik, form, filing_date, accepted (UTC), accepted_ny, time_known, items and earnings.
    """
    raw = pd.read_parquet(out_dir / "filings_8k.parquet")
    filings = pd.DataFrame({
        "cik": raw["cik"].astype("int64"),
        "form": raw["form"],
        "filing_date": pd.to_datetime(raw["filingDate"]),
        "accepted": pd.to_datetime(raw["acceptanceDateTime"], utc=True, errors="coerce"),
    })
    filings["accepted_ny"] = filings["accepted"].dt.tz_convert("America/New_York")
    midnight = filings["accepted_ny"].dt.strftime("%H:%M:%S") == "00:00:00"
    filings["time_known"] = filings["accepted"].notna() & ~midnight
    filings["items"] = raw["items"].fillna("").astype(str)
    items = filings["items"].str.split(",")
    filings["earnings"] = items.apply(lambda codes: "2.02" in codes or "12" in codes)
    return filings
